import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from hashlib import blake2b
from pathlib import Path

import torch
from generation_model import StructureModel
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from transformers import LogitsProcessor, LogitsProcessorList

ATOMS = "B Br C Cl F H I N O P S Si".split()
SPLITS = "<unk> m d s dd t ddd q dt td br ddt dq tt quint dddd qd sept ddp ddq bd dqd".split()
ALIASES = dict(
    singlet="s",
    doublet="d",
    triplet="t",
    quartet="q",
    multiplet="m",
    quintet="quint",
    quin="quint",
    p="quint",
    heptet="sept",
    septet="sept",
    hept="sept",
    broad="br",
    brs="br",
    brm="br",
    brd="bd",
    brt="t",
    brq="q",
    brdd="dd",
)
TOKENS = (
    "<pad> <bos> <eos> <mask> <unk> c C ( ) 1 O 2 = N n 3 F Cl - 4 S [C@@H] [C@H] [nH] "
    r"Br s # / o 5 I [C@] [N+] \ [C@@] [O-] P [N-] [n+] 6 [S@] [S@@] [C-] [PH] [NH+] "
    "[SH] 7 [2H] p [PH2] [P+] [3H] [S+] [N@] [N@@] [NH2+] [P@@] [P@] [c+] [N@+] "
    "[S-] [NH3+] [n-] [o+] [N@@+] [CH-] [pH] [s+] [125I] [18F] [13C] [13c] [PH3] [Si]"
).split()
VOCAB = {token: i for i, token in enumerate(TOKENS)}
SEED, BEAMS = 2026, 40


def composition(formula):
    parts = re.fullmatch(r"((?:[A-Z][a-z]?(?:[1-9]\d*)?)+)(?:([+-])([1-9]\d*)?)?", formula)
    if not parts:
        raise ValueError("Invalid formula")
    atoms = Counter()
    for symbol, count in re.findall(r"([A-Z][a-z]?)(\d*)", parts[1]):
        atoms[symbol] += int(count or 1)
    charge = {"-": -1, "+": 1, None: 0}[parts[2]] * int(parts[3] or 1)
    return atoms, charge


def encode(smiles):
    pieces = re.findall(r"\[[^\]]+\]|Br|Cl|.", smiles)
    if len(pieces) > 80 or any(x not in VOCAB or VOCAB[x] < 5 for x in pieces):
        raise ValueError("SMILES outside the decoder vocabulary or length limit")
    return [1, *(VOCAB[x] for x in pieces), 2]


def proton_peak(peak):
    if not isinstance(peak, dict):
        peak = {"ppm": peak}
    low, high = peak.get("range_ppm") or (peak["ppm"], peak["ppm"])
    area = peak.get("integral_reported", peak.get("integral")) or 0
    label = peak.get("multiplicity_reported", peak.get("multiplicity")) or ""
    label = re.sub(r"[.\s]", "", label.lower())
    if label.startswith("broad") and label != "broad":
        label = "br" + label[5:]
    split = ALIASES.get(label, label)
    couplings = peak.get("J_hz") or peak.get("j_hz") or []
    if isinstance(couplings, (float, int)):
        couplings = [couplings]
    return [
        (low + high) / 2,
        abs(high - low) / 2,
        SPLITS.index(split) if split in SPLITS else 0,
        area,
        *(couplings + [0.0] * 6)[:6],
    ]


def features(row):
    atoms, _ = composition(row["formula"])
    if atoms.keys() - set(ATOMS):
        raise ValueError("Unsupported elements in formula")
    if "H" in row:
        proton = sorted((proton_peak(p) for p in row["H"]), key=lambda p: (p[0], -p[1]))
    else:
        proton = [
            [ppm, width, a[0], area or 0, *a[1:]]
            for (ppm, width, area), a in zip(row["peaks"], row["annotations"], strict=True)
        ]
    carbon = [p["ppm"] if isinstance(p, dict) else p for p in row["C"]]
    slot = int(row.get("h_slot", len(proton)))
    if not (0 < len(proton) <= slot <= 60 and 0 < len(carbon) <= 60):
        raise ValueError("Expected 1 to 60 peaks per nucleus")
    if not any(p[3] > 0 for p in proton) or any(p[3] < 0 for p in proton):
        raise ValueError("Expected nonnegative proton integrals with a positive sum")
    if not all(math.isfinite(x) for p in [*proton, carbon] for x in p):
        raise ValueError("Nonfinite NMR measurement")
    ppm = torch.tensor(carbon, dtype=torch.float32).div(220).clamp_max_(1)
    shifts, counts = torch.unique(torch.round(ppm * 10000) / 10000, sorted=True, return_counts=True)
    return dict(
        proton=torch.tensor(proton, dtype=torch.float32),
        slot=slot,
        carbon=torch.stack((shifts, counts.float()), 1).flip(0),
        vector=[atoms[a] for a in ATOMS],
        formula=row["formula"],
    )


def inputs(rows, device, train=False):
    width = max(r["slot"] if train else len(r["proton"]) for r in rows)
    batch = dict(formula=torch.tensor([r["vector"] for r in rows], dtype=torch.float32))
    for name, size, dim in (("proton", width, 10), ("carbon", 60, 2)):
        values = torch.zeros(len(rows), size, dim)
        mask = torch.zeros(len(rows), size, dtype=torch.bool)
        for i, row in enumerate(rows):
            n = len(row[name])
            values[i, :n] = row[name]
            mask[i, :n] = True
        batch[name] = values
        batch["h_mask" if name == "proton" else "c_mask"] = mask
    return {k: v.to(device) for k, v in batch.items()}


class AtomBudget(LogitsProcessor):
    def __init__(self, vectors):
        slots = []
        for token in TOKENS:
            atom = re.match(r"^\[?\d*([A-Z][a-z]?|[bcnops])", token)
            element = atom[1].capitalize() if atom else None
            slots.append(ATOMS.index(element) if element and element != "H" else len(ATOMS))
        self.slots = vectors.new_tensor(slots, dtype=torch.long)
        self.counts = torch.nn.functional.one_hot(self.slots, len(ATOMS) + 1).int()
        self.counts[:, -1] = 0
        self.budget = torch.nn.functional.pad(vectors.int(), (0, 1)).repeat_interleave(BEAMS, 0)
        self.budget[:, ATOMS.index("H")] = 0
        self.active = (self.budget.sum(1) <= 80) & ((self.budget == 0) | self.counts.any(0)).all(1)

    def __call__(self, input_ids, scores):
        left = self.budget - self.counts[input_ids].sum(1, dtype=torch.int32)
        forbidden = (left[:, self.slots] <= 0) & (self.slots != len(ATOMS))
        forbidden[:, 2] = (left != 0).any(1)
        return scores.masked_fill(forbidden & self.active[:, None], -torch.inf)


def candidates(sequences, formula):
    expected = composition(formula)
    pool, votes = {}, Counter()
    with rdBase.BlockLogs():
        for ids in sequences:
            ids = ids[: ids.index(2)] if 2 in ids else ids
            text = "".join(TOKENS[j] for j in ids if j > 1)
            if not text or "<" in text:
                continue
            mol = Chem.MolFromSmiles(text)
            if not mol or not mol.GetNumAtoms():
                continue
            votes[Chem.MolToInchiKey(mol)[:14]] += 1
            if composition(CalcMolFormula(mol)) != expected:
                continue
            for _ in range(2):
                Chem.RemoveStereochemistry(mol)
                smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
                mol = Chem.MolFromSmiles(smiles)
                if not mol:
                    break
            if mol and composition(CalcMolFormula(mol)) == expected:
                key = Chem.MolToInchiKey(mol)[:14]
                if key:
                    pool.setdefault(key, smiles)
    return pool, {k: votes[k] for k in pool}


@torch.inference_mode()
def decode(model, rows, device):
    batch = inputs(rows, device)
    constraints = LogitsProcessorList([AtomBudget(batch["formula"])])
    outputs = model.eval()(
        **batch, num_beams=BEAMS, num_return_sequences=BEAMS, logits_processor=constraints
    )
    groups = outputs.view(len(rows), BEAMS, -1).tolist()
    return [candidates(ids, r["formula"]) for ids, r in zip(groups, rows)]


class Generator:
    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        self.model = StructureModel(len(TOKENS))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(saved.get("state_dict", saved))
        self.model.to(self.device).eval()

    def propose(self, sample):
        pool, votes = decode(self.model, [features(sample)], self.device)[0]
        return list(pool.values()), votes

    def __call__(self, sample):
        return self.propose(sample)[0]


class TrainingConfig:
    pass


def initialize(path):
    torch.manual_seed(SEED)
    model = StructureModel(len(TOKENS))
    if path:
        with torch.serialization.safe_globals([(TrainingConfig, "config.TrainingConfig")]):
            saved = torch.load(path, map_location="cpu", weights_only=True)
        state = saved.get("state_dict", saved)
        for name in ("shared", "encoder.embed_tokens", "decoder.embed_tokens", "lm_head"):
            key = f"t5.{name}.weight"
            emb = state[key]
            if len(emb) == VOCAB["[Si]"]:
                state[key] = torch.cat((emb, emb[[VOCAB["C"]]]))
        model.load_state_dict(state)
    return model


def dataset(path):
    rows = []
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            mol = Chem.MolFromSmiles(row["smiles"])
            if not mol or not mol.GetNumAtoms():
                raise ValueError("Invalid training structure")
            rows.append(
                dict(
                    **features(row),
                    id=row.get("id", len(rows)),
                    smiles=row["smiles"],
                    key=Chem.MolToInchiKey(mol)[:14],
                    molecule=mol,
                )
            )
    if not rows:
        raise ValueError("Empty dataset")
    return rows


def target(row, epoch, randomize):
    text = row["smiles"]
    if randomize:
        nonce = f"{SEED}|{epoch}|{row['id']}".encode()
        rng = random.Random(int.from_bytes(blake2b(nonce, digest_size=8).digest(), "big"))
        mol = row["molecule"]
        if rng.random() < 0.5:
            order = list(range(mol.GetNumAtoms()))
            for _ in range(4):
                rng.shuffle(order)
                candidate = Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)
                if candidate != text:
                    try:
                        return encode(candidate)
                    except ValueError:
                        continue
    return encode(text)


def mixed_epoch(base, simulated, seed, epoch):
    if not simulated:
        return base
    slots = defaultdict(list)
    for i, row in enumerate(base):
        slots[row["slot"]].append(i)
    order = list(simulated)
    random.Random(seed).shuffle(order)
    turns = epoch - 1
    cycles, block = divmod(turns, 10)
    start, stop = block * len(order) // 10, (block + 1) * len(order) // 10
    used = Counter()
    for i, row in enumerate(order):
        used[row["slot"]] += turns - cycles - int(i < start)
    for size, positions in slots.items():
        random.Random(seed + 3000 + size).shuffle(positions)
    rows = list(base)
    replaced = Counter()
    for row in order[:start] + order[stop:]:
        size = row["slot"]
        if replaced[size] >= len(slots[size]):
            raise ValueError(f"Insufficient training rows for the {size}-peak group")
        rows[slots[size][used[size] % len(slots[size])]] = row
        used[size] += 1
        replaced[size] += 1
    return rows


def batches(rows, size, seed=None):
    groups = defaultdict(list)
    for row in rows:
        groups[row["slot"] if seed is not None else len(row["proton"])].append(row)
    rng = random.Random(seed)
    steps = []
    for width in sorted(groups):
        group = groups[width]
        if seed is not None:
            rng.shuffle(group)
        steps.extend(group[i : i + size] for i in range(0, len(group), size))
    if seed is not None:
        rng.shuffle(steps)
    return steps


def validate(model, rows, device):
    top1 = top5 = 0
    for batch in batches(rows, 4):
        for row, (pool, _) in zip(batch, decode(model, batch, device)):
            top1 += row["key"] in list(pool)[:1]
            top5 += row["key"] in list(pool)[:5]
    return top1, top5


def train(args):
    device = torch.device(args.device)
    base, valid = dataset(args.train), dataset(args.valid)
    extra = dataset(args.simulated) if args.simulated else []
    if {r["key"] for r in valid} & {r["key"] for r in base + extra}:
        raise ValueError("Shared connectivity between training and validation sets")
    model = initialize(args.pretrained).to(device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.pretrained and Path(args.pretrained).resolve() == args.output.resolve():
        raise ValueError("Choose a different output path for the trained model")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for phase, rate in enumerate((2e-5, 2e-6)):
        seed = SEED + 100000 * phase
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
        best = validate(model, valid, device)
        torch.save(model.state_dict(), args.output)
        epoch = stale = 0
        while stale < 3:
            epoch += 1
            rows = mixed_epoch(base, extra, seed, epoch)
            torch.manual_seed(seed + epoch)
            model.train()
            for batch in batches(rows, 8, seed + epoch):
                tokens = [torch.tensor(target(r, epoch, phase == 0)) for r in batch]
                labels = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=-100)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    loss = model(**inputs(batch, device, train=True), labels=labels.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            score = validate(model, valid, device)
            print(f"stage={phase + 1} epoch={epoch} top1={score[0]} top5={score[1]} n={len(valid)}")
            if score > best:
                best, stale = score, 0
                torch.save(model.state_dict(), args.output)
            else:
                stale += 1
                for group in optimizer.param_groups:
                    group["lr"] = max(1e-7, group["lr"] * 0.5)
        model.load_state_dict(torch.load(args.output, map_location="cpu", weights_only=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser(
        "train", description="Train on paired JSONL records with formula, smiles, H and C."
    )
    fit.add_argument("--train", required=True)
    fit.add_argument("--valid", required=True)
    fit.add_argument("--simulated", help="Additional paired JSONL spectra, optionally with a fixed h_slot")
    fit.add_argument("--pretrained", help="Local NMRTrans C-H-Formula checkpoint")
    fit.add_argument("--output", type=Path, required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--input", type=Path, required=True)
    for command in (fit, predict):
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        generator = Generator(args.checkpoint, args.device)
        print(json.dumps(generator(json.loads(args.input.read_text(encoding="utf-8")))))
