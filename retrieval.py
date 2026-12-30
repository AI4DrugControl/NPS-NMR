import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=65536)
def identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or not mol.GetNumAtoms():
        raise ValueError("Invalid structure")
    parent = rdMolStandardize.FragmentParent(mol)
    return Chem.MolToInchiKey(mol)[:14], Chem.MolToInchiKey(parent)[:14]


@lru_cache(maxsize=32768)
def features(smiles):
    text = f"^{smiles}$"
    x = np.zeros(512, np.float32)
    for n in (2, 3, 4):
        for i in range(len(text) - n + 1):
            token = hashlib.blake2s(text[i : i + n].encode(), digest_size=4).digest()
            x[int.from_bytes(token, "little") % len(x)] += 1
    return np.sqrt(x / x.sum())


def peaks(items):
    merged = {}
    for p in items:
        if not isinstance(p, dict):
            p = {"ppm": p}
        bounds = p.get("range_ppm") or (p["ppm"], p["ppm"])
        low, high = sorted(map(float, bounds))
        weight = p.get("integral_reported", p.get("integral")) or None
        if not math.isfinite(low + high) or (weight and (weight < 0 or not math.isfinite(weight))):
            raise ValueError("Invalid peak")
        if (low, high) in merged:
            prior = merged[low, high]
            weight = prior + weight if prior and weight else None
        merged[low, high] = weight
    if not merged:
        raise ValueError("Both peak lists are required")
    return [((lo + hi) / 2, w) for (lo, hi), w in sorted(merged.items(), key=lambda x: (-sum(x[0]), x[0]))]


def load_meta(prism, vocab, base):
    folder = Path(vocab) if vocab else Path(prism) / "spect2mol/processed/df_C_H_merged_NMR_unique/vocab"

    def read(name):
        return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))

    cfg = base["cfg"]
    split = read("splitting_patterns")
    return dict(
        cfg={k: cfg[k] for k in ("model", "modules", "data")},
        size=len(base["tokenizer"]),
        atoms=read("atom_types")["atom_types"],
        stats=read("norm_stats"),
        split=int(split["pattern2id"]["s"]),
        splits=len(split["patterns"]),
        solvents=len(read("solvents")["solvents"]),
    )


def load_encoder(prism, meta, base=None):
    source = Path(prism) / "spect2mol/model.py"
    spec = importlib.util.spec_from_file_location("prism_spect2mol", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.N_MF_ATOMS = len(meta["atoms"])
    module.N_SOLVENTS, module.N_SPLITS = meta["solvents"], meta["splits"]
    module._VOCAB_LOADED = True
    network = module.PRISM(SimpleNamespace(vocab_size=meta["size"]), meta["cfg"])
    if base is not None:
        network.load_state_dict(base["model"])
    encoder = network.encoder
    if encoder.use_csr or not all(
        (encoder.use_fcspe, encoder.use_gsfu, encoder.use_sarab, encoder.use_bicma, encoder.use_mfe)
    ):
        raise ValueError("Expected a PRISM formula-conditioned spectrum encoder")
    return encoder


def pack(rows, meta, device):
    stats, atoms = meta["stats"], meta["atoms"]
    result = {}
    formulas = []
    for row in rows:
        text = re.sub(r"[+-][0-9]*$", "", row["formula"])
        tokens = re.findall(r"([A-Z][a-z]?)([1-9][0-9]*)?", text)
        counts = {a: int(n or 1) for a, n in tokens}
        if (
            not tokens
            or not counts.keys() <= set(atoms)
            or len(tokens) != len(counts)
            or ("".join(a + n for a, n in tokens) != text)
        ):
            raise ValueError("Unsupported molecular formula")
        formulas.append([counts.get(a, 0) for a in atoms])
    result["formula"] = (np.array(formulas) - stats["formula_mean"]) / stats["formula_std"]
    for key in ("h", "c"):
        values = [peaks(row[key.upper()]) for row in rows]
        limit = meta["cfg"]["data"][f"max_{key}_peaks"]
        shape = (len(rows), min(limit, max(map(len, values))))
        ppm, j = stats[f"{key}_ppm"], stats[f"{key}_j"]
        result[key] = np.zeros(shape, np.float32)
        result[key + "_mask"] = np.zeros(shape, bool)
        if key == "h":
            result["integ"] = np.zeros(shape, np.int64)
        for i, spectrum in enumerate(values):
            for k, (shift, weight) in enumerate(spectrum[:limit]):
                result[key][i, k] = (shift - ppm["mean"]) / ppm["std"]
                result[key + "_mask"][i, k] = True
                if key == "h":
                    result["integ"][i, k] = min(int(weight), 20) if weight is not None else 1
        result[key + "_split"] = result[key + "_mask"].astype(np.int64) * meta["split"]
        result[key + "_j"] = result[key + "_mask"].astype(np.float32) * np.float32(-j["mean"] / j["std"])
    result["formula"] = result["formula"].astype(np.float32)
    return {k: torch.as_tensor(x, device=device) for k, x in result.items()}


class DualEncoder(nn.Module):
    def __init__(self, encoder, meta):
        super().__init__()
        self.meta = meta
        self.spectrum_backbone = encoder.requires_grad_(False)
        for layer in encoder.enc_layers[-2:]:
            layer.requires_grad_(True)
        width = 2 * encoder.h_cont[-1].out_features
        self.spectrum_projection = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 128)
        )
        self.structure_projection = nn.Sequential(
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 128)
        )

    def train(self, mode=True):
        super().train(mode)
        self.spectrum_backbone.eval()
        for layer in self.spectrum_backbone.enc_layers[-2:]:
            layer.train(mode)
        return self

    def structures(self, strings):
        x = np.stack([features(s) for s in strings])
        return F.normalize(self.structure_projection(torch.as_tensor(x, device=self.device)))

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, rows):
        e = self.spectrum_backbone
        x = pack(rows, self.meta, self.device)
        z = torch.zeros(len(rows), device=self.device)
        instrument = e.solv_emb(z.long()) + e.freq_proj(z[:, None])

        def embed(key, cont, fcspe, split, gsfu):
            ppm, j, ids = x[key], x[key + "_j"], x[key + "_split"]
            data = cont(torch.stack((ppm, j), -1)) + fcspe(ppm)
            data = data + e.mod(torch.full_like(ids, int(key == "c")))
            extras = [split(ids)]
            if key == "h":
                extras.append(e.h_ig(x["integ"]))
            extras.extend(
                [cont(torch.stack((torch.zeros_like(j), j), -1)), instrument[:, None].expand_as(data)]
            )
            return gsfu(data, extras)

        h = embed("h", e.h_cont, e.h_fcspe, e.h_sp, e.h_gsfu)
        c = embed("c", e.c_cont, e.c_fcspe, e.c_sp, e.c_gsfu)
        hm, cm = x["h_mask"], x["c_mask"]
        for layer in e.bicma_layers:
            h, c = layer(h, c, hm, cm)
        pos = torch.cat([e.pe.pe[:, : h.size(1)], e.pe.pe[:, e.max_h : e.max_h + c.size(1)]], 1)
        mem = e.pe.drop(e.norm(torch.cat([h, c], 1)) + pos)
        mask = torch.cat([hm, cm], 1)
        bias = e.sarab.compute_bias(
            torch.cat([x["h"], x["c"]], 1), torch.cat([x["h_split"], x["c_split"]], 1), mask
        )
        for layer in e.enc_layers:
            mem = layer(mem, ~mask, bias)
        mem = e.mfe.fuse(mem, e.mfe(x["formula"]))

        def pool(t, keep):
            return t.masked_fill(~keep.unsqueeze(-1), 0).sum(1) / keep.sum(1, keepdim=True)

        pooled = torch.cat([pool(mem[:, : h.size(1)], hm), pool(mem[:, h.size(1) :], cm)], 1)
        return F.normalize(self.spectrum_projection(pooled))

    def scores(self, vector, smiles):
        scores = []
        for start in range(0, len(smiles), 512):
            scores.extend((self.structures(smiles[start : start + 512]) @ vector).float().tolist())
        return scores


class Retriever:
    def __init__(self, checkpoint, device="cpu", prism=None, vocab=None, base=None):
        if prism is None:
            raise ValueError("Provide the PRISM repository directory")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "meta" in state:
            meta = state["meta"]
        elif base is not None:
            meta = load_meta(prism, vocab, torch.load(base, map_location="cpu", weights_only=True))
        else:
            raise ValueError("Provide the PRISM base checkpoint for a legacy state dictionary")
        self.model = DualEncoder(load_encoder(prism, meta), meta)
        self.model.load_state_dict(state.get("state_dict", state.get("model", state)))
        self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, sample, smiles):
        if not smiles:
            return []
        return self.model.scores(self.model([sample])[0], smiles)


def decoys(rows, library, excluded, rng):
    strings, owners, offsets = [], [], []
    for i, row in enumerate(rows):
        key, parent = identity(row["smiles"])
        available = list(library[row["formula"]])
        seen = {parent}
        while available and len(seen) <= 16:
            j = rng.randrange(len(available))
            s = available[j]
            available[j] = available[-1]
            available.pop()
            other, group = identity(s)
            if key == other or group in seen or group in excluded:
                continue
            strings.append(s)
            owners.append(i)
            offsets.append(len(seen) - 1)
            seen.add(group)
    return strings, owners, offsets


def objective(spectra, structures, labels, negatives, owners, offsets):
    a, b = spectra.float(), structures.float()
    corr = a @ b.T / 0.07
    keys = np.array([identity(s) for s in labels])
    same, related = torch.as_tensor(keys[:, None] == keys[None, :], device=a.device).unbind(-1)
    target = corr.masked_fill(~same, -torch.inf)
    allowed = corr.masked_fill(related & ~same, -torch.inf)
    loss = sum((allowed.logsumexp(d) - target.logsumexp(d)).mean() for d in (0, 1)) / 2
    if negatives is not None:
        logits = a.new_full((len(a), 16), -torch.inf)
        logits[owners, offsets] = (a[owners] * negatives.float()).sum(1) / 0.07
        pos = (a * b).sum(1, keepdim=True) / 0.07
        scores = torch.cat([pos, logits.topk(8, dim=1).values], 1)
        loss = loss + F.cross_entropy(scores, torch.zeros(len(a), device=a.device, dtype=torch.long))
    return loss


def records(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def batches(path, epoch, batch_size):
    rng = np.random.default_rng(np.random.SeedSequence([42, epoch]))
    with open(path, "rb") as stream:
        starts = []
        i = 0
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if line.strip():
                if i % 4096 == 0:
                    starts.append(start)
                i += 1
        if not starts:
            raise ValueError("Empty training file")
        batch = []
        for start in rng.permutation(starts):
            stream.seek(int(start))
            block = []
            while len(block) < 4096 and (line := stream.readline()):
                if line.strip():
                    block.append(line)
            for k in rng.permutation(len(block)):
                batch.append(json.loads(block[k]))
                if len(batch) == batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch


@torch.inference_mode()
def validate(model, validation, library):
    model.eval()
    top1 = top5 = 0
    for start in range(0, len(validation), 16):
        rows = validation[start : start + 16]
        for row, vector in zip(rows, model(rows)):
            pool = library[row["formula"]]
            scores = model.scores(vector, pool)
            indices = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:5]
            hits = [identity(pool[i])[0] for i in indices]
            key = identity(row["smiles"])[0]
            top1 += key in hits[:1]
            top5 += key in hits
    return top1, top5


def train(args):
    if args.output.resolve() in {
        p.resolve() for p in (args.train, args.valid, args.base, args.simulated, args.library)
    }:
        raise ValueError("Use a separate output checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    base = torch.load(args.base, map_location="cpu", weights_only=True)
    meta = load_meta(args.prism, args.vocab, base)
    model = DualEncoder(load_encoder(args.prism, meta, base), meta).to(device)
    del base

    validation = list(records(args.valid))
    if not validation:
        raise ValueError("Empty validation file")
    excluded = {identity(r["smiles"])[1] for r in validation}
    if args.exclude:
        excluded.update(identity(r["smiles"])[1] for r in records(args.exclude))
    formulas = {r["formula"] for r in validation}
    formulas.update(r["formula"] for r in records(args.train))
    library = defaultdict(dict)
    for row in records(args.library):
        if row["formula"] in formulas:
            s = row["smiles"]
            library[row["formula"]].setdefault(identity(s)[0], s)
    library = {f: list(library[f].values()) for f in formulas}
    if not any(library.values()):
        raise ValueError("No matching formulas in the candidate library")

    for simulated, path in ((True, args.simulated), (False, args.train)):
        scale = 2 if simulated else 1
        encoder = [p for p in model.spectrum_backbone.parameters() if p.requires_grad]
        heads = list(model.spectrum_projection.parameters()) + list(model.structure_projection.parameters())
        optimizer = torch.optim.AdamW(
            [dict(params=encoder, lr=scale * 5e-6), dict(params=heads, lr=scale * 1.5e-4)],
            weight_decay=1e-3,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        best, wait, epoch = (-1, -1), 0, 0
        while wait < 3:
            epoch += 1
            model.train()
            for step, rows in enumerate(batches(path, epoch, args.batch_size), 1):
                labels = [r["smiles"] for r in rows]
                if any(identity(s)[1] in excluded for s in labels):
                    raise ValueError("Remove held-out parents from the training pairs")
                rng = random.Random((42 << 64) + (epoch << 32) + step)
                strings, owners, offsets = (
                    ([], [], []) if simulated else decoys(rows, library, excluded, rng)
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=cuda):
                    spectra, structures = model(rows), model.structures(labels)
                    negatives = model.structures(strings) if strings else None
                loss = objective(spectra, structures, labels, negatives, owners, offsets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite retrieval loss")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            if simulated:
                break
            if epoch < 5:
                continue
            score = validate(model, validation, library)
            print(
                f"Epoch {epoch}   Top-1 {score[0]}/{len(validation)}   Top-5 {score[1]}/{len(validation)}"
            )
            if score > best:
                best, wait = score, 0
                torch.save(dict(state_dict=model.state_dict(), epoch=epoch, meta=meta), args.output)
            else:
                wait += 1
                for group in optimizer.param_groups:
                    group["lr"] = max(1e-7, group["lr"] / 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train spectrum–structure retrieval on paired JSONL records with formula, smiles, H and C."
    )
    parser.add_argument("action", choices=["train"])
    for field in ("prism", "base", "simulated", "train", "valid", "library", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, help="Held-out structures in JSONL with a smiles field")
    parser.add_argument("--vocab", type=Path, help="PRISM vocabulary directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(parser.parse_args())
