import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from matching import assess, key, peaks, records, reference_hits
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from review import scorer, spectral_review


def load_library(rows, formula):
    names, refs, virtual = {}, [], {}
    for r in rows:
        if r["formula"] != formula:
            continue
        s = r["smiles"]
        if CalcMolFormula(Chem.MolFromSmiles(s)) != formula:
            raise ValueError("Inconsistent molecular formula in the library")
        s = names.setdefault(key(s), s)
        if r.get("H") and r.get("C"):
            refs.append((s, *peaks(r)))
        else:
            virtual[s] = None
    referenced = {s for s, _, _ in refs}
    return names, refs, [s for s in virtual if s not in referenced]


def distinct(*lists):
    return list(dict.fromkeys(s for seq in lists for s in seq))


def search(sample, structures, virtual, measured, retriever, score):
    matches = [r["s"] for r in measured]
    if len(measured) > 1:
        a, b = measured[:2]
        if a["complete"] and a["raw"] >= 0.95 and a["raw"] - b["raw"] >= 0.05:
            return matches[:10], "reference"
    logits = retriever(sample, structures) if structures else []
    if len(logits) != len(structures) or not all(map(math.isfinite, logits)):
        raise ValueError("Invalid retrieval scores")
    cross = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)[:40]
    first = [structures[i] for i in cross]

    def sim(s):
        z = score(s)
        return z.similarity if z else -1.0

    virtual = sorted(virtual, key=sim, reverse=True)
    pool = distinct(first, virtual, matches)
    if len(cross) >= 2 and logits[cross[0]] - logits[cross[1]] >= 0.05:
        others = [s for s in distinct(first, virtual) if s != first[0]]
        if all(score(s) and sim(first[0]) > sim(s) for s in others):
            return pool[:10], "consensus"
    return sorted(pool, key=sim, reverse=True)[:10], "search"


def early_exit(measured, signal, rt, stage):
    prob, gap, usable = signal
    if not usable:
        return False
    first = measured[0]
    strong = (
        first["adj_h"] >= 0.80 and first["adj_c"] >= 0.925 and first["raw"] >= 0.65 and gap >= 0.15 - 1.0e-9
    )
    agree = stage != "search" and rt and first["s"] == rt[0]
    return (
        (strong and (stage == "reference" or prob >= 0.85))
        or (prob >= 0.975 and gap >= 0.10)
        or (agree and prob >= 0.85 and gap >= 0.02)
    )


def reciprocal_rank(retrieved, generated):
    rt, gen = ({s: i for i, s in enumerate(group, 1)} for group in (retrieved, generated))

    def order(s):
        value = sum(Fraction(1, d[s]) for d in (rt, gen) if s in d)
        return -value, rt.get(s, 1000), gen.get(s, 1000), s

    return sorted(set(rt) | set(gen), key=order)[:10]


def promote_generated(head, g, rt, measured, votes, score, prob):
    if head == g or head in measured[:1]:
        return False
    a, b = score(head), score(g)
    if not a or not b:
        return False
    v = votes.get(key(g), 0)
    if head in measured and (head != measured[0] or prob < 0.25):
        if v >= 4 and b.similarity >= 0.70 and b.similarity + 0.08 + 1e-9 >= a.similarity:
            return True
    if (
        v < 8
        or v <= votes.get(key(head), 0)
        or b.similarity < 0.70
        or b.similarity + 0.12 + 1e-9 < a.similarity
    ):
        return False
    if head in rt[:1] and len(rt) > 1 and score(rt[1]):
        return a.similarity - score(rt[1]).similarity <= 0.12 + 1e-9
    return True


def combine(rt, gen, measured, stage, signal, votes, score):
    prob, gap, usable = signal
    base = reciprocal_rank(rt, gen) if stage == "search" else rt
    initial = distinct(base, gen, measured)
    if not initial:
        return []
    head = initial[0]
    if (
        measured
        and usable
        and (
            (
                prob >= 0.85
                and gap >= 0.025
                and (measured[0] in gen[:3] or measured[0] in rt[:2] or head in measured[1:])
            )
            or (prob >= 0.50 and gap >= 0.05 and head in measured[1:])
        )
    ):
        if head not in gen[:1]:
            head = measured[0]
    elif gen and promote_generated(head, gen[0], rt, measured, votes, score, prob):
        head = gen[0]
    return distinct([head], base[:3], gen[:1], base, gen, rt, measured)[:10]


def predict(sample, library, retriever, generator, shifts, calibration=None):
    query = {k: sample[k] for k in ("formula", "H", "C")}
    query["H"] = [p if isinstance(p, dict) else {"ppm": p} for p in query["H"]]
    h, c = peaks(query)
    if not h or not c or not any(p.weight for p in h):
        raise ValueError("Provide paired peak lists and integrated proton peaks")
    names, refs, virtual = load_library(library, query["formula"])
    calibration = calibration or {}
    score = scorer(query, shifts, calibration.get("tables", [{} for _ in range(4)]))
    hits = reference_hits((h, c), refs)
    measured = [v["s"] for v in hits]
    signal = assess(hits, calibration.get("matcher"))
    rt, stage = search(query, list(names.values()), virtual, hits, retriever, score)
    early = early_exit(hits, signal, rt, stage)
    gen = []
    if early:
        order = distinct(measured[:1], rt, measured)[:10]
    else:
        proposals, votes = generator.propose(query)
        gen = distinct(
            [
                names.setdefault(key(s), s)
                for s in proposals
                if CalcMolFormula(Chem.MolFromSmiles(s)) == query["formula"]
            ]
        )[:10]
        order = combine(rt, gen, measured, stage, signal, votes, score)
        order = spectral_review(order, hits, rt, gen, query, score)

    def result(i, s):
        z = score(s)
        ranks = {
            k: group.index(s) + 1
            for k, group in (("reference", measured), ("retrieval", rt), ("generation", gen))
            if s in group
        }
        return dict(
            rank=i, smiles=s, source_ranks=ranks, h_score=z.h if z else None, c_score=z.c if z else None
        )

    return dict(generation_used=not early, candidates=[result(i, s) for i, s in enumerate(order, 1)])


def main():
    p = argparse.ArgumentParser(
        description="Rank structures from a formula and paired 1H and 13C peak lists."
    )
    p.add_argument(
        "--query",
        type=Path,
        required=True,
        help="JSON with formula, H (ppm or range_ppm, integral, optional multiplicity and J_hz) and C (ppm values)",
    )
    p.add_argument(
        "--library", type=Path, required=True, help="JSONL with formula, smiles and optional H and C"
    )
    p.add_argument("--retrieval", type=Path, required=True)
    p.add_argument("--generator", type=Path, required=True)
    p.add_argument(
        "--prism", type=Path, required=True, help="PRISM source directory containing spect2mol/model.py"
    )
    p.add_argument("--shifts", type=Path, required=True)
    p.add_argument("--calibration", type=Path, help="Optional parameters trained by matching.py")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    from generator import Generator
    from retrieval import Retriever
    from shifts import ShiftPredictor

    sample = json.loads(args.query.read_text(encoding="utf-8"))
    params = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None
    answer = predict(
        sample,
        records(args.library),
        Retriever(args.retrieval, args.device, prism=args.prism),
        Generator(args.generator, args.device),
        ShiftPredictor(args.shifts),
        params,
    )
    print(json.dumps(answer, allow_nan=False))


if __name__ == "__main__":
    main()
