import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from matching import records
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RING = Chem.MolFromSmarts("[N;X3]1-[C;X4]-[C;X4]-[C;X4]-[C;X4]-1")


def priority(text):
    return hashlib.sha256(f"2026|{text}".encode()).hexdigest()


def allocate(groups, size):
    order = sorted(groups, key=priority)
    weights = {s: len(groups[s]) ** (2 / 3) for s in order}
    total = math.fsum(weights.values())
    offset = random.Random(2026).random()
    quotas = {}
    for s in order:
        old = offset
        offset += size * weights[s] / total
        quotas[s] = math.floor(offset) - math.floor(old)
    if sum(quotas.values()) != size or any(quotas[s] > len(groups[s]) for s in groups):
        raise ValueError("Scaffold allocation exceeds available structures")
    return quotas


def parent(m):
    return Chem.MolToInchiKey(rdMolStandardize.FragmentParent(m))[:14]


def select(train, candidates, exclude=(), size=210):
    base = [Chem.MolFromSmiles(r["smiles"]) for r in train]
    forbidden = {parent(m) for m in base}
    forbidden.update(parent(Chem.MolFromSmiles(r["smiles"])) for r in exclude)
    rows, mols, ids = [], [], []
    groups = defaultdict(list)
    for row in candidates:
        m = Chem.MolFromSmiles(row["smiles"])
        if not m or not m.HasSubstructMatch(RING):
            continue
        k = parent(m)
        if k in forbidden:
            continue
        forbidden.add(k)
        groups[MurckoScaffold.MurckoScaffoldSmiles(mol=m)].append(len(rows))
        ids.append(str(row.get("id", k)))
        rows.append(row)
        mols.append(m)
    if not base or not 0 < size <= len(rows):
        raise ValueError("Insufficient training structures or eligible candidates")
    fp = fg.GetMorganGenerator(radius=2, fpSize=2048)
    old = fp.GetFingerprints(base, numThreads=2)
    new = fp.GetFingerprints(mols, numThreads=2)
    sim = DataStructs.BulkTanimotoSimilarity
    nearest = [max(sim(f, old)) for f in new]
    quotas = allocate(groups, size)
    selected = []
    for group in sorted(groups, key=lambda g: (-len(groups[g]), priority(g))):
        if not quotas[group]:
            continue
        items = groups[group]
        local = [new[i] for i in items]
        center = max(items, key=lambda i: (math.fsum(sim(new[i], local)), -nearest[i], priority(ids[i])))
        selected.append(center)
        if quotas[group] == 1:
            continue
        chosen = [new[i] for i in selected]
        best = {i: max(nearest[i], max(sim(new[i], chosen))) for i in items if i != center}
        for _ in range(1, quotas[group]):
            pick = min(best, key=lambda i: (best[i], priority(ids[i])))
            selected.append(pick)
            del best[pick]
            for i in best:
                best[i] = max(best[i], DataStructs.TanimotoSimilarity(new[i], new[pick]))
    return [rows[i] for i in sorted(selected, key=ids.__getitem__)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Select pyrrolidine structures for spectral augmentation.")
    p.add_argument("--train", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--exclude")
    p.add_argument("--size", type=int, default=210)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    chosen = select(records(a.train), records(a.pool), records(a.exclude) if a.exclude else (), a.size)
    with a.output.open("w", encoding="utf-8") as f:
        for row in chosen:
            print(json.dumps(row, allow_nan=False), file=f)
