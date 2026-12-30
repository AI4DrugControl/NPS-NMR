import argparse
import csv
import gzip
import hashlib
import re
from collections import defaultdict, deque
from pathlib import Path
from statistics import median

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator as fg

NUCLEI = ("1H", "13C")
MORGAN = fg.GetMorganGenerator(radius=4, includeRedundantEnvironments=True, includeChirality=True)
ELEMENTS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
METHODS = (
    "Program",
    "NMRBasisSet",
    "NMRMethod",
    "NMRProgram",
    "GeomMethod",
    "NMRLocalis",
    "NMRStandard",
    "GeomBasisSet",
    "NMRModel",
)


def environments(mol):
    info = fg.AdditionalOutput()
    info.AllocateBitInfoMap()
    MORGAN.GetSparseCountFingerprint(mol, additionalOutput=info)
    keys = [[0] * 5 for _ in mol.GetAtoms()]
    for key, locations in info.GetBitInfoMap().items():
        for i, radius in locations:
            keys[i][radius] = key
    return keys


def protons(atom):
    return atom.GetTotalNumHs() + sum(
        a.GetAtomicNum() == 1 and a.GetIsotope() in (0, 1) for a in atom.GetNeighbors()
    )


def category(z, h, aromatic, hybrid):
    if z == 6:
        return 0 if aromatic else {2: 1, 3: 2}.get(hybrid, 3)
    if z == 7:
        return 4 if aromatic else {3: 5, 2: 6}.get(hybrid, 7)
    if z == 8:
        return 9 if h else 8 if hybrid == 3 else 10
    return {16: 11, 15: 12, 9: 13, 17: 14, 35: 15, 53: 16, 5: 17, 14: 18}.get(z, 19)


def descriptors(mol):
    rings = {}
    for ring in mol.GetRingInfo().AtomRings():
        for i in ring:
            rings[i] = min(len(ring), rings.get(i, 8))
    graph, props = {}, {}
    for atom in mol.GetAtoms():
        i, z = atom.GetIdx(), atom.GetAtomicNum()
        if z == 1:
            continue
        h, ar, hyb = protons(atom), int(atom.GetIsAromatic()), int(atom.GetHybridization())
        graph[i] = [
            (b.GetOtherAtomIdx(i), {1: 1, 2: 2, 3: 3, 1.5: 4}.get(b.GetBondTypeAsDouble(), 0))
            for b in atom.GetBonds()
            if b.GetOtherAtom(atom).GetAtomicNum() != 1
        ]
        props[i] = [
            z,
            h,
            len(graph[i]),
            atom.GetFormalCharge(),
            ar,
            hyb,
            rings.get(i, 0),
            category(z, h, ar, hyb),
        ]
    features = {}
    for i, neighbors in graph.items():
        x = np.zeros(113, dtype=np.float32)
        x[:8] = props[i]
        near = [(props[j][0], props[j][7], bond, props[j][1], props[j][6]) for j, bond in neighbors]
        for rank, site in enumerate(sorted(near, reverse=True)[:4]):
            x[8 + 5 * rank : 13 + 5 * rank] = site
        seen, queue = {i}, deque([(i, 0)])
        while queue:
            j, depth = queue.popleft()
            for k, _ in graph[j]:
                if k in seen:
                    continue
                seen.add(k)
                x[28 + 20 * depth + props[k][7]] += 1
                if depth < 3:
                    queue.append((k, depth + 1))
        x[108:] = (
            len(graph),
            len(neighbors),
            sum(b == 3 for _, b in neighbors),
            sum(b == 4 for _, b in neighbors),
            sum(props[j][0] == 6 and j in rings for j, _ in neighbors),
        )
        features[i] = x
    return features


def tree_predict(x, tree):
    rows = np.arange(len(x))[:, None]
    nodes = np.tile(tree["starts"], (len(x), 1))
    while True:
        features = tree["feat"][nodes]
        active = features >= 0
        if not active.any():
            return (tree["base"][0] + tree["value"][nodes].sum(axis=1)).astype(np.float32)
        left = x[rows, np.maximum(features, 0)] <= tree["threshold"][nodes]
        nodes = np.where(active, np.where(left, tree["left"][nodes], tree["right"][nodes]), nodes)


class ShiftPredictor:
    def __init__(self, directory):
        root = Path(directory)
        self.local, self.trees = {}, {}
        with gzip.open(root / "local/model.tsv.gz", "rt") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if int(row["support_molecules"]) >= 2:
                    key = row["nucleus"], int(row["radius"]), int(row["environment_id"])
                    self.local[key] = float(row["median_ppm"])
        for nu in NUCLEI:
            with np.load(root / "tree" / f"{nu}.npz", allow_pickle=False) as arrays:
                self.trees[nu] = dict(arrays)

    def __call__(self, smiles):
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
        result = dict(h=[], c=[], eligible=False, flags=[], reason="invalid_smiles")
        if not mol or not mol.GetNumAtoms():
            return result
        atoms = list(mol.GetAtoms())
        unusual = any(a.GetAtomicNum() not in ELEMENTS for a in atoms)
        for flag, value in [
            ("nonstandard_element", unusual),
            ("ionic", any(a.GetFormalCharge() for a in atoms)),
            ("isotopic", any(a.GetIsotope() for a in atoms)),
        ]:
            if value:
                result["flags"].append(flag)
        sites = {nu: {} for nu in NUCLEI}
        for a in atoms:
            i, z = a.GetIdx(), a.GetAtomicNum()
            count = protons(a)
            if z > 1 and count:
                sites["1H"][i] = count
            if z == 6 and a.GetIsotope() in (0, 13):
                sites["13C"][i] = 1
        keys, features, reasons = environments(mol), None, []
        for nu, channel, digits in [("1H", "h", 2), ("13C", "c", 1)]:
            pred, missing = {}, []
            for i in sites[nu]:
                for r in (4, 3, 2):
                    key = nu, r, keys[i][r]
                    if key in self.local:
                        pred[i] = self.local[key], f"E{r}"
                        break
                else:
                    if not unusual and atoms[i].GetAtomicNum() in (6, 7, 8):
                        missing.append(i)
            if missing:
                if features is None:
                    features = descriptors(mol)
                ppm = tree_predict(np.array([features[i] for i in missing]), self.trees[nu])
                pred.update((i, (float(v), "T")) for i, v in zip(missing, ppm))
            for i, count in sites[nu].items():
                if i not in pred or not np.isfinite(pred[i][0]):
                    continue
                value, method = pred[i]
                ppm = float(f"{value:.{digits}f}")
                if nu == "1H":
                    result["h"].append(
                        dict(
                            atom_index=i,
                            ppm=ppm,
                            count=count,
                            method=method,
                            exchangeable=atoms[i].GetAtomicNum() in (7, 8, 16),
                        )
                    )
                else:
                    result["c"].append(ppm)
            if not sites[nu]:
                reasons.append(f"no_{channel}_sites")
            elif len(result[channel]) < len(sites[nu]):
                reasons.append(f"unknown_{channel}_sites")
        result.update(eligible=not reasons, reason=",".join(reasons) or "ok")
        return result


def fields(mol, name):
    if not mol.HasProp(name):
        return {}
    return dict(re.findall(r"(?:^|\s)(\d+):(.*?)(?=\s\d+:|$)", mol.GetProp(name).strip(), re.S))


def assignments(raw, mol, mapping):
    bad = {k for name in METHODS for k in fields(raw, name)}
    extra = {k for name in ("NMRVariance", "ForceField") for k in fields(raw, name)}
    freq, solv = fields(raw, "Field Strength [MHz]"), fields(raw, "Solvent")
    local, tree = defaultdict(list), defaultdict(list)
    for field in raw.GetPropNames():
        match = re.fullmatch(r"Spectrum (1H|13C) (\d+)", field)
        if not match:
            continue
        nu, k = match.groups()
        if k in bad:
            continue
        try:
            hz = float(freq.get(k, "0"))
        except ValueError:
            hz = 0
        solvent = solv.get(k, "").strip().lower()
        measured = 10 <= hz <= 1600 and solvent not in {
            "",
            "none",
            "n/a",
            "na",
            "unspecified",
            "unknown",
            "unreported",
            "not used",
        }
        known = len(solvent) > 2 and solvent not in {
            "unknown",
            "unspecified",
            "none",
            "not specified",
            "other",
            "n.a.",
        }
        usable = k not in extra and (hz > 0 or known)
        spectrum = defaultdict(list)
        for label in raw.GetProp(field).split("|"):
            try:
                ppm, _, index = label.split(";")
                ppm, index = float(ppm), int(index)
            except ValueError:
                continue
            if index not in mapping:
                continue
            center = mapping[index]
            atom = mol.GetAtomWithIdx(center)
            if (nu == "1H" and not protons(atom)) or (nu == "13C" and atom.GetAtomicNum() != 6):
                continue
            if measured and (-5 <= ppm <= 25 if nu == "1H" else -35 <= ppm <= 265):
                spectrum[nu, center].append(ppm)
            if usable and (-3 <= ppm <= 20 if nu == "1H" else -20 <= ppm <= 250):
                source = atom.GetIntProp("source")
                if nu == "1H" or source == index:
                    tree[nu, source].append(ppm)
        for site, values in spectrum.items():
            local[site].append(median(values))
    return local, tree


def fit_tree(features, targets, path):
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(
        learning_rate=0.12,
        max_iter=140,
        max_leaf_nodes=31,
        min_samples_leaf=14,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=37,
    )
    model.fit(np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32))
    parts, starts, offset = defaultdict(list), [], 0
    for stage in model._predictors:
        nodes = stage[0].nodes
        starts.append(offset)
        parts["feat"].append(np.where(nodes["is_leaf"], -1, nodes["feature_idx"]).astype(np.int32))
        parts["threshold"].append(nodes["num_threshold"])
        parts["value"].append(nodes["value"])
        for branch in ("left", "right"):
            parts[branch].append((nodes[branch] + offset).astype(np.int32))
        offset += len(nodes)
    np.savez_compressed(
        path,
        starts=np.array(starts, dtype=np.int32),
        base=model._baseline_prediction.ravel(),
        **{k: np.concatenate(v) for k, v in parts.items()},
    )


def train(sdf, output, exclude=None):
    output = Path(output)
    blocked = set()
    if exclude:
        blocked = {line.strip().split("-")[0] for line in Path(exclude).read_text().splitlines()}
    local, seen = defaultdict(list), set()
    x, y = {nu: [] for nu in NUCLEI}, {nu: [] for nu in NUCLEI}
    for raw in Chem.ForwardSDMolSupplier(str(sdf), removeHs=False, strictParsing=False):
        if not raw or len(Chem.GetMolFrags(raw)) != 1 or raw.GetNumHeavyAtoms() > 150:
            continue
        inchi = raw.GetProp("INChI key") if raw.HasProp("INChI key") else Chem.MolToInchiKey(raw)
        key = inchi.strip().split("-")[0]
        if not re.fullmatch("[A-Z]{14}", key) or key in blocked:
            continue
        centers = {}
        for a in raw.GetAtoms():
            i = a.GetIdx()
            a.SetIntProp("source", i)
            if a.GetAtomicNum() != 1:
                centers[i] = i
            elif a.GetDegree() == 1 and a.GetIsotope() in (0, 1):
                centers[i] = a.GetNeighbors()[0].GetIdx()
        try:
            mol = Chem.RemoveHs(raw)
        except (RuntimeError, ValueError):
            continue
        lookup = {a.GetIntProp("source"): a.GetIdx() for a in mol.GetAtoms()}
        mapping = {i: lookup[j] for i, j in centers.items() if j in lookup}
        sites, labels = assignments(raw, mol, mapping)
        if (
            sites
            and key not in seen
            and int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 10
        ):
            seen.add(key)
            keys, pooled = environments(mol), defaultdict(list)
            for (nu, i), values in sites.items():
                value = median(values)
                for radius in (2, 3, 4):
                    pooled[nu, radius, keys[i][radius]].append(value)
            for env, values in pooled.items():
                local[env].append(median(values))
        fold = int.from_bytes(hashlib.sha256(("nps-v4-gbdt:" + key).encode()).digest()[:8], "big") % 10
        if labels and fold and raw.HasProp("INChI key") and raw.GetNumHeavyAtoms() <= 140:
            features = descriptors(raw)
            for (nu, i), values in labels.items():
                if i in features:
                    x[nu].append(features[i])
                    y[nu].append(median(values))
    if not all(y.values()):
        raise ValueError("Both nuclei require assigned training sites.")
    for subdir in ("local", "tree"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    with gzip.open(output / "local/model.tsv.gz", "wt") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "nucleus",
                "radius",
                "environment_id",
                "median_ppm",
                "support_molecules",
                "median_abs_deviation_ppm",
            ]
        )
        for env, values in sorted(local.items()):
            if len(values) >= 2:
                value = round(median(values), 3)
                mad = round(median(abs(v - value) for v in values), 3)
                writer.writerow([*env, value, len(values), mad])
    for nu in NUCLEI:
        fit_tree(x[nu], y[nu], output / "tree" / f"{nu}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdf", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude", help="One excluded InChIKey per line")
    train(**vars(parser.parse_args()))
