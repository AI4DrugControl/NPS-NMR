import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import numpy as np
from matching import carbon_sites, correct, key as connectivity
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

H_MERGE_PPM = 0.06
C_MERGE_PPM = 0.20
H_MATCH_PPM = 0.35
C_MATCH_PPM = 4.0


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _field(row, *keys):
    for key in keys:
        value = row.get(key)
        if value is not None:
            return value
    return None


def _observed_h(rows):
    windows = []
    for row in rows:
        if not isinstance(row, Mapping):
            row = {"ppm": row}
        ppm = _number(row.get("ppm"))
        lo, hi = _number(row.get("low")), _number(row.get("high"))
        bounds = row.get("range_ppm")
        if (lo is None or hi is None) and isinstance(bounds, (tuple, list)) and len(bounds) == 2:
            lo, hi = map(_number, bounds)
        if lo is None or hi is None:
            if ppm is None:
                continue
            lo = hi = ppm
        area = _number(_field(row, "integral_reported", "integral", "weight"))
        windows.append((min(lo, hi), max(lo, hi), area if area and area > 0 else np.nan))
    return np.asarray(windows, dtype=float).reshape(-1, 3)


def _merge_runs(items, limit, combine):
    groups, current = [], []
    for item in sorted(items, key=lambda item: item[0]):
        if current and item[0] - current[0][0] > limit:
            groups.append(combine(current))
            current = []
        current.append(item)
    if current:
        groups.append(combine(current))
    return groups


def _combine_h(group):
    total_h = sum(item[1] for item in group)
    ppm = sum(item[0] * item[1] for item in group) / total_h
    visibility = sum(item[1] * item[2] for item in group) / total_h
    return ppm, total_h, visibility


def _predicted_h(rows, windows):
    sites = []
    for row in rows:
        if isinstance(row, Mapping):
            ppm = _number(row.get("ppm"))
            count = _number(_field(row, "count", "h_count", "n_h", "integral"))
            exchangeable = row.get("exchangeable", False)
        else:
            try:
                ppm, count = map(_number, row[:2])
            except (TypeError, ValueError):
                continue
            exchangeable = False
        if ppm is not None and count is not None and count > 0:
            sites.append((ppm, count, 0.35 if exchangeable else 1.0))
    merged = _merge_runs(sites, H_MERGE_PPM, _combine_h)

    in_window, outside = {}, []
    for site in merged:
        hits = np.flatnonzero((windows[:, 0] <= site[0]) & (site[0] <= windows[:, 1]))
        if len(hits) == 1:
            in_window.setdefault(int(hits[0]), []).append(site)
        else:
            outside.append(site)
    all_sites = outside + [_combine_h(items) for items in in_window.values()]
    return np.asarray(sorted(all_sites), dtype=float).reshape(-1, 3)


def _carbons(rows, merge_ppm):
    values = []
    for row in rows:
        ppm = _number(row.get("ppm") if isinstance(row, Mapping) else row)
        if ppm is not None:
            values.append((ppm,))
    merged = _merge_runs(values, merge_ppm, lambda group: sum(item[0] for item in group) / len(group))
    return np.asarray(merged, dtype=float)


def _align(distances, tolerance, visibility):
    closeness = np.exp(-0.5 * (distances / tolerance) ** 2)
    credit = closeness * (1.0 + visibility[None, :])
    obs, pred = linear_sum_assignment(-credit)

    score = credit[obs, pred].sum() / (len(distances) + visibility.sum())
    return float(np.clip(score, 0.0, 1.0)), obs, pred, closeness[obs, pred]


def _integral_agreement(windows, sites, obs, pred, closeness):
    use = np.isfinite(windows[obs, 2]) & (closeness >= 0.50) & (sites[pred, 2] >= 0.99)
    if use.sum() < 2:
        return None, int(use.sum())
    log_ratio = np.log(windows[obs[use], 2] / sites[pred[use], 1])
    reliability = closeness[use]
    order = np.argsort(log_ratio)
    median = order[np.searchsorted(np.cumsum(reliability[order]), 0.5 * reliability.sum())]
    agreement = np.exp(-np.abs(log_ratio - log_ratio[median]))
    return float(np.average(agreement, weights=reliability)), int(use.sum())


def cscore(obs, pred, symmetry=None):
    oc = _carbons(obs, 0.02)
    if symmetry is None:
        pc = _carbons(pred, C_MERGE_PPM)
    else:
        pc = np.asarray(sorted({s: p for s, p in zip(symmetry, pred, strict=True)}.values()), float)
    return float(_align(abs(oc[:, None] - pc), C_MATCH_PPM, np.ones(len(pc)))[0])


@dataclass(frozen=True)
class Scores:
    h: float
    base: float
    c: float
    groups: int

    @property
    def joint(self):
        return round((self.h + 2 * self.c) / 3, 12)

    @property
    def uncorrected(self):
        return round((self.h + 2 * self.base) / 3, 12)

    @property
    def similarity(self):
        return (self.h + self.base) / 2


def score_spectrum(sample, pred):
    windows = _observed_h(sample["H"])
    proton_sites = _predicted_h(pred["h"], windows)
    if not len(windows) or not len(proton_sites):
        return None
    d = np.maximum(
        0, np.maximum(windows[:, 0, None] - proton_sites[:, 0], proton_sites[:, 0] - windows[:, 1, None])
    )
    h, i, j, p = _align(d, H_MATCH_PPM, proton_sites[:, 2])
    agreement, _ = _integral_agreement(windows, proton_sites, i, j, p)
    if agreement is not None:
        h *= 0.8 + 0.2 * agreement
    return h


def scorer(sample, predictor, tables):
    @lru_cache(maxsize=None)
    def evaluate(s):
        pred = predictor(s)
        if not pred["eligible"]:
            return None
        h = score_spectrum(sample, pred)
        if h is None:
            return None
        sites = carbon_sites(s, pred["c"])
        group = [r[1] for r in sites]
        base = cscore(sample["C"], pred["c"])
        c = cscore(sample["C"], correct(sites, tables), group)
        return Scores(h, base, c, len(set(group)))

    return evaluate


RING = Chem.MolFromSmarts("[N;X3;+0]1-[CH2]-[CH2]-[CH2]-[CH2]-1")
ALPHA = Chem.MolFromSmarts("[N;!a]-[C;H1;X4]-[C;X3](=[O])-[#6]")


@lru_cache(maxsize=1024)
def groups(s):
    m = Chem.MolFromSmiles(s)
    vinyl = 0
    for b in m.GetBonds():
        a, c = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetBondType() == Chem.BondType.DOUBLE and a.GetAtomicNum() == c.GetAtomicNum() == 6:
            counts = (a.GetTotalNumHs(), c.GetTotalNumHs())
            if 2 in counts:
                vinyl += sum(counts)
    methyl = []
    for a in m.GetAtoms():
        if (
            a.GetAtomicNum() == 6
            and not a.GetIsAromatic()
            and a.GetTotalNumHs() == 3
            and a.GetDegree() == 1
        ):
            neighbor = a.GetNeighbors()[0]
            count = neighbor.GetTotalNumHs() if neighbor.GetAtomicNum() == 6 else 0
            methyl.append("sdtq"[count] if count <= 3 else "?")
    alpha = tuple(
        sum(a.GetTotalNumHs() for a in m.GetAtomWithIdx(x[1]).GetNeighbors() if a.GetAtomicNum() == 6)
        for x in m.GetSubstructMatches(ALPHA)
    )
    return m.HasSubstructMatch(RING), vinyl, alpha, sorted(methyl)


def expand_shortlist(top, measured, retrieved, generated, sample, score, limit):
    n = len(sample["C"])
    expected = re.search(r"H(?![a-z])(\d*)", sample["formula"])
    nh = int(expected[1] or 1) if expected else 0
    total = sum(x.get("integral_reported", x.get("integral")) or 0 for x in sample["H"])
    if not nh or nh != total or not score(top[0]) or score(top[0]).groups in (n, n + 1):
        return top
    protected = set(retrieved) | {r["s"] for r in measured}
    slots = [s for s in top[1:] if s in generated and s not in protected and score(s)]
    extra = [s for s in generated if s not in top and score(s) and score(s).groups == n]
    slots.sort(key=lambda s: score(s).joint)
    extra.sort(key=lambda s: (-score(s).joint, connectivity(s)))
    added = 0
    for candidate, old in zip(extra, slots):
        a, b = score(candidate), score(old)
        if a.h > b.h and a.c > b.c and a.joint - b.joint >= 0.05:
            top.remove(old)
            top.append(candidate)
            added += 1
            if added == limit:
                break
    return top


def spectral_review(order, measured, retrieved, generated, sample, score):
    if len(order) < 2:
        return order
    initial = order[0]
    top = order[:5]
    by = {r["s"]: r for r in measured if r["s"] in top}
    lead = initial
    if initial in by and len(by) > 1:
        raw = by[initial]
        ranked = sorted(by.values(), key=lambda r: -(r["h"] + 2 * r["c"]))
        a, b = ranked[:2]
        if (
            a["h"] + 2 * a["c"] - b["h"] - 2 * b["c"] > 3e-12
            and a["h"] >= raw["h"]
            and a["count_error"] <= raw["count_error"]
        ):
            lead = a["s"]
    if lead == initial and generated and generated[0] in top[1:]:
        x, y = score(lead), score(generated[0])
        if x and y and y.c > x.c and y.joint > x.joint and y.uncorrected < x.uncorrected:
            lead = generated[0]
    top = [lead] + [s for s in top if s != lead]
    pick = local_review(top, measured, retrieved, generated, sample, score)
    if pick not in top:
        droppable = [s for s in top[1:] if score(s)]
        if not droppable:
            return order
        top.remove(min(droppable, key=lambda s: score(s).joint))
    limit = 2 - int(pick not in top)
    top = [pick] + [s for s in top if s != pick]
    top = expand_shortlist(top, measured, retrieved, generated, sample, score, limit)
    return list(dict.fromkeys([*top, *order]))[:10]


def local_review(top, measured, retrieved, generated, sample, score):
    lead = top[0]
    windows = _observed_h(sample["H"])
    if len(top) < 5 or not np.isfinite(windows).all() or not all(map(score, top)):
        return lead
    first = score(lead)
    ring, vinyl, alpha, methyl = groups(lead)
    area = sum(w for lo, hi, w in windows if lo <= 6.5 and hi >= 4.5)
    if not ring and vinyl > area:
        pool = top[1:] + [r["s"] for r in measured[:1]]
        alternatives = [
            s
            for s in pool
            if groups(s)[:2] == (True, 0)
            and score(s)
            and score(s).c > first.c
            and score(s).joint > first.joint
        ]
        if alternatives:
            return max(alternatives, key=lambda s: score(s).joint)
    hydrogens = re.search(r"H(?![a-z])(\d*)", sample["formula"])
    expected = int(hydrogens[1] or 1) if hydrogens else 0
    if expected and not 0.8 * expected <= windows[:, 2].sum() <= 1.1 * expected:
        return lead
    if not alpha or not methyl:
        return lead
    hints = []
    pattern = []
    for (lo, hi, count), p in zip(windows, sample["H"], strict=True):
        mult = (p.get("multiplicity_reported") or p.get("multiplicity") or "").lower().strip()
        couplings = p.get("J_hz") or p.get("j_hz") or []
        if isinstance(couplings, (int, float)):
            couplings = [couplings]
        ppm = (lo + hi) / 2
        if (
            4.3 <= ppm <= 5.9
            and count == 1
            and mult in ("d", "t", "q")
            and len(couplings) == 1
            and 3 <= couplings[0] <= 10
        ):
            hints.append({"d": 1, "t": 2, "q": 3}[mult])
        if 0.45 <= ppm <= 4 and count in (3, 6, 9, 12) and mult in ("s", "d", "t"):
            pattern.extend([mult] * int(count / 3))
    if len(hints) != 1 or tuple(hints) == alpha or sorted(pattern) != methyl:
        return lead
    possible = []
    for s in top[1:]:
        if s not in generated[:3] or s not in retrieved[:3]:
            continue
        _, alkene, vicinal, pattern = groups(s)
        alt = score(s)
        if (
            not alkene
            and vicinal == tuple(hints)
            and pattern == methyl
            and alt.joint >= first.joint - 0.06
            and alt.c >= first.c - 0.05
            and abs(alt.groups - len(sample["C"])) <= 1
        ):
            possible.append(s)
    return possible[0] if len(possible) == 1 else lead
