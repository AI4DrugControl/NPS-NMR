import argparse
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import exp
from pathlib import Path
from statistics import median

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator as fg
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Peak:
    low: float
    high: float
    weight: float | None = None

    @property
    def ppm(self):
        return (self.low + self.high) / 2


def peak_score(query, reference, proton, prediction=False):
    if not query or not reference:
        return None
    if proton:
        sigma = 0.32 if prediction else 0.14
    else:
        sigma = 3.5 if prediction else 1.4
    cutoff = 3 * sigma
    inv_two_sigma_sq = 0.5 / sigma**2
    use_integrals = proton and all(peak.weight is not None for peak in (*query, *reference))
    if use_integrals:
        query_sum = sum(peak.weight for peak in query)
        reference_sum = sum(peak.weight for peak in reference)
        query_weights = [peak.weight / query_sum for peak in query]
        reference_weights = [peak.weight / reference_sum for peak in reference]
    else:
        query_weights = [0.0] * len(query)
        reference_weights = [0.0] * len(reference)
    count_weight = (0.75 if use_integrals else 1.0) * 2.0 / (len(query) + len(reference))
    previous = [0.0] * (len(reference) + 1)
    ref_values = list(zip(reference, reference_weights))
    for q, q_weight in zip(query, query_weights):
        current = [0.0]
        for j, (r, r_weight) in enumerate(ref_values):
            value = max(previous[j + 1], current[-1])
            distance = max(q.low - r.high, r.low - q.high, 0.0)
            if distance <= cutoff:
                position = math.exp(-(distance**2) * inv_two_sigma_sq)
                range_span = max(q.high, r.high) - min(q.low, r.low)
                overlap = max(min(q.high, r.high) - max(q.low, r.low), 0.0)
                range_adjustment = 1.0 / (1.0 + max(0.0, range_span - distance - overlap) / (8 * sigma))
                gain = position * range_adjustment * (count_weight + 0.25 * min(q_weight, r_weight))
                value = max(value, previous[j] + gain)
            current.append(value)
        previous = current
    return min(1.0, previous[-1])


def _closest(arr, x):
    j = bisect_left(arr, x)
    return min(abs(x - arr[max(0, j - 1)]), abs(x - arr[min(j, len(arr) - 1)]))


def shape(a, b, scale):
    x = sorted(p.ppm for p in a)
    y = sorted(p.ppm for p in b)
    n, m = len(x), len(y)

    offsets = [0.0]
    if min(n, m) >= 4:
        offsets.extend((median(y) - median(x), median(yy - xx for xx, yy in zip(x, y))))
        offsets.extend(
            [
                median(min(y, key=lambda v: abs(v - u)) - u for u in x),
                median(u - min(x, key=lambda v: abs(v - u)) for u in y),
            ]
        )
    tests = []
    for d in set(offsets):
        if abs(d) > 3 * scale:
            continue
        errors = sorted([_closest(y, t + d) / scale for t in x] + [_closest(x, t - d) / scale for t in y])
        tight = sum(exp(-v * v / 0.18) for v in errors) / len(errors)
        mid = sum(exp(-v * v / 2.0) for v in errors) / len(errors)
        wide = sum(exp(-v * v / 12.0) for v in errors) / len(errors)
        tests.append(
            (
                mid + 0.25 * wide - 0.01 * abs(d) / scale,
                mid,
                wide,
                tight,
                abs(d) / scale,
                errors[int(0.80 * (len(errors) - 1))],
            )
        )
    _, mid, wide, tight, shift, err = max(tests)
    same = float(n == m)
    ratio = min(n, m) / max(n, m)

    def spacings(p):
        return sorted(t - s for s, t in zip(p, p[1:]))

    if min(n, m) > 1:
        sx, sy = spacings(x), spacings(y)
        spacing = (
            sum(exp(-0.5 * (_closest(sy, t) / scale) ** 2) for t in sx)
            + sum(exp(-0.5 * (_closest(sx, t) / scale) ** 2) for t in sy)
        ) / (len(sx) + len(sy))
    else:
        spacing = 0.0
    return [ratio, same, mid, wide, tight, shift, min(err, 4.0), spacing]


def extra(H, C, h, c):
    a, b = shape(H, h, 0.14), shape(C, c, 1.4)
    return [round(t, 7) for t in a + b + [min(a[2], b[2]), min(a[3], b[3]), a[0] * b[0], a[5] * b[5]]]


def features(m):
    x = m[0]
    h, c = x["h"], x["c"]
    return [h, c, min(h, c), max(h, c), x["adj_h"], x["adj_c"], h * c, abs(c - h), *x["shape"]]


def normalize(peaks, epsilon=0):
    result = []
    for peak in sorted(peaks, key=lambda value: (value.ppm, value.low, value.high)):
        if (
            result
            and abs(peak.low - result[-1].low) <= epsilon
            and abs(peak.high - result[-1].high) <= epsilon
        ):
            previous = result.pop()
            weight = (
                previous.weight + peak.weight
                if previous.weight is not None and peak.weight is not None
                else None
            )
            peak = Peak(min(previous.low, peak.low), max(previous.high, peak.high), weight)
        result.append(peak)
    return tuple(result)


def near(left, right, tolerance):
    return len(left) == len(right) and all(
        max(abs(p.low - q.low), abs(p.high - q.high)) <= tolerance for p, q in zip(left, right)
    )


def center_score(a, b, proton):
    n, m = len(a), len(b)
    if min(n, m) < 4:
        return peak_score(a, b, proton)
    radius = 0.20 if proton else 2.0
    raw = peak_score(a, b, proton)

    size = min(n, m)
    offsets = [
        median(
            a[round((n - 1) * j / (size - 1))].ppm - b[round((m - 1) * j / (size - 1))].ppm
            for j in range(size)
        ),
        median(min((x.ppm - y.ppm for x in a), key=abs) for y in b),
    ]
    best = raw
    for d in set(offsets):
        if not 0 < abs(d) <= radius:
            continue
        shifted = tuple(Peak(v.low + d, v.high + d, v.weight) for v in b)
        best = max(best, peak_score(a, shifted, proton))
    return best


def logistic(m, model):
    if not m:
        return 0.0
    x = features(m)
    z = (
        sum(
            (a - b) / c * w
            for a, b, c, w in zip(x, model["mean"], model["sd"], model["weight"], strict=True)
        )
        + model["intercept"]
    )
    return round(1 / (1 + exp(-max(-40.0, min(40.0, z)))), 7)


def fit_logit(rows):
    from scipy.optimize import minimize
    from scipy.special import expit

    n = Counter((d, r["correct"], r["key"]) for d, r in rows)
    n_class = Counter((d, c) for d, c, k in n)
    weights = np.array(
        [
            (0.70 if d == "public" else 0.30) / n_class[d, r["correct"]] / n[d, r["correct"], r["key"]]
            for d, r in rows
        ]
    )
    weights /= weights.sum()
    x = np.array([features(v["m"]) for d, v in rows])
    y = np.array([float(v["correct"]) for d, v in rows])
    avg = np.average(x, axis=0, weights=weights)
    sd = np.maximum(0.01, np.sqrt(np.average((x - avg) ** 2, axis=0, weights=weights)))
    X = np.column_stack((np.ones(len(x)), (x - avg) / sd))

    def objective(w):
        z = X @ w
        p = expit(z)
        penalty = 0.004
        grad = X.T @ ((p - y) * weights)
        grad[1:] += penalty * w[1:]
        return np.dot(weights, np.logaddexp(0, z) - y * z) + penalty / 2 * (w[1:] @ w[1:]), grad

    ans = minimize(
        objective,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 300},
    )
    if not ans.success:
        raise RuntimeError(ans.message)
    return dict(
        mean=np.round(avg, 9).tolist(),
        sd=np.round(sd, 9).tolist(),
        weight=np.round(ans.x[1:], 9).tolist(),
        intercept=round(float(ans.x[0]), 9),
    )


def matched(carbons, obs):
    unique = {}
    for record in carbons:
        unique.setdefault(record[1], record)
    sites = sorted(unique.values(), key=lambda t: t[0])
    obs = sorted(obs)
    x = np.array([r[0] for r in sites])
    y = np.array(obs)
    diff = y[None, :] - x[:, None]
    equal = len(x) == len(y)
    if equal:
        i = j = np.arange(len(x))
    else:
        i, j = linear_sum_assignment(np.minimum(abs(diff), 12.0))
    for u, v in zip(i, j):
        delta = float(diff[u, v])
        if abs(delta) > 12:
            continue

        weight = (1.0 if equal else 0.5) / (1 + (delta / 6) ** 2)
        yield sites[u], delta, weight


@lru_cache(maxsize=4096)
def key(s):
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(s)
        if not m or not m.GetNumAtoms():
            raise ValueError("Invalid structure")
        k = Chem.MolToInchiKey(m)[:14]
    if not k:
        raise ValueError("No connectivity key")
    return k


def records(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def peaks(sample):
    def peak(item, proton):
        if not isinstance(item, dict):
            item = {"ppm": item}
        low, high = sorted(map(float, item.get("range_ppm") or [item["ppm"]] * 2))
        w = item.get("integral_reported", item.get("integral")) if proton else None
        if not all(map(math.isfinite, [low, high])) or (w is not None and (not math.isfinite(w) or w < 0)):
            raise ValueError("Invalid chemical shift or area")
        return Peak(low, high, w or None)

    return tuple(normalize([peak(v, nuc == "H") for v in sample[nuc]]) for nuc in ("H", "C"))


def reference_hits(query, references, training=False):
    H, C = query
    best = {}
    for s, h, c in references:
        if not h or not c or (training and (near(H, h, 0.015) or near(C, c, 0.15))):
            continue
        a, b = peak_score(H, h, True), peak_score(C, c, False)
        raw = (a + b) / 2
        if s in best and best[s]["raw"] >= raw:
            continue
        best[s] = dict(
            s=s,
            h=a,
            c=b,
            raw=raw,
            adj_h=center_score(H, h, True),
            adj_c=center_score(C, c, False),
            nh=min(len(H), len(h)),
            nc=min(len(C), len(c)),
            complete=all(p.weight is not None for p in (*H, *h)),
            count_error=abs(len(C) - len(c)),
            shape=extra(H, C, h, c),
        )
    return sorted(best.values(), key=lambda x: (-x["raw"], x["s"]))


def assess(hits, matcher):
    if not hits:
        return 0.0, 0.0, False
    top = hits[0]
    gap = top["raw"] - hits[1]["raw"] if len(hits) > 1 else 1.0
    usable = (
        top["complete"] and top["nh"] >= 3 and top["nc"] >= 4 and min(top["adj_h"], top["adj_c"]) >= 0.40
    )
    return logistic(hits, matcher) if matcher else 0.0, gap, usable


MORGAN = fg.GetMorganGenerator(radius=3, includeRedundantEnvironments=True, includeChirality=False)


def carbon_sites(s, shifts):
    m = Chem.MolFromSmiles(s)
    ranks = Chem.CanonicalRankAtoms(m, breakTies=False, includeChirality=False)
    info = fg.AdditionalOutput()
    info.AllocateBitInfoMap()
    MORGAN.GetSparseCountFingerprint(m, additionalOutput=info)
    env = [[0] * 4 for _ in ranks]
    for code, pairs in info.GetBitInfoMap().items():
        for i, r in pairs:
            env[i][r] = str(code)
    atoms = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 6 and a.GetIsotope() in (0, 13)]
    return [(v, ranks[i], env[i]) for v, i in zip(shifts, atoms, strict=True)]


def correct(sites, tables):
    values = []
    for ppm, _, env in sites:
        z = 0.0
        for table, k in zip(tables, env, strict=True):
            total, count = table.get(k, (0, 0))
            z = (total + 4 * z) / (count + 4)
        values.append(round(ppm + max(-6, min(6, z)), 4))
    return values


def fit(rows, predictor):
    grouped = defaultdict(list)
    counts = Counter()
    for r in rows:
        s = r["smiles"]
        if CalcMolFormula(Chem.MolFromSmiles(s)) != r["formula"]:
            raise ValueError("Inconsistent molecular formula")
        h, c = peaks(r)
        if h and c:
            grouped[r["formula"]].append((s, h, c, r.get("source", "library")))
            counts[key(s)] += 1
    if not counts:
        raise ValueError("No paired spectra")
    tables = [defaultdict(lambda: [0.0, 0.0]) for _ in range(4)]
    evidence = []
    for group in grouped.values():
        ref = [(s, h, c) for s, h, c, _ in group]
        for s, h, c, source in group:
            k = key(s)
            hits = reference_hits((h, c), ref, True)
            other = [x for x in hits if key(x["s"]) != k]
            if len(other) < len(hits):
                evidence.append((source, dict(key=k, correct=key(hits[0]["s"]) == k, m=hits[:2])))
            if other:
                evidence.append((source, dict(key=k, correct=False, m=other[:2])))
            pred = predictor(s)
            if pred["eligible"]:
                sites = carbon_sites(s, pred["c"])
                for site, delta, w in matched(sites, [p.ppm for p in c]):
                    for table, code in zip(tables, site[2], strict=True):
                        table[code][0] += w * delta / counts[k]
                        table[code][1] += w / counts[k]
    if len({v["correct"] for _, v in evidence}) < 2:
        raise ValueError("Reference calibration requires both correct and incorrect matches")
    return dict(matcher=fit_logit(evidence), tables=tables)


if __name__ == "__main__":
    from shifts import ShiftPredictor

    p = argparse.ArgumentParser(description="Fit spectral corrections using paired training spectra.")
    p.add_argument("--train", required=True)
    p.add_argument("--shifts", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = fit(records(a.train), ShiftPredictor(a.shifts))
    a.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
