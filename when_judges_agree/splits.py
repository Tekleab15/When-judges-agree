"""Repeat source partitioning to measure split sensitivity on fixed targets."""

from collections import Counter
from pathlib import Path

import numpy as np

from .analyze import gate, items, save, summary

SPLITS = 1_000
SEED = 20261222


def audit(benchmark, rows, category, rng):
    target = [r for r in rows if r["cat"] == category]
    held = {r["group"] for r in target}
    pool = [r for r in rows if r["group"] not in held]
    groups = sorted({r["group"] for r in pool})
    index = {g: j for j, g in enumerate(groups)}
    support = np.array([r["k"] for r in pool])
    error = np.array([r["wrong"] for r in pool])
    # Each group has equal probability of entering calibration or evaluation.
    sample = rng.integers(0, 2, (SPLITS, len(groups)), dtype=np.int8) == 0
    cal = sample[:, [index[r["group"]] for r in pool]]
    d = np.count_nonzero(cal & (support >= 2), axis=1)
    if not d.min():
        raise ValueError("Empty calibration fold")
    t = np.where(2 * np.count_nonzero(cal & (support == 3), axis=1) >= d, 3, 2)

    decidable = (~cal) & (support >= 2)
    retained = (~cal) & (support >= t[:, None])
    if not retained.sum(axis=1).min():
        raise ValueError("No retained source decisions in a split")
    sc = retained.sum(1) / decidable.sum(1)
    sr = (retained * error).sum(1) / retained.sum(1)
    sg = (decidable * error).sum(1) / decidable.sum(1) - sr
    scored = {k: summary(target, k) for k in (2, 3)}

    def target_values(key):
        return np.array([scored[k][key] for k in t])

    tr, tc, tg = map(target_values, ("risk", "coverage", "gain"))
    for j in range(0, SPLITS, 100):
        selected = [r for r, flag in zip(pool, cal[j]) if flag]
        other = [r for r, flag in zip(pool, cal[j]) if not flag]
        if gate(selected, 0.5) != t[j]:
            raise ValueError("Vectorized threshold disagrees with direct calculation")
        estimate = summary(other, t[j])
        np.testing.assert_allclose(
            [sr[j], sc[j], sg[j]], [estimate["risk"], estimate["coverage"], estimate["gain"]]
        )
    counts = Counter(t.tolist())
    out = dict(
        benchmark=benchmark, target=category, repeats=SPLITS,
        k2=counts[2], k3=counts[3], k4=0, k5=0,
        target_below_floor=int((tc < 0.5).sum()), target_higher_risk=int((tr > sr).sum()),
        source_help_target_harm=int(((sg > 0) & (tg < 0)).sum()),
        source_harm_target_help=int(((sg < 0) & (tg > 0)).sum()),
    )
    for name, values in (("delta_risk", tr-sr), ("delta_coverage", tc-sc), ("delta_gain", tg-sg)):
        for label, value in zip(("q025", "median", "q975"), np.quantile(values, [0.025, 0.5, 0.975])):
            out[name + "_" + label] = value
    return out


def run(data: Path, results: Path):
    rng = np.random.default_rng(SEED)
    rows_out = []
    for benchmark in ("RB", "VL"):
        rows = items(data, benchmark)
        for category in sorted({r["cat"] for r in rows}):
            rows_out.append(audit(benchmark, rows, category, rng))
    save(results / "split_check.csv", rows_out)
