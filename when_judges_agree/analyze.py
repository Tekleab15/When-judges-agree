"""Calibration and held-out evaluation for panels with complete, strict majorities."""

import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

DRAWS = 2_000
SEEDS = {"RB": 12222026, "VL": 23122026}


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path: Path, rows: list[dict]) -> None:
    """Match the published precision. Blank cells represent undefined rates."""
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return round(value, 8) if np.isfinite(value) else ""
        return value

    if not rows:
        raise ValueError(f"No rows to write to {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: cell(v) for k, v in row.items()})


def decision(row: dict) -> dict:
    """Convert three candidate indices to one decision. A missing vote is -1."""
    votes = [int(row[f"v{i}"]) for i in (1, 2, 3)]
    complete = -1 not in votes
    winner, count = Counter(votes).most_common(1)[0]
    support = count if complete and count >= 2 else 0
    gold = int(row["gold"])
    return dict(
        item=row["item"], cat=row["category"], group=row["group"], k=support, m=3,
        wrong=int(support > 0 and winner != gold), complete=complete,
        errs=[int(v != gold) for v in votes] if complete else None,
    )


def items(data: Path, benchmark: str) -> list[dict]:
    raw = read(data / f"{benchmark.lower()}.csv")
    options = range(4 if benchmark == "RB" else 2)
    for row in raw:
        if int(row["gold"]) not in options or any(
            int(row[k]) != -1 and int(row[k]) not in options for k in ("v1", "v2", "v3")
        ):
            raise ValueError(f"Invalid candidate for {row['item']}")
    rows = [decision(row) for row in raw]
    if not rows or len({r["item"] for r in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate {benchmark} items")
    return rows


def summary(rows, t):
    """Return raw counts as well as conditional coverage, gross coverage and risk."""
    dec = [x for x in rows if x["k"]]
    kept = [x for x in dec if x["k"] >= t]
    n, d, a = len(rows), len(dec), len(kept)
    errors = sum(x["wrong"] for x in kept)
    baseline = sum(x["wrong"] for x in dec)
    risk = errors / a if a else np.nan
    base = baseline / d if d else np.nan
    return dict(
        n=n, groups=len({x["group"] for x in rows}),
        complete=sum(x["complete"] for x in rows), decidable=d, base_errors=baseline,
        accepted=a, errors=errors, coverage=a / d if d else np.nan,
        gross=a / n if n else np.nan, risk=risk, base=base, gain=base - risk,
    )


def gate(rows, budget):
    """Pick the strictest majority threshold meeting the coverage floor, label-free."""
    support = [x["k"] for x in rows if x["k"]]
    if not support or not 0 < budget <= 1:
        raise ValueError("Need decidable calibration data and a floor in (0, 1]")
    m = rows[0]["m"]
    return max(
        t for t in range(m // 2 + 1, m + 1)
        if sum(k >= t for k in support) >= budget * len(support)
    )


def split(rows, category, reverse=False):
    """Purge target clusters before splitting the source by its hash's first bit."""
    target = [r for r in rows if r["cat"] == category]
    held = {r["group"] for r in target}
    calibration, evaluation = [], []
    for row in rows:
        if row["group"] in held:
            continue
        first_bit_zero = int(row["group"][0], 16) < 8
        (calibration if first_bit_zero != reverse else evaluation).append(row)
    return calibration, evaluation, target


def _indices(rng, groups):
    for start in range(0, DRAWS, 100):
        yield rng.integers(groups, size=(min(DRAWS - start, 100), groups))


def bootstrap(rows, t, rng):
    """Resample whole groups within category, sharing draws across both policies."""
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros(5)))
    for r in rows:
        accepted = r["k"] >= t
        counts[r["cat"]][r["group"]] += [
            1, r["k"] > 0, r["wrong"], accepted, accepted * r["wrong"]
        ]
    samples = np.zeros((DRAWS, 5))
    for category in sorted(counts):
        groups = counts[category]
        array = np.stack([groups[k] for k in sorted(groups)])
        for i, indices in enumerate(_indices(rng, len(array))):
            samples[100 * i:100 * (i + 1)] += array[indices].sum(axis=1)
    n, d, baseline, a, errors = samples.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(risk=errors/a, coverage=a/d, gross=a/n,
                    base=baseline/d, gain=baseline/d - errors/a)


def interval(out, key, values):
    valid = values[np.isfinite(values)]
    out[key + "_draws"] = len(valid)
    limits = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
    out[key + "_lo"], out[key + "_hi"] = limits


def folds(bench, rows, budget, variant, reverse, rng=None):
    """One result per target. Calibration rows never enter source error estimates."""
    for category in sorted({x["cat"] for x in rows}):
        cal, src, target = split(rows, category, reverse)
        t = gate(cal, budget)
        info = dict(
            benchmark=bench, target=category, variant=variant, reverse=int(reverse),
            floor=budget, threshold=t, m=rows[0]["m"],
            purged=len(rows) - len(cal) - len(src) - len(target),
        )
        for prefix, subset in (("cal", cal), ("s", src), ("t", target)):
            for key, value in summary(subset, t).items():
                if prefix != "cal" or key in ("n", "decidable", "accepted", "coverage"):
                    info[f"{prefix}_{key}"] = value
        for field in ("risk", "coverage", "gross", "base", "gain"):
            info["delta_" + field] = info["t_" + field] - info["s_" + field]
        if rng is not None:
            s, h = bootstrap(src, t, rng), bootstrap(target, t, rng)
            for key in h:
                interval(info, "t_" + key, h[key])
                interval(info, "s_" + key, s[key])
                interval(info, "delta_" + key, h[key] - s[key])
        yield info


def transfer_rng(bench, rows):
    """Preserve the trio's second RNG block in the original seven-panel screen."""
    rng = np.random.default_rng(SEEDS[bench])
    if bench == "VL":
        # The earlier panel used the same clusters. Only the shapes of draws matter.
        for category in sorted({x["cat"] for x in rows}):
            for sample in split(rows, category)[1:]:
                for task in sorted({x["cat"] for x in sample}):
                    n = len({x["group"] for x in sample if x["cat"] == task})
                    for _ in _indices(rng, n):
                        pass
    return rng


def run(data: Path, results: Path):
    primary, sensitivity, thresholds, diagnostics, pairs = [], [], [], [], []
    for bench in ("RB", "VL"):
        rows = items(data, bench)
        primary.extend(folds(bench, rows, 0.50, "main", False, transfer_rng(bench, rows)))
        for floor in (0.25, 0.50, 0.75):
            for reverse in (False, True):
                sensitivity.extend(folds(bench, rows, floor, "main", reverse))
        for cat in sorted({x["cat"] for x in rows}) + ["Pooled"]:
            part = [r for r in rows if cat == "Pooled" or r["cat"] == cat]
            for t in (2, 3):
                thresholds.append(dict(benchmark=bench, category=cat, threshold=t, **summary(part, t)))
            # Correlations use all complete panels, including three-way text splits.
            errors = np.asarray([r["errs"] for r in part if r["complete"]])
            cor = np.corrcoef(errors.T)
            for j, k in combinations(range(3), 2):
                pairs.append(dict(benchmark=bench, category=cat, n=len(errors),
                                  j=j+1, k=k+1, correlation=cor[j, k]))
            diagnostics.append(dict(
                benchmark=bench, category=cat, n=len(errors), m=3,
                mean_corr=np.mean(cor[np.triu_indices(3, 1)]),
                effective_m=np.var(errors, axis=0).mean() / np.var(errors.mean(axis=1)),
            ))
    save(results / "transfer.csv", primary)
    save(results / "sensitivity.csv", sensitivity)
    save(results / "thresholds.csv", thresholds)
    save(results / "diagnostics.csv", diagnostics)
    save(results / "pairwise.csv", pairs)
