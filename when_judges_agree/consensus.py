"""Rebuild multimodal votes and compare agreeing pairs to unanimous trios.

The pair comparisons hold the eligible set fixed. The separate native-pair
analysis allows the third judge to be unavailable.
"""

from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from . import analyze as a

JUDGES = ("GPT4o", "Claude35", "JEV")
TASKS = ("General", "Hallucination", "Reasoning")
ROSTERS = {
    "trio": JUDGES,
    "plus_QwenMax": JUDGES + ("QwenMax",),
    "plus_Llama_InternVL": JUDGES + ("Llama", "InternVL"),
}
CONTRAST_SEED = 23122028
DRAWS = 10_000
DEFER = "-"


def vote(choices: str) -> str:
    """Return the strict majority of valid repetitions, ignoring unparsed x."""
    margin = choices.count("A") - choices.count("B")
    return "A" if margin > 0 else "B" if margin < 0 else DEFER


def jev_vote(score: str) -> str:
    """Cast one vote from the released preference for stored candidate A."""
    p = Decimal(score)
    if not p.is_finite() or not 0 <= p <= 1:
        raise ValueError(f"Invalid JEV preference {score!r}")
    return "A" if p > Decimal("0.5") else "B" if p < Decimal("0.5") else DEFER


def balanced(ab: str, ba: str) -> str:
    """Give both display orders equal weight after restoring stored identities."""
    shares = []
    for choices in (ab, ba):
        valid = choices.count("A") + choices.count("B")
        if not valid:
            return DEFER
        shares.append(Fraction(choices.count("A"), valid))
    mean = sum(shares) / 2
    return "A" if mean > 0.5 else "B" if mean < 0.5 else DEFER


def decision(row: dict, votes: str) -> dict:
    """A panel tie or any unresolved member leaves support at zero."""
    complete = DEFER not in votes
    winner = vote(votes) if complete else DEFER
    support = votes.count(winner) if winner != DEFER else 0
    return dict(
        cat=row["category"], group=row["image_group"], m=len(votes),
        k=support, complete=complete, wrong=int(support > 0 and winner != row["reference"]),
        v=votes, gold=row["reference"], win=winner, src=row["source"],
        test_row=row["test_row"],
    )


def _repetitions(runs: list[dict]):
    """Recheck stored candidate identities against the recorded display order."""
    sequences = defaultdict(str)
    by_order = defaultdict(str)
    for run in runs:
        key = (run["test_row"], run["judge"])
        order = run["order"]
        number = int(run["number"])
        if order not in ("AB", "BA") or number not in (-1, 1, 2):
            raise ValueError(f"Invalid display order or choice for {key}")
        choice = "x" if number == -1 else order[number - 1]
        if choice != run["choice"]:
            raise ValueError(f"Candidate swap mismatch for {key}")
        sequences[key] += choice
        by_order[key + (order,)] += choice
    return sequences, by_order


def _trio_record(raw: dict, trio: dict) -> dict:
    votes = trio["v"]
    dissenter = ""
    if trio["k"] == 2:
        dissenter = next(j for j, v in zip(JUDGES, votes) if v != trio["win"])
    return dict(
        item=raw["item_hash"], group=trio["group"], category=trio["cat"],
        test_row=trio["test_row"], gold="AB".index(trio["gold"]),
        **{f"v{i}": "AB".find(v) for i, v in enumerate(votes, start=1)},
        votes=votes, winner=trio["win"], support=trio["k"],
        error=trio["wrong"] if trio["k"] else "", dissenter=dissenter,
    )


def reconstruct(raw: list[dict], runs: list[dict]) -> tuple[list[dict], dict]:
    """Produce the primary vote table and the six robustness scenarios."""
    if not raw or len({r["test_row"] for r in raw}) != len(raw):
        raise ValueError("Expected a nonempty cohort with unique test_row values")
    sequences, by_order = _repetitions(runs)
    records = []
    scenarios = defaultdict(list)
    for row in raw:
        key = row["test_row"]
        for judge in ("GPT4o", "Claude35", "Llama", "InternVL", "QwenMax"):
            if row[judge] != sequences[key, judge]:
                raise ValueError(f"Repetition mismatch for row {key}, judge {judge}")
        jev = jev_vote(row["p_first"])
        votes = vote(row["GPT4o"]) + vote(row["Claude35"]) + jev
        trio = decision(row, votes)
        records.append(_trio_record(row, trio))
        scenarios["trio"].append(trio)

        # Per-order JEV scores are unavailable. Its agreement flag is the only
        # order check possible for that member.
        pair = "".join(
            balanced(by_order[key, j, "AB"], by_order[key, j, "BA"])
            for j in JUDGES[:2]
        )
        stable_jev = jev if row["order_agree"] == "1" else DEFER
        scenarios["balanced_order"].append(decision(row, pair + stable_jev))
        if row["repeated_id"] == "0":
            scenarios["no_duplicate_ids"].append(trio)
        first = "".join(vote(row[j][:1]) for j in JUDGES[:2])
        scenarios["first_record"].append(decision(row, first + jev))
        scenarios["plus_QwenMax"].append(decision(row, votes + vote(row["QwenMax"])))
        extra = vote(row["Llama"]) + vote(row["InternVL"])
        scenarios["plus_Llama_InternVL"].append(decision(row, votes + extra))
    return records, scenarios


def _rates(task: str, complete: list[dict]) -> list[dict]:
    rows = []

    def add(rule, selected, errors):
        rows.append(dict(
            task=task, rule=rule, D=len(complete), count=len(selected), errors=errors,
            risk=errors / len(selected), coverage=len(selected) / len(complete),
        ))

    for i, judge in enumerate(JUDGES):
        add(judge, complete, sum(r["v"][i] != r["gold"] for r in complete))
    for i, j in combinations(range(3), 2):
        pair = [r for r in complete if r["v"][i] == r["v"][j]]
        # In a binary trio an agreeing pair always determines the majority.
        add(f"{JUDGES[i]}+{JUDGES[j]}", pair, sum(r["wrong"] for r in pair))
    unanimous = [r for r in complete if r["k"] == 3]
    add("majority", complete, sum(r["wrong"] for r in complete))
    add("unanimity", unanimous, sum(r["wrong"] for r in unanimous))
    return rows


def _cluster_counts(complete: list[dict]) -> np.ndarray:
    """Group by image, then by rule, with (accepted, errors) for each rule.

    Rule zero is unanimity. Rules 1 through 3 omit one judge in JUDGES order.
    On a split, only the pair omitting the dissenter accepts.
    """
    clusters = defaultdict(lambda: np.zeros((4, 2), dtype=np.int64))
    for r in complete:
        table = clusters[r["group"]]
        if r["k"] == 3:
            table[:] += (1, r["wrong"])
        else:
            dissent = next(i for i, v in enumerate(r["v"]) if v != r["win"])
            table[1 + dissent] += (1, r["wrong"])
    return np.stack([clusters[g] for g in sorted(clusters)])


def _contrasts(counts: np.ndarray) -> np.ndarray:
    """Pair risk minus unanimous risk, with leading axes for bootstrap draws."""
    if np.any(counts[..., 0] == 0):
        raise ValueError("Cannot compare rules with no accepted cases")
    risks = counts[..., 1] / counts[..., 0]
    return risks[..., 1:] - risks[..., :1]


def _effects(task: str, complete: list[dict], rng: np.random.Generator):
    """Resample the same images for all three pair comparisons in each draw."""
    clusters = _cluster_counts(complete)
    totals = clusters.sum(axis=0)
    observed = _contrasts(totals)
    n_images = len(clusters)
    draws = np.empty((DRAWS, 3))
    for start in range(0, DRAWS, 100):
        batch = draws[start : start + 100]
        indices = rng.integers(n_images, size=(len(batch), n_images))
        batch[:] = _contrasts(clusters[indices].sum(axis=1))

    accepted, errors = totals[0]
    effects = []
    for i, judge in enumerate(JUDGES):
        pair_n, pair_errors = totals[1 + i]
        removed = pair_n - accepted
        removed_errors = pair_errors - errors
        excess = removed_errors - removed * errors / accepted
        if not np.isclose(observed[i], excess / pair_n, rtol=0, atol=1e-12):
            raise ArithmeticError("Pair risk identity failed")
        lo, hi = np.quantile(draws[:, i], [0.025, 0.975])
        effects.append(dict(
            task=task, added=judge,
            baseline_pair="+".join(j for j in JUDGES if j != judge),
            pair_N=pair_n, pair_errors=pair_errors, unanimous_N=accepted,
            unanimous_errors=errors, removed=removed, removed_errors=removed_errors,
            removed_matches=removed - removed_errors,
            gain_component=excess / len(complete),
            change=observed[i], point_lo=lo, point_hi=hi,
        ))
    gain = sum(r["gain_component"] for r in effects)
    if not np.isclose(gain, a.summary(complete, 3)["gain"], rtol=0, atol=1e-12):
        raise ArithmeticError("Contributions do not sum to the filtering gain")
    return effects, draws


def _simultaneous_intervals(effects: list[dict], draws: np.ndarray) -> None:
    """One common multiplier across the nine task-by-judge comparisons."""
    center = np.array([r["change"] for r in effects])
    scale = draws.std(axis=0, ddof=1)
    if np.any(scale == 0) or not np.isfinite(scale).all():
        raise ValueError("Undefined bootstrap scale for a pair contrast")
    maxima = (np.abs(draws - center) / scale).max(axis=1)
    critical = np.quantile(maxima, 0.95)
    for row, half_width in zip(effects, critical * scale, strict=True):
        row["sim_lo"] = row["change"] - half_width
        row["sim_hi"] = row["change"] + half_width
        row["critical"] = critical


def _pair_comparisons(trios: list[dict], results: Path) -> None:
    rng = np.random.default_rng(CONTRAST_SEED)
    rates, effects, draws, sources = [], [], [], []
    for task in TASKS:
        complete = [r for r in trios if r["cat"] == task and r["complete"]]
        if not any(r["k"] == 3 for r in complete):
            raise ValueError(f"Missing unanimous cases in {task}")
        rates.extend(_rates(task, complete))
        contrasts, samples = _effects(task, complete, rng)
        effects.extend(contrasts)
        draws.append(samples)
        for source in sorted({r["src"] for r in complete}):
            subset = [r for r in complete if r["src"] == source]
            sources.append(dict(task=task, source=source, **a.summary(subset, 3)))
    _simultaneous_intervals(effects, np.column_stack(draws))
    a.save(results / "judges_and_pairs.csv", rates)
    a.save(results / "third_judge.csv", effects)
    a.save(results / "vl_by_source.csv", sources)


def native_pairs(trios: list[dict]) -> list[dict]:
    """Count agreement requiring only the two named judges to have voted."""
    reports = []
    for i, j in combinations(range(3), 2):
        for task in TASKS + ("Pooled",):
            part = [r for r in trios if r["cat"] == task or task == "Pooled"]
            eligible = [r for r in part if DEFER not in (r["v"][i], r["v"][j])]
            keep = [r for r in eligible if r["v"][i] == r["v"][j]]
            errors = sum(r["v"][i] != r["gold"] for r in keep)
            reports.append(dict(
                task=task, pair=f"{JUDGES[i]}+{JUDGES[j]}", N=len(part),
                both_votes=len(eligible), accepted=len(keep), errors=errors,
                risk=errors / len(keep) if keep else np.nan,
                gross=len(keep) / len(part) if part else np.nan,
            ))
    return reports


def _member_errors(rows, roster):
    """Include complete four-way ties when describing individual members."""
    reports = []
    for task in TASKS:
        part = [r for r in rows if r["cat"] == task and r["complete"]]
        for i, judge in enumerate(roster):
            errors = sum(r["v"][i] != r["gold"] for r in part)
            reports.append(dict(
                task=task, judge=judge, complete=len(part), errors=errors,
                risk=errors / len(part) if part else np.nan,
            ))
    return reports


def run(data: Path, results: Path) -> None:
    """Reconstruct data/vl.csv, then generate the eight supplementary tables."""
    results.mkdir(parents=True, exist_ok=True)
    votes, scenarios = reconstruct(
        a.read(data / "panel_cohort.csv"), a.read(data / "displayed_runs.csv")
    )
    a.save(data / "vl.csv", votes)
    _pair_comparisons(scenarios["trio"], results)
    a.save(results / "pairs_native.csv", native_pairs(scenarios["trio"]))
    checks = [
        fold for name, rows in scenarios.items()
        for fold in a.folds("VL", rows, 0.5, name, False)
    ]
    a.save(results / "robustness.csv", checks)
    for name, roster in ROSTERS.items():
        a.save(results / f"contributions_{name}.csv", _member_errors(scenarios[name], roster))
