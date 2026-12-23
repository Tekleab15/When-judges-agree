"""Independently recount decisions and check the pinned numerical output."""

import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from .analyze import read


def check(condition, detail):
    if not condition:
        raise ValueError(f"Verification failed: {detail}")


def recount(data: Path, results: Path):
    """Use display order and choice numbers rather than the panel parser."""
    counts = defaultdict(Counter)
    for row in read(data / "displayed_runs.csv"):
        if row["number"] == "-1":
            continue
        chose_a = (row["number"] == "1") == (row["order"] == "AB")
        counts[row["test_row"], row["judge"]][chose_a] += 1
    rows = read(data / "panel_cohort.csv")
    votes = {r["test_row"]: r for r in read(data / "vl.csv")}
    check(len(rows) == len(votes) == 1194, "aligned vision items")
    names = ["GPT4o", "Claude35", "JEV"]
    samples = defaultdict(list)
    for r in rows:
        key, cat = r["test_row"], r["category"]
        v = []
        for judge in names[:2]:
            c = counts[key, judge]
            v.append(None if c[True] == c[False] else c[True] > c[False])
        p = Decimal(r["p_first"])
        v.append(None if p == Decimal("0.5") else p > Decimal("0.5"))
        tag = "".join("-" if x is None else ("A" if x else "B") for x in v)
        check(tag == votes[key]["votes"], f"vision row {key}")
        if None in v:
            continue
        gold = r["reference"] == "A"
        for i, judge in enumerate(names):
            samples[cat, judge].append(v[i] != gold)
            for j in range(i + 1, 3):
                if v[i] == v[j]:
                    samples[cat, judge + "+" + names[j]].append(v[i] != gold)
        samples[cat, "majority"].append((sum(v) >= 2) != gold)
        if len(set(v)) == 1:
            samples[cat, "unanimity"].append(v[0] != gold)

    for row in read(results / "judges_and_pairs.csv"):
        vals = samples[row["task"], row["rule"]]
        check((len(vals), sum(vals)) == (int(row["count"]), int(row["errors"])),
              f"{row['task']} {row['rule']}")
    effects = read(results / "third_judge.csv")
    for row in effects:
        task = row["task"]
        pair, trio = samples[task, row["baseline_pair"]], samples[task, "unanimity"]
        check(len(pair) - len(trio) == int(row["removed"]), "removed count")
        check(sum(pair) - sum(trio) == int(row["removed_errors"]), "removed errors")
        reduction = sum(pair) / len(pair) - sum(trio) / len(trio)
        check(abs(reduction - float(row["change"])) < 1e-7, "third vote contrast")
    for row in read(results / "transfer.csv"):
        delta = float(row["delta_base"]) - float(row["delta_gain"])
        check(abs(delta - float(row["delta_risk"])) < 3e-8, "transfer identity")
        if row["benchmark"] == "VL":
            total = sum(float(x["gain_component"]) for x in effects if x["task"] == row["target"])
            check(abs(total - float(row["t_gain"])) < 3e-8, "gain decomposition")


def verify(work: Path):
    recount(work / "data", work / "results")
    expected = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))
    failed = []
    for relative, digest in expected.items():
        with (work / relative).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                failed.append(relative)
    check(not failed, f"CSV mismatch in {failed}. Check pinned package versions and unchanged inputs.")
    print(f"Independent recount passed. All {len(expected)} CSV files match the reference run.")
