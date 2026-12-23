"""Run one stage of the analysis or the entire CPU pipeline."""

import argparse
import sys
from pathlib import Path

from . import analyze, consensus, splits
from .inputs import ensure_inputs
from .prepare import prepare
from .report import write_report
from .verify import verify


def show(rows, threshold):
    print("Case     Votes   Reference  Majority    Accepted   Reason")
    for r in rows:
        accepted = r["k"] >= threshold
        if not r["k"]:
            reason = "unresolved panel"
        elif not accepted:
            reason = "below threshold"
        else:
            reason = "reference disagreement" if r["wrong"] else "reference match"
        print(f"{r['test_row']:<8} {r['v']:<7} {r['gold']:<10} {r['win']:<11} "
              f"{'yes' if accepted else 'no':<10} {reason}")


def demo():
    """A small worked example that does not read or download benchmark files."""
    def example(i, task, votes, gold):
        ref = dict(category=task, image_group=f"{i:02x}", reference=gold,
                   source="synthetic", test_row=str(i))
        return consensus.decision(ref, votes)

    cal = [example(i, "source", v, "A") for i, v in enumerate(["AAA", "BBB", "ABA", "BAB"])]
    t = analyze.gate(cal, 0.5)
    print(f"Synthetic votes. Two of four calibration cases are unanimous. Threshold = {t}/3.")
    target = [example(i, "target", v, gold) for i, (v, gold) in enumerate(
        [("AAA", "A"), ("BBA", "A"), ("ABB", "B"), ("BBB", "A"), ("A-A", "A")], 1
    )]
    show(target, t)
    stats = analyze.summary(target, t)
    print(f"Eligible {stats['decidable']}/{stats['n']}, accepted {stats['accepted']}. "
          f"Coverage {stats['coverage']:.1%}, gross coverage {stats['gross']:.1%}, "
          f"accepted error {stats['risk']:.1%}.")


def inspect_row(work, index):
    data = work / "data"
    row = next((r for r in analyze.read(data / "panel_cohort.csv")
                if int(r["test_row"]) == index), None)
    if row is None:
        raise ValueError(f"Row {index} is outside the aligned cohort")
    print(f"{row['category']} / {row['item_id']} / zero-based test row {index}")
    print("A and B are stored candidate identities. x marks a failed parse.")
    members = []
    for judge in consensus.JUDGES[:2]:
        members.append(consensus.vote(row[judge]))
        print(f"{judge:10} {row[judge]} -> {members[-1]}")
    members.append(consensus.jev_vote(row["p_first"]))
    print(f"JEV        {row['p_first']} -> {members[-1]}")
    fold = next(r for r in analyze.read(work / "results" / "transfer.csv")
                if r["benchmark"] == "VL" and r["target"] == row["category"])
    print(f"Source-calibrated threshold = {fold['threshold']}/3.")
    show([consensus.decision(row, "".join(members))], int(fold["threshold"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("demo", "fetch", "prepare", "analyze",
                                         "inspect", "verify", "report", "reproduce"))
    parser.add_argument("--work", type=Path, default=Path("work"), help="Local output directory")
    parser.add_argument("--inputs", type=Path, help="Raw cache, default WORK/inputs")
    parser.add_argument("--offline", action="store_true", help="Require cached raw files")
    parser.add_argument("--row", type=int, help="Zero-based public vision row for inspect")
    args = parser.parse_args()
    if args.step == "inspect" and args.row is None:
        parser.error("inspect requires --row INDEX")
    if args.row is not None and args.step != "inspect":
        parser.error("--row belongs to inspect")
    work = args.work
    raw = args.inputs or work / "inputs"
    data, results = work / "data", work / "results"
    full = args.step == "reproduce"
    try:
        if args.step == "demo":
            demo()
        if args.step == "inspect":
            inspect_row(work, args.row)
        if full or args.step in ("fetch", "prepare"):
            ensure_inputs(raw, download=not args.offline and args.step != "prepare")
        if full or args.step == "prepare":
            prepare(raw, data)
            print(f"Prepared {data}")
        if full or args.step == "analyze":
            consensus.run(data, results)
            analyze.run(data, results)
            splits.run(data, results)
            print(f"Wrote {results}")
        if full or args.step == "verify":
            verify(work)
        if full or args.step == "report":
            write_report(results, work / "report")
            print(f"Open {work / 'report' / 'summary.md'}")
    except (OSError, ValueError, ImportError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
