"""Render the two benchmarks, judge contributions, and sensitivity checks."""

import csv
from pathlib import Path

TASKS = ("General", "Hallucination", "Reasoning")
JUDGES = {"GPT4o": "GPT-4o", "Claude35": "Claude 3.5 Sonnet", "JEV": "JEV-27B-VL"}
PANELS = {
    "trio": "Trio",
    "plus_QwenMax": "Trio + Qwen-VL-Max",
    "plus_Llama_InternVL": "Trio + Llama-3.2-11B-Vision + InternVL2-8B",
}
RULES = {
    **JUDGES,
    "GPT4o+Claude35": "GPT-4o + Claude",
    "GPT4o+JEV": "GPT-4o + JEV",
    "Claude35+JEV": "Claude + JEV",
    "majority": "Trio majority (2/3)",
    "unanimity": "Trio unanimity (3/3)",
}


def _read(directory, stem, *keys):
    """Index by named columns so file row order cannot change a plot's legend."""
    path = directory / f"{stem}.csv"
    records = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            if key in records:
                raise ValueError(f"Duplicate key {key!r} in {path.name}")
            records[key] = row
    if not records:
        raise ValueError(f"No records in {path.name}")
    return records


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(x) for x in cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def _percent(value):
    return f"{float(value):.1%}" if value != "" else "—"


def _gain(value, digits=1):
    return f"{100 * float(value):+.{digits}f}".replace("-", "−")


def _interval(row, field, bounds):
    return f"{_gain(row[field])} [{_gain(row[bounds + '_lo'])}, {_gain(row[bounds + '_hi'])}]"


def _errors(row, prefix="", denominator="accepted"):
    return (
        f"{row[prefix + 'errors']}/{row[prefix + denominator]} "
        f"({_percent(row[prefix + 'risk'])})"
    )


def _split_rows(contrasts):
    """One 2–1 split belongs to exactly one dissenting judge."""
    for j, name in JUDGES.items():
        yield [name, *(f"{contrasts[t, j]['removed_errors']}/{contrasts[t, j]['removed']}"
                       for t in TASKS)]
    totals = ["All splits"]
    for task in TASKS:
        errors = sum(int(contrasts[task, j]["removed_errors"]) for j in JUDGES)
        removed = sum(int(contrasts[task, j]["removed"]) for j in JUDGES)
        totals.append(f"{errors}/{removed}")
    yield totals


def _summary(results, transfer, contrasts):
    members = _read(results, "judges_and_pairs", "task", "rule")
    robustness = _read(results, "robustness", "variant", "target")
    names = {"RB": "RewardBench 2", "VL": "VL-RewardBench"}
    blocks = [
        "# When judges agree",
        "Each error is a disagreement with the benchmark reference. "
        "The vision trio was chosen after comparing seven configurations. "
        "Its results are exploratory. All intervals condition on the selected panels.",
        "## Table 1 · Transfer to held-out tasks",
        "Choose the strictest threshold retaining at least half the majority decisions "
        "on source calibration items. Arrows compare separate source evaluation items "
        "with the held-out task. Coverage divides accepted cases (A) by majority-decidable "
        "cases (D). Gross coverage includes unresolved inputs in its denominator (N). "
        "Changes use unrounded rates, in percentage points (pp), with pointwise 95% cluster bootstrap intervals. "
        "A positive risk change means more errors per accepted decision.",
        _table(
            ["Benchmark", "Target", "Votes", "A/D", "A/N", "Coverage", "Error", "Change (pp) [95%]"],
            (
                [
                    names[bench], task, f"{r['threshold']}/{r['m']}",
                    f"{r['t_accepted']}/{r['t_decidable']}", _percent(r["t_gross"]),
                    f"{_percent(r['s_coverage'])} → {_percent(r['t_coverage'])}",
                    f"{_percent(r['s_risk'])} → {_percent(r['t_risk'])}",
                    _interval(r, "delta_risk", "delta_risk"),
                ]
                for (bench, task), r in sorted(transfer.items())
            ),
        ),
        "### Figure 1 · Error reduction from unanimity",
        "![Majority error minus unanimous error, with paired pointwise 95% intervals](filter_gain.png)",
        "[Vector PDF](filter_gain.pdf) · Positive values favor unanimity. "
        "The comparison holds the target task fixed.",
        "## Table 2 · Members, pairs and the trio",
        "Cells show errors over evaluated cases and the corresponding rate. "
        "All rows start with complete trios. Pair rules retain only cases where both "
        "judges agree. The first three rows evaluate the individual votes on that same pool.",
        _table(
            ["Rule", *TASKS],
            ([name, *(_errors(members[t, rule], denominator="count") for t in TASKS)]
             for rule, name in RULES.items()),
        ),
        "## Table 3 · Decisions sent to review by the third judge",
        "Each cell counts errors removed over all decisions removed. The remaining "
        "cases in that cell were reference matches. Each 2–1 split appears exactly once.",
        _table(["Dissenter", *TASKS], _split_rows(contrasts)),
        "### Figure 2 · Requiring a third vote",
        "![Pair error minus trio error, with simultaneous 95% intervals](pair_gain.png)",
        "[Vector PDF](pair_gain.pdf) · Each comparison starts with agreements between the "
        "other two judges. Positive changes favor the trio. Intervals cover the nine "
        "contrasts simultaneously. Only the final column adds across judges to give "
        "the total gain over majority voting within a task.",
        _table(
            ["Task", "Added judge", "Errors removed", "Matches removed",
             "Pair − trio error (pp) [95%]", "Gain component (pp)"],
            (
                [r["task"], JUDGES[r["added"]], r["removed_errors"], r["removed_matches"],
                 _interval(r, "change", "sim"), _gain(r["gain_component"], 2)]
                for r in contrasts.values()
            ),
        ),
        "## Table 4 · Panel expansion",
        "Each panel has its own eligible cases and source-calibrated thresholds. "
        "Incomplete panels and tied votes go to review. Cells give errors over "
        "accepted cases and the error rate.",
        _table(
            ["Panel", "Votes in task order", *TASKS],
            (
                [name, ", ".join(robustness[key, t]["threshold"] for t in TASKS),
                 *(_errors(robustness[key, t], "t_") for t in TASKS)]
                for key, name in PANELS.items()
            ),
        ),
    ]
    blocks.extend(_checks(results))
    return "\n\n".join(blocks) + "\n"


def _checks(results):
    """Compact secondary diagnostics to help audit the denominators."""
    thresholds = _read(results, "thresholds", "benchmark", "category", "threshold")
    diagnostics = _read(results, "diagnostics", "benchmark", "category")
    pairwise = _read(results, "pairwise", "benchmark", "category", "j", "k")
    sensitivity = _read(results, "sensitivity", "benchmark", "target", "reverse", "floor")
    partitions = _read(results, "split_check", "benchmark", "target")
    native = _read(results, "pairs_native", "task", "pair")
    sources = _read(results, "vl_by_source", "task", "source")

    yield "## Additional checks"
    yield (
        "RB denotes RewardBench 2 and VL denotes VL-RewardBench. "
        "Pooled rates weight each decision equally. Dependence measures use complete panels."
    )
    rows = []
    for bench in ("RB", "VL"):
        d = diagnostics[bench, "Pooled"]
        correlations = [
            float(r["correlation"]) for (b, task, _, _), r in pairwise.items()
            if b == bench and task == "Pooled"
        ]
        rows.append([
            bench, *(_errors(thresholds[bench, "Pooled", k]) for k in ("2", "3")),
            f"{float(d['mean_corr']):.2f}",
            f"{min(correlations):.2f} to {max(correlations):.2f}",
            f"{float(d['effective_m']):.2f}",
        ])
    yield _table(["Benchmark", "2/3 error", "3/3 error", "Mean error correlation",
                  "Range", "Variance-equivalent size"], rows)
    yield "### Sensitivity to source calibration"
    yield _table(
        ["Task", "Votes at 25%, 50%, 75% floors", "Unanimity selections / random splits",
         "Below target floor / random splits"],
        (
            [task, ", ".join(sensitivity[b, task, "0", f]["threshold"] for f in ("0.25", "0.5", "0.75")),
             f"{r['k3']}/{r['repeats']}", f"{r['target_below_floor']}/{r['repeats']}"]
            for (b, task), r in sorted(partitions.items())
        ),
    )
    yield "### Vision pairs when the third vote can be missing"
    yield _table(
        ["Pair", "Both votes available", "Error among agreements", "Gross coverage"],
        (
            [RULES[pair], r["both_votes"], _errors(r), _percent(r["gross"])]
            for (task, pair), r in sorted(native.items()) if task == "Pooled"
        ),
    )
    yield "### Vision gain by underlying source"
    yield _table(
        ["Task", "Source", "Majority cases", "Unanimous error", "Gain (pp)"],
        ([task, name, r["decidable"], _errors(r), _gain(r["gain"])]
         for (task, name), r in sorted(sources.items())),
    )
    yield "### Member errors among complete panels"
    yield "These denominators also include complete panels that tie."
    for key, name in PANELS.items():
        members = _read(results, f"contributions_{key}", "task", "judge")
        labels = {**JUDGES, "QwenMax": "Qwen-VL-Max", "Llama": "Llama-3.2-11B-Vision",
                  "InternVL": "InternVL2-8B"}
        yield _table(
            [name, *TASKS],
            ([label, *(_errors(members[t, j], denominator="complete") for t in TASKS)]
             for j, label in labels.items() if (TASKS[0], j) in members),
        )


def _plots(destination, transfer, contrasts):
    # Headless plotting stays optional until the reporting stage.
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    ink, teal, ochre = "#162f46", "#00675e", "#a14318"
    colors = [ink, ochre, teal]
    shapes = ["D", "s", "o"]

    def frame(ax, limits, ticks, ylimits, title):
        ax.set_xlim(*limits)
        ax.set_ylim(*ylimits)
        ax.set_xticks(ticks)
        ax.axvline(0, color=ink, lw=0.9)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: str(int(x)).replace("-", "−")))
        ax.grid(axis="x", lw=0.48, color="#c9d2d8")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=3)
        ax.set_xlabel(title, fontsize=7.6)
        for spine in ax.spines.values():
            spine.set_visible(False)

    def save(fig, stem):
        fig.savefig(destination / f"{stem}.pdf", metadata={"CreationDate": None, "Creator": "Matplotlib"})
        fig.savefig(destination / f"{stem}.png", dpi=240)

    def entry(ax, y, row, fields, color, shape):
        x, lo, hi = [100 * float(row[v]) for v in fields]
        ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt=shape, color=color,
                    capsize=2.35, lw=1.35, ms=4.3)
        return _gain(row[fields[0]])

    style = {
        "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 7.6,
        "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
    }
    with rc_context(style):
        fig = Figure(figsize=(3.36, 1.37))
        ax = fig.subplots()
        fig.subplots_adjust(left=0.267, right=0.876, top=0.97, bottom=0.32)
        frame(ax, (-6, 15), [-5, 0, 5, 10, 15], (-0.54, 2.54),
              "Majority error minus unanimous error (pp)")
        ax.set_yticks([2, 1, 0], TASKS)
        for i, task in enumerate(TASKS):
            label = entry(ax, 2 - i, transfer["VL", task], ("t_gain", "t_gain_lo", "t_gain_hi"), teal, "o")
            ax.text(1.035, 2 - i, label, color=teal, fontweight="bold",
                    transform=ax.get_yaxis_transform(), va="center")
        save(fig, "filter_gain")

        fig = Figure(figsize=(3.36, 2.68))
        ax = fig.subplots()
        fig.subplots_adjust(left=0.24, right=0.862, top=0.866, bottom=0.165)
        frame(ax, (-11, 19.5), [-10, 0, 10], (-0.65, 10.65), "Pair error minus unanimous trio error (pp)")
        ys = [10, 9, 8, 6, 5, 4, 2, 1, 0]
        ax.axhspan(3.02, 6.98, color="#eef2f4", zorder=-3)
        ax.set_yticks(ys, [task if j == "Claude35" else "" for task, j in contrasts], fontsize=7.2)
        for i, r in enumerate(contrasts.values()):
            color = colors[i % 3]
            label = entry(ax, ys[i], r, ("change", "sim_lo", "sim_hi"), color, shapes[i % 3])
            ax.text(1.023, ys[i], label, color=color, fontweight="bold",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7.1)
        handles = [
            Line2D([], [], color=c, marker=m, lw=0, markersize=4.5, label=label)
            for c, m, label in zip(colors, shapes, ["Add GPT-4o", "Add Claude", "Add JEV"])
        ]
        fig.legend(handles=handles, loc="upper center", frameon=False, ncol=3, handletextpad=0.18,
                   handlelength=0.95, columnspacing=1.2, labelcolor=ink, fontsize=7.4)
        save(fig, "pair_gain")


def write_report(results: Path, destination: Path) -> None:
    """Write summary.md and both PDF/PNG figure pairs from the results directory."""
    transfer = _read(results, "transfer", "benchmark", "target")
    raw = _read(results, "third_judge", "task", "added")
    contrasts = {(t, j): raw[t, j] for t in TASKS for j in JUDGES}
    summary = _summary(results, transfer, contrasts)
    destination.mkdir(parents=True, exist_ok=True)
    _plots(destination, transfer, contrasts)
    (destination / "summary.md").write_text(summary, encoding="utf-8")
