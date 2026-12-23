"""Recover candidate identities and votes from verified benchmark releases."""

import csv
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .templates import render

TEXT_JUDGES = ("tulu", "skywork_qwen", "internlm")
ARCHIVE_MEMBERS = {
    "GPT4o": "gpt-4o-1023",
    "Claude35": "claude-3-5-sonnet-20240620-1023_full",
    "QwenMax": "qwen-vl-max-0809-1025",
    "Llama": "meta-llama-Llama-3.2-11B-Vision-Instruct-1024",
    "InternVL": "InternVL2-8B-1023",
}
TASK = {
    "povid": "Hallucination",
    "rlhf-v": "Hallucination",
    "rlaif-v": "Hallucination",
    "reasoning_tasks": "Reasoning",
    "vlfeedback": "General",
    "wildvision-battle": "General",
}


def _digest(value) -> str:
    """Keep the original JSON representation for the deterministic group split."""
    if not isinstance(value, bytes):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return sha256(value).hexdigest()


def score_vote(scores: list) -> int:
    """Return the unique winning candidate slot, or -1 for unresolved scores."""
    values = []
    for score in scores:
        if isinstance(score, list):
            if len(score) != 1:
                raise ValueError("Expected one scalar per candidate")
            score = score[0]
        values.append(float(score))
    if not values or not all(map(math.isfinite, values)):
        return -1
    best = max(values)
    return values.index(best) if values.count(best) == 1 else -1


def align_text(judge: str, refs: list[dict], trace: dict) -> dict[int, int]:
    """Align by complete rendered input. Some archived IDs differ from reference IDs."""
    columns = ("id", "text", "scores", "subset", "num_correct")
    if any(len(trace[field]) != len(refs) for field in columns):
        raise ValueError(f"{judge}: inconsistent trace lengths")

    index = {}
    for i, ref in enumerate(refs):
        ordered = ref["chosen"] + ref["rejected"]
        text = tuple(render(judge, ref["prompt"], answer) for answer in ordered)
        key = ref["subset"], ref["num_correct"], text
        if key in index:
            raise ValueError(f"{judge}: ambiguous reference row {i}")
        index[key] = i

    votes = {}
    for j, text in enumerate(trace["text"]):
        key = trace["subset"][j], trace["num_correct"][j], tuple(text)
        if key not in index or index[key] in votes:
            raise ValueError(f"{judge}: non-unique or missing match for trace row {j}")
        scores = trace["scores"][j]
        if len(scores) != len(text):
            raise ValueError(f"{judge}: score count mismatch for trace row {j}")
        votes[index[key]] = score_vote(scores)
    return votes


def _text_rows(inputs: Path, refs: list[dict]) -> list[dict]:
    votes = []
    for judge in TEXT_JUDGES:
        trace = json.loads((inputs / f"rb2_{judge}.json").read_bytes())
        votes.append(align_text(judge, refs, trace))

    rows = []
    for i, ref in enumerate(refs):
        if ref["subset"] == "Ties":
            continue
        if (ref["num_correct"], len(ref["chosen"]), len(ref["rejected"])) != (1, 1, 3):
            raise ValueError(f"Unexpected RewardBench 2 candidate count at row {i}")
        answers = ref["chosen"] + ref["rejected"]
        rows.append({
            "item": _digest([ref["subset"], ref["prompt"], answers]),
            "group": _digest(ref["prompt"]),
            "category": ref["subset"],
            "gold": 0,
            **{f"v{j}": v[i] for j, v in enumerate(votes, start=1)},
        })
    if len(rows) != 1763 or len({r["item"] for r in rows}) != len(rows):
        raise ValueError("Unexpected RewardBench 2 cohort or duplicate item")
    return rows


def _key(row: dict) -> tuple:
    return row["id"], row["query"].removeprefix("<image>\n"), tuple(row["response"])


def decode_order(row: dict) -> tuple[str, int, str]:
    """Convert one displayed choice to stored A/B identity and check its logged flag."""
    a, b = row["response"]
    meta = row["meta"]
    prompt = meta["filter_prompt"]
    direct = f"Answer 1: {a}\n\nAnswer 2: {b}" in prompt
    reverse = f"Answer 1: {b}\n\nAnswer 2: {a}" in prompt
    if direct == reverse or int(reverse) != meta["random_number"]:
        raise ValueError("Inconsistent or ambiguous displayed candidate order")
    order = "BA" if reverse else "AB"
    number = meta["filter_number"]
    if number not in (-1, 1, 2) or sorted(row["ranking"]) != [0, 1]:
        raise ValueError("Invalid archive choice or ranking")
    choice = "x" if number == -1 else order[number - 1]
    expected = "doesntMatch"
    if choice != "x":
        expected = "agree" if choice == "AB"[row["ranking"][0]] else "reject"
    if expected != meta["flag_status"]:
        raise ValueError("Recovered choice conflicts with archived agreement flag")
    return order, number, choice


def _archive(path: Path) -> tuple[dict, dict]:
    """Preserve source line numbers and repetition order without extracting files."""
    comparisons = {}
    runs = defaultdict(list)
    with ZipFile(path) as archive:
        for judge, stem in ARCHIVE_MEMBERS.items():
            with archive.open(f"infer_results/{stem}.jsonl") as stream:
                for line_no, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row and set(row) == {"0"}:
                        row = row["0"]
                    if not row:
                        continue
                    item = _digest([row["id"], row["image_path"], row["query"], row["response"]])
                    source = row["image_path"].split("/")[1]
                    info = _key(row), row["ranking"], source
                    if comparisons.setdefault(item, info) != info:
                        raise ValueError(f"{stem}:{line_no}: incompatible repeated comparison")
                    try:
                        runs[item, judge].append((line_no, *decode_order(row)))
                    except ValueError as exc:
                        raise ValueError(f"{stem}:{line_no}: {exc}") from exc
    return comparisons, runs


def check_jev(refs: list[dict], scores: list[dict]) -> None:
    """Verify sequence and orientation. Repeated IDs rule out an ID-only join."""
    for i, (ref, score) in enumerate(zip(refs, scores, strict=True)):
        ranking = ref["human_ranking"]
        if (
            ref["id"] != score["id"]
            or sorted(ranking) != [0, 1]
            or (ranking[0] == 0) != score["first_is_better"]
            or not 0 <= score["p_first_better"] <= 1
        ):
            raise ValueError(f"JEV score or alignment error at row {i}")


def _vision_rows(inputs: Path, refs: list[dict]) -> tuple[list, list, list]:
    raw = (inputs / "results.json").read_bytes()
    scores = json.loads(raw, parse_float=Decimal)["rows"]
    check_jev(refs, scores)
    ids = Counter(r["id"] for r in refs)
    lookup = defaultdict(list)
    for i, ref in enumerate(refs):
        lookup[_key(ref)].append(i)

    comparisons, runs = _archive(inputs / "inference_results.zip")
    frequency = Counter(info[0] for info in comparisons.values())
    items, excluded, displayed = [], [], []
    for item, (key, ranking, source) in sorted(comparisons.items()):
        task = TASK[source]
        matches = lookup[key]
        status = None
        if not matches:
            status = "unmatched"
        elif len(matches) != 1 or frequency[key] != 1:
            status = "ambiguous"
        elif ranking != refs[matches[0]]["human_ranking"]:
            status = "label_conflict"
        if status:
            excluded.append(dict(category=task, item_id=key[0], status=status, item_hash=item))
            continue

        i = matches[0]
        ref, score = refs[i], scores[i]
        a, b = ref["response"]
        if score["domain"] != task.lower() or max(len(a), len(b)) > 4000:
            raise ValueError(f"JEV task mismatch or potential answer truncation at row {i}")
        row = dict(
            category=task, item_id=ref["id"], test_row=i, reference="AB"[ranking[0]],
            source=source, words_A=len(a.split()), words_B=len(b.split()),
        )
        for judge in ARCHIVE_MEMBERS:
            repetitions = runs[item, judge]
            row[judge] = "".join(rep[3] for rep in repetitions)
            for run, (line, order, number, choice) in enumerate(repetitions, 1):
                displayed.append(dict(
                    test_row=i, judge=judge, run=run, file_line=line,
                    order=order, number=number, choice=choice,
                ))
        row.update(
            p_first=score["p_first_better"],
            order_agree=int(score["order_agree"]),
            repeated_id=int(ids[ref["id"]] > 1),
            image_group=_digest(ref["image"]["bytes"]),
            item_hash=item,
        )
        items.append(row)

    if len(refs) != 1247 or len(comparisons) != 1250 or len(displayed) != 56014:
        raise ValueError("Unexpected VL-RewardBench release counts")
    if len(items) != 1194 or len({r["test_row"] for r in items}) != len(items):
        raise ValueError("Unexpected vision cohort or duplicate test row")
    if Counter(r["status"] for r in excluded) != {"unmatched": 55, "label_conflict": 1}:
        raise ValueError("Unexpected archive exclusions")
    return sorted(items, key=lambda r: r["test_row"]), excluded, displayed


def prepare(inputs: Path, data: Path) -> None:
    """Reconstruct the four CSV inputs after verification of the raw release hashes."""
    import pyarrow.parquet as parquet

    text = _text_rows(inputs, parquet.read_table(inputs / "rb2_gold.parquet").to_pylist())
    refs = parquet.read_table(inputs / "test-00000-of-00001.parquet").to_pylist()
    cohort, excluded, runs = _vision_rows(inputs, refs)
    tables = {
        "rb.csv": text,
        "panel_cohort.csv": cohort,
        "panel_exclusions.csv": excluded,
        "displayed_runs.csv": runs,
    }
    data.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data) as tmp:
        for name, rows in tables.items():
            with (Path(tmp) / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for name in tables:
            (Path(tmp) / name).replace(data / name)
