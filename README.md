# When Judges Agree

**When judges agree more often on a new task, do they make fewer mistakes?**

This repository audits that question with archived preferences. It measures how many decisions a panel can accept, how often accepted decisions disagree with a benchmark reference, and which decisions a third judge sends to review. It runs on a CPU and requires no model weights, API keys or paid inference.

| Benchmark | Panel | Decision |
| --- | --- | --- |
| [RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2) | Llama-3.1-Tulu-3-8B-RM, Skywork-Reward-V2-Qwen3-8B, InternLM2-7B-Reward | Select one of four candidate slots |
| [VL-RewardBench](https://huggingface.co/datasets/MMInstruction/VL-RewardBench) | GPT-4o, Claude 3.5 Sonnet, JEV-27B-VL System 1 | Select one of two answers about an image |

The benchmarks are calibrated separately. The vision trio was chosen after comparing seven configurations on the same benchmark. The results are exploratory. Held-out tasks test the transfer of a threshold conditional on that choice.

## 1. Set up a local environment

Use Python 3.12. On Linux, including a remote CPU server, run the following commands.

```bash
git clone https://github.com/Tekleab15/When-judges-agree.git
cd When-judges-agree
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the two environment commands. Run all remaining commands from the repository root.

## 2. Trace five synthetic examples

```bash
python -m when_judges_agree demo
python -m unittest discover -s tests -v
```

Both commands work offline once the dependencies are installed. The demo chooses 3/3 because exactly half of the source calibration decisions are unanimous. On the target, four of five cases have a valid majority, two are accepted, and one accepted case disagrees with its reference. Conditional coverage is 2/4, gross coverage is 2/5, and accepted error is 1/2.

## 3. Reproduce the audit

Run everything with one command, or follow the stages below.

```bash
python -m when_judges_agree reproduce
```

The first run downloads about 226 MiB of [pinned public inputs](when_judges_agree/sources.json). It checks file sizes and SHA-256 digests before reading the archives. The source files include [RewardBench 2 scores](https://huggingface.co/datasets/allenai/reward-bench-2-results) and [JEV preference scores](https://github.com/yuhai-china/JEV-27B-DEMO/tree/403b9662a76ef621ecbf3224d6b2b4e1a205701c/09-multimodal-judge). No model runs occur. The original releases retain their respective terms.

| Run in order | What to check |
| --- | --- |
| `python -m when_judges_agree fetch` | Seven inputs verified in `work/inputs/` |
| `python -m when_judges_agree prepare` | 1,763 text items and 1,194 aligned vision pairs in `work/data/` |
| `python -m when_judges_agree analyze` | Individual votes, held-out results, pair comparisons and uncertainty in `work/results/` and `work/data/vl.csv` |
| `python -m when_judges_agree verify` | Independent vote recount and exact checks of five data files and 14 results files |
| `python -m when_judges_agree report` | Four tables, two plots and diagnostic checks in `work/report/summary.md` |

If the snapshots are already on your machine, use `python -m when_judges_agree reproduce --offline --inputs /path/to/cache`. The filenames must match the manifest, including `results.json` for JEV. Use `--work DIR` to isolate runs. Keep the same work directory between steps.

### Verify the six raw-data claims in a fresh directory

Use the existing environment and the seven cached inputs. If inputs are missing, run the fetch step above. Keep any mismatched cache intact and use a separate directory for a fresh download. The verifier runs offline.

```bash
python -m when_judges_agree.audit_raw check
python -m when_judges_agree.audit_raw run
```

The first command checks all file sizes and SHA-256 digests. The second repeats preflight, rebuilds five data tables in a private new directory under `work/raw_checks/`, re-reads the original releases and checks the five table hashes against `expected.json`. It never uses the existing `work/data/` or `work/results/`. Both commands accept `--inputs DIR`. For the primary analysis and all 19 file checks in the same fresh run, use `run --full` instead of `run`.

| Check | Expected evidence |
| --- | --- |
| `text_join` | Match all 1,865 ordered prompt and candidate sets per model. Recount the 1,763 retained rows, including 10 incomplete, 119 three-way splits and 1,634 majorities. |
| `id_differences` | After content alignment, expect 0, 10 and 10 trace ID discrepancies in sorted order. Report each model separately. Historical diagnostic. |
| `ties` | Exclude 102 Ties rows. Verify one preferred and three rejected slots in every remaining row. |
| `repeated_rejected` | Expect three retained rows with duplicates among rejected strings. Count preferred/rejected overlap separately. Historical diagnostic. |
| `jev_alignment` | Check 1,247 ordered IDs and reference orientations, five fields on 1,194 aligned rows and six score ties, four aligned. |
| `archive_flags` | Decode displayed orders and agreement flags. Reconcile 1,250 comparisons with 55 unmatched, one label conflict, 1,194 aligned and 1,171 complete trios. Verify 56,014 aligned runs across five archived models. |

Read the printed path to `raw_claims.json` for the expected and observed counts. Keep the original archives, votes and local data directories private. The audit shares the project's text rendering templates. It cannot verify unrecorded model inputs, recover separate JEV order scores or independently determine human preference labels.

- **PASS (0)** means all six checks and all five data hashes match. A successful preflight alone only checks release files.
- **REVIEW (2)** means only a historical count differs. Inspect the receipt before reporting it.
- **FAIL (1)** or a stopped run requires investigation. Missing checks are unverified. Check the filenames and release hashes before interpreting a discrepancy.
- **Primary analysis NOT_RUN** is expected in the quick run. Use `run --full` to include that stage. This checks the primary pipeline only.

## 4. Inspect actual votes

After running the audit, compare the following zero-based rows of the pinned vision reference split.

```bash
python -m when_judges_agree inspect --row 2
python -m when_judges_agree inspect --row 19
python -m when_judges_agree inspect --row 59
```

Row 2 shows a unanimous decision. Rows 19 and 59 show how requiring the third vote can remove an error or a correct decision. The inspector displays each member's reconstructed vote, the majority, the reference, and the source-calibrated acceptance decision. The letters refer to stored candidates after reversing display swaps.

### Export RLAIF-V images and judgments

After `reproduce`, run the [RLAIF-V audit](audit_rlaif.py) from the repository root. The first command works even if your terminal is inside the `when_judges_agree/` package.

```bash
cd "$(git rev-parse --show-toplevel)"
python audit_rlaif.py --work work --rows 3 27 170 126 87 123 127 160 19 59
```

The helper recounts the full aligned RLAIF-V subset. The row list controls only which examples it exports. The pinned inputs yield 52 disagreements among 107 unanimous decisions. Row 59 is a split vote and is excluded from that count.

Open `work/rlaif_check/` for the full `rlaif_votes.csv` and a JPEG and JSON per requested row. The JSON includes both answers, the reference, archived GPT-4o and Claude judgments and the JEV aggregate score. These exports stay local. If you used custom paths, pass the same `--work` and `--inputs` directories you used for reproduction.

## 5. Read the results

Start with `work/report/summary.md`. On General, the vision trio accepts a larger share of decidable comparisons than on the evaluation portion of the source tasks. Its accepted error also rises. The [methods guide](METHODS.md) explains how to distinguish higher baseline error from the loss of filtering benefit, then trace the effect back to dissenting judges.

The default `work/` directory is ignored by Git. This repository contains implementation code, synthetic tests, input locations and checksums. Raw archives, individual votes, generated reports and manuscripts stay local.

### Troubleshooting

- **Missing source** — Run `fetch` or supply the seven cached files. If an upstream release is unavailable, the synthetic demo and tests still work.
- **Checksum mismatch** — A cached file is left untouched. Verify the pinned revision and use a separate clean cache to retry.
- **Changed outputs** — Check your Python and package versions. Run the analysis with an empty work directory and compare the named files before changing any expected digest.
- **Need to understand one function?** Start with `gate`, `split` and `summary` in [analyze.py](when_judges_agree/analyze.py). Then read [the transfer tests](tests/test_analyze.py) and [the contribution tests](tests/test_consensus.py).
