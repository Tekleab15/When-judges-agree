# Following a decision from raw scores to a reported result

## 1. Recover the same candidate across judges

[prepare.py](when_judges_agree/prepare.py) reconstructs each text scorer's prompt and ordered candidate strings using its original chat template. It matches those strings together with the subset and the number of preferred candidates. Some trace IDs differ from the matched reference ID. Preserve the original candidate slots even if two strings are identical. The text cohort excludes 102 variable-size Ties cases. Each remaining scorer must have a unique finite maximum.

For vision, match archive and test rows on ID, query and both ordered responses after removing a leading image marker and newline. Of 1,250 archived comparisons, 55 have no match and one has a conflicting reference. The 1,194 aligned pairs come from a test snapshot with 1,247 rows.

- If an answer displayed first was originally B, a choice of 1 votes for B. Check the logged display order against the two candidates in the prompt. Drop unparsed repetitions. Require a strict majority of the valid repetitions within each judge.
- For JEV, check the sequence of IDs and reference orientations, then the category on aligned rows. The original-order score above 0.5 votes for A, below 0.5 votes for B and exactly 0.5 defers. The released aggregate does not expose the candidate texts or the two separate order scores.
- Join the local vision tables by `test_row`. Nine IDs occur twice. In the raw sequences, `x` signals a failed parse. In the vote string, `-` indicates an unresolved member. Numeric votes use zero-based candidate indices and −1 for missing.

## 2. Define the eligible population

[analyze.py](when_judges_agree/analyze.py) requires every panel member to cast a valid vote and one candidate to win a strict majority. A three-way text split, a missing member and a 2–2 four-member tie all go to review. None counts as an error in accepted risk.

| Quantity | Meaning |
| --- | --- |
| N | All in-scope aligned items in the target category |
| D | Items with all votes and a strict majority |
| A | Items in D whose winning vote count meets the threshold |
| E | Accepted decisions that disagree with the benchmark reference |
| Coverage | A / D |
| Gross coverage | A / N |
| Selective risk | E / A, undefined if A is zero |
| Gain | Majority risk minus selective risk |

A random subset of A decisions sampled uniformly from D has expected error rate equal to the majority risk. A positive gain means the filter beats this equal-coverage expectation. A negative gain means filtering concentrates errors.

## 3. Choose the threshold on source tasks

For each category in turn, hold it out and purge any source groups it shares. Groups are exact prompts for text and the encoded reference image bytes for vision. The first bit of the group SHA-256 digest separates source calibration from source evaluation. The text digest uses a UTF-8 JSON string. The default calibration half has leading bit zero.

Choose the largest strict-majority threshold that retains at least half of D in the calibration half. Only counts of votes enter this choice. Freeze the threshold. Measure coverage and risk on separate source evaluation cases and on the target. The identity below is a numerical check.

```text
change in selective risk = change in majority risk − change in filtering gain
```

Every change means target minus source evaluation. Use the unrounded rates in calculations. CSV rates are on a 0–1 scale, while the report displays changes in percentage points. A 50% coverage constraint provides no error guarantee.

## 4. Identify what the third vote removes

[consensus.py](when_judges_agree/consensus.py) starts all pair comparisons from the same complete trios. If two members agree, their candidate necessarily wins a binary majority. Asking the remaining member to agree can only remove decisions from the pair's set.

Suppose the trio is unanimous on U items with error rate R. For judge j, let n be the number of cases on which only j dissents and b be the number of reference disagreements made by the other two on those cases. The pair retained U + n items. The gain from adding the third vote is

```text
pair risk − trio risk = (b − n × R) / (U + n)
```

The additive contribution to majority-to-unanimity gain is instead (b − n × R) / D. These three contributions sum to total filtering gain because each split vote has exactly one dissenter. Do not add the three pair-to-trio risk changes. Their denominators differ.

The `pairs_native.csv` check relaxes the complete-trio requirement. The panel expansion checks separately add Qwen-VL-Max or Llama-3.2-11B-Vision and InternVL2-8B. Each expanded panel has its own eligible population and calibration.

## 5. Understand the uncertainty

- **Transfer estimates** use 2,000 within-category cluster bootstrap draws. Majority and filtered estimates use the same sampled clusters. Source evaluation and target are resampled separately. The intervals are pointwise and conditional on the chosen threshold.
- **Third-judge contrasts** use 10,000 shared image-group resamples. The critical multiplier is the 95th percentile of the largest absolute centered and standardized contrast across all nine task-by-judge comparisons in each draw.
- **Split sensitivity** uses 1,000 group assignments per held-out category. These are repeated partitions of the same data.
- **Error dependence** is summarized on complete panels using correlations between binary error indicators. The variance-equivalent panel size divides average individual error variance by the variance of the mean error across judges.

The text RNG seed is 12222026. The vision transfer seed is 23122026. The code advances one block of draws of the same group sizes to preserve the trio's location in the original screen. The contrast seed is 23122028 and the split-sensitivity seed is 20261222.

## 6. Open the supporting files

| Under work/results/ | Purpose |
| --- | --- |
| `transfer.csv` | Eight held-out folds. Prefixes cal, s and t identify calibration, source evaluation and target. |
| `thresholds.csv`, `sensitivity.csv`, `split_check.csv` | All thresholds, alternative coverage floors, reversed halves and repeated splits |
| `judges_and_pairs.csv`, `third_judge.csv`, `pairs_native.csv` | Member errors, pair inclusion, dissent counts, contrasts and contribution terms |
| `robustness.csv`, `vl_by_source.csv` | Order, duplicate-ID, first-record, expansion and source checks |
| `contributions_trio.csv`, `contributions_plus_QwenMax.csv`, `contributions_plus_Llama_InternVL.csv` | Per-member errors on each complete panel, including four-way ties for member-level diagnostics |
| `diagnostics.csv`, `pairwise.csv` | Error correlations and variance-equivalent counts |

[verify.py](when_judges_agree/verify.py) independently recounts member votes from recorded positions, verifies the decomposition and compares all 19 local CSV files with [reference SHA-256 digests](when_judges_agree/expected.json). The digests are regression checks. Changing a model, parser or dataset requires a separate analysis.

## Limits

The vision trio was selected by inspecting accepted reference agreement in a seven-panel screen. This implementation reproduces the focused analysis and the two panel expansions. It does not reconstruct the full selection search. The confidence intervals do not account for post hoc panel choice.

The vision benchmark is deliberately challenging. Its stored reference prefers the first answer on 1,189 of 1,194 aligned comparisons. Display order differs from storage order. The balanced-order sensitivity check cannot eliminate possible leakage, and archived image paths cannot verify the original inference bytes. Benchmark disagreement is not a measure of real-world hallucination prevalence. Comparisons across tasks and panels are descriptive.

## Sources

- [RewardBench 2](https://arxiv.org/abs/2506.01937) and the [released text scores](https://huggingface.co/datasets/allenai/reward-bench-2-results)
- [VL-RewardBench](https://arxiv.org/abs/2411.17451) and its [released data](https://huggingface.co/datasets/MMInstruction/VL-RewardBench)
- [JEV multimodal judge and aggregate preferences](https://github.com/yuhai-china/JEV-27B-DEMO/tree/403b9662a76ef621ecbf3224d6b2b4e1a205701c/09-multimodal-judge)
