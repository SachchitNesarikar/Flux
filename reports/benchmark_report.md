# Public benchmark report

> Automatically generated from measured run artifacts. Do not hand-edit metric values.
> The report is valid only for the environment and commit recorded alongside the results.

## Environment

- **gpu:** `Tesla T4`
- **torch:** `2.12.0+cu126`
- **transformers:** `5.15.1`
- **target_revision:** `8faed761d45a263340a0528343f099c05c9a4323`

## Results

### Burst

| Variant | Minimum exact-request fraction | Median p95 TTFT (ms) | Median makespan (ms) | Median peak allocated (MiB) |
|---|---|---|---|---|
| baseline | 1.000 | 7559.542 | 11294.899 | 3071.312 |
| optimized | 1.000 | 5164.831 | 11133.351 | 3042.973 |
| ablation | 1.000 | 5823.316 | 11424.857 | 3042.973 |

### Pressure

| Variant | Minimum exact-request fraction | Median p95 TTFT (ms) | Median p95 worst gap (ms) | Median makespan (ms) | Median peak allocated (MiB) |
|---|---|---|---|---|---|
| baseline | 1.000 | 11924.099 | 386.588 | 13283.287 | 3084.737 |
| optimized | 1.000 | 11518.302 | 268.336 | 13287.985 | 3103.465 |
| ablation | 1.000 | 11110.907 | 287.159 | 13285.034 | 3103.465 |

## Interpretation notes

- Correctness is checked against an independent per-request target-only oracle using 128-token prefill chunks.
- The optimized variant skips the vocabulary projection for non-final prefill chunks. The optimized decode cap can be overridden on the command line.
- The ablation uses capped decoding and projects the last position on every chunk; the baseline is uncapped FIFO.
- All variants use 128-token prefill chunks.
- Exact-request fraction is reported as the worst (minimum) trial fraction, matching the evaluation rule.
- A latency improvement is not a correctness pass unless every optimized trial is fully exact.
- This report does not infer causality beyond the measured comparison. Add a timestamped scheduler trace and discuss regressions in the team's hand-authored final report.

## Raw artifacts

- Raw practice JSON: `results/practice.json`
- Trial summary: `results/processed/trial_summary.json`
