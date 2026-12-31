# Public benchmark report

> Historical v0.1.0 run: these numbers do not measure v0.1.3 or its capped-decode ablation.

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
| baseline | 1.000 | 7401.417 | 11235.097 | 3071.312 |
| optimized | 1.000 | 9257.664 | 12401.530 | 3028.674 |
| ablation | 1.000 | 7967.410 | 11214.599 | 3071.312 |

### Pressure

| Variant | Minimum exact-request fraction | Median p95 TTFT (ms) | Median p95 worst gap (ms) | Median makespan (ms) | Median peak allocated (MiB) |
|---|---|---|---|---|---|
| baseline | 1.000 | 11678.136 | 322.660 | 13316.849 | 3084.737 |
| optimized | 0.917 | 13921.169 | 331.309 | 15026.315 | 3038.764 |
| ablation | 1.000 | 11909.186 | 369.073 | 13277.017 | 3084.737 |

## Interpretation notes

- Correctness is checked against an independent per-request target-only oracle using 128-token prefill chunks.
- The optimized variant uses fixed 64-token FIFO prefill chunks; no adaptive controller or external telemetry is enabled.
- The ablation disables the 64-token chunk-size change and returns to the 128-token reference policy.
- Exact-request fraction is reported as the worst (minimum) trial fraction, matching the evaluation rule.
- A latency improvement is not a correctness pass unless every optimized trial is fully exact.
- This report does not infer causality beyond the measured comparison. Add a timestamped scheduler trace and discuss regressions in the team's hand-authored final report.

## Raw artifacts

- Raw practice JSON: `/content/build_inference_repo/results/practice.json`
- Trial summary: `/content/build_inference_repo/results/processed/trial_summary.json`
