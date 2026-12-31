# FLUX v0.1.3

- Candidate: skip the unused vocabulary projection on non-final prefill chunks.
- Ablation: capped decoding with final-position-only output projection.
- Baseline: uncapped FIFO.
- T4 correctness, latency and memory have not yet been validated for v0.1.3.
- The bundled artifacts and the v0.1.0 section below are historical.

# Earlier capped-decode implementation note

- Optimized variant: decode cap of 4 (oldest first), 128-token prefill.
- Not yet run on a T4: latency and exactness on the real model are unverified.

# FLUX v0.1.0 — implementation and evidence status

## Release identity

- Project: FLUX — Adaptive Inference Engine
- Version designation: `v0.1.0`
- Release type: experimental baseline
- Git commit/tag: pending repository creation and approved commit
- Benchmark hardware: NVIDIA Tesla T4
- Runtime: PyTorch `2.12.0+cu126`, Transformers `5.15.1`
- Target revision: `8faed761d45a263340a0528343f099c05c9a4323`

## Implementation

| Component | Status |
|---|---|
| Target-only FIFO reference, 128-token prefill | Implemented |
| Fixed 64-token chunked-FIFO candidate | Implemented; performance/correctness regression observed |
| Ablation/reference-sized variant | Implemented |
| `submission.py` adapter and `make_engine(context, variant)` | Implemented |
| Burst and Streaming Pressure replay | Implemented |
| Three trials per workload/variant | Completed in recorded T4 run |
| Independent per-request target oracle | Implemented and used in benchmark |
| TTFT, Pressure worst-gap, makespan and peak memory | Measured and recorded |
| Raw JSON, processed summary, Markdown report and plots | Included |
| CPU/mock unit and edge-case tests | 36 passed in 1.84 seconds in the reported Colab run; independently rerun locally: 36 passed in 2.03 seconds |
| Python compile and shell syntax checks | Run before repository handoff |

## v0.1.0 T4 results

Three trials were run for each workload and variant (18 measured replays total). Median latency values and minimum exact-request fraction are in `reports/benchmark_report.md`.

| Workload | Variant | Median p95 TTFT (ms) | Median p95 worst gap (ms) | Median makespan (ms) | Exact fraction (minimum) | Peak allocated (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Burst | baseline | 7401.417 | — | 11235.097 | 1.000 | 3071.312 |
| Burst | optimized | 9257.664 | — | 12401.530 | 1.000 | 3028.674 |
| Burst | ablation | 7967.410 | — | 11214.599 | 1.000 | 3071.312 |
| Pressure | baseline | 11678.136 | 322.660 | 13316.849 | 1.000 | 3084.737 |
| Pressure | optimized | 13921.169 | 331.309 | 15026.315 | 0.917 | 3038.764 |
| Pressure | ablation | 11909.186 | 369.073 | 13277.017 | 1.000 | 3084.737 |

The 64-token candidate regresses median p95 TTFT by approximately 25.08% on Burst and 19.21% on Pressure relative to the FIFO baseline. Pressure p95 worst gap is approximately 2.68% worse. Pressure makespan is approximately 12.84% worse. Although peak allocated memory is lower, the candidate is not a validated improvement and is not correctness-clean on Pressure (11/12 requests exact in each trial).

## Test coverage

The edge-case tests use CPU mocks and cover prompt lengths 1–768, output budgets 1–64, 24-request queue draining with at most eight active requests, simultaneous and irregular arrivals, empty-arrival progress, identical and partially matching prompt isolation, and deterministic replay deadline behavior. These tests do not establish target-model correctness for every possible input or private-trace performance.

## Known issues and next work

1. Identify the exact request and first differing token in the optimized Pressure results.
2. Inspect prefill chunk boundaries, KV-cache positions and request-local state before changing the scheduler.
3. Keep the 128-token FIFO reference as the correctness/performance comparison point.
4. Do not claim an adaptive scheduler in v0.1.0; the current 64-token policy is fixed-size chunked FIFO.
5. Design the next policy only after explaining the measured regression and adding a regression test for the observed mismatch.

The complete release evidence is described in `docs/releases/v0.1.0/MANIFEST.json` and stored under `results/` and `reports/`.
