# Initial T4 run — historical comparison

This file preserves the first Colab run from 2026-11-30. It is superseded by the complete v0.1.0 evidence in `practice.json`, `processed/trial_summary.json`, and `benchmark_report.md`.

The initial console output reported 19 tests passing. Its baseline median p95 TTFT was 8,376.814 ms on Burst and 12,267.749 ms on Pressure. The fixed 64-token candidate was slower and had a Pressure exact-request fraction of 0.917. The first run did not include the expanded edge-case suite and should not be used as the v0.1.0 benchmark artifact.

Keep this note only as historical experiment context. The v0.1.0 release uses the later run with 36 passing tests and the raw result files bundled in `results/`.
