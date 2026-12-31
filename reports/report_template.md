# Drafts on Two Clocks — Team Report Template

> This is a writing template, not the required hand-typed final PDF. Replace every prompt with the team's own analysis after collecting authentic T4 measurements. Do not invent or estimate benchmark results.

## 1. Hypothesis

Describe the trade-off between time to first token and worst inter-token gap. State what you expected fixed 64-token prefill chunks to change relative to the prescribed 128-token FIFO reference on Burst and Streaming Pressure.

## 2. Design

Explain the request lifecycle, FIFO admission, decode-before-prefill step order, chunked prefill, cache ownership, cache positions, and exact greedy token commitment. Identify the implementation files. Explain how `optimized` differs from `ablation` by exactly one mechanism.

## 3. Measurements

Copy only measured values from `reports/benchmark_report.md` after a complete T4 run. Include exact-request fraction, makespan, Burst p95 TTFT, Pressure p95 TTFT, Pressure p95 worst gap, and peak allocated GPU MiB for all three variants. Link `results/practice.json`.

## 4. Analysis

Use a real timestamped trace or internal counter to explain one win or regression. Describe one observed failure mode or limit. Distinguish measurement from interpretation.

## 5. Contributions

List team contributions, reused code, and AI-assisted coding. The technical narrative and interpretation must be written by the team.
