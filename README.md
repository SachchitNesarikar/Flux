<div align="center">
  <img src="assets/flux-logo.png" alt="FLUX logo" width="420" />

  # FLUX — Adaptive Inference Engine

  **Exploring latency-aware scheduling for local LLM inference.**

  [![Tests](https://github.com/SachchitNesarikar/Flux/actions/workflows/tests.yml/badge.svg)](https://github.com/SachchitNesarikar/Flux/actions/workflows/tests.yml)
  ![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
  ![Runtime](https://img.shields.io/badge/Runtime-NVIDIA%20T4-76B900)
  ![Status](https://img.shields.io/badge/Release-v0.2.0%20experimental-orange)
</div>

FLUX is an experimental inference engine for studying the scheduling tension between **new requests waiting for their first token** and **active requests waiting for their next token**. It currently provides a target-only FIFO reference and a fixed-chunk prefill candidate, with a replay harness that measures both latency clocks while checking exact greedy outputs.

> **Current state:** v0.2.0 is an experimental decode-capped release. It has not yet been benchmarked or validated on a T4. The sections below include historical v0.1.0 evidence for reference.

## v0.2.0 (not yet measured on a T4)

The optimized variant now decodes at most 4 streams per step, oldest first, and keeps 128-token prefill chunks. Each request therefore gets the same forward passes as in the oracle.

Simulated on the public traces with a flat 36 ms per forward pass (fitted by eye to the v0.1.0 results; this is not a GPU measurement):

| Metric | FIFO | v0.2.0 |
|---|---:|---:|
| Burst p95 TTFT | 7,680 ms | 5,232 ms |
| Pressure p95 worst gap | 288 ms | 180 ms |
| Pressure p95 TTFT | 11,576 ms | 11,216 ms |
| Makespan (Burst / Pressure) | 11,016 / 12,960 ms | unchanged |

Trade-off: streams beyond the oldest 4 pause until an older one finishes. The value 4 matches the number of steady streams in the challenge brief.

The measured sections below, `results/`, and `reports/` describe historical v0.1.0 evidence and must not be presented as v0.2.0 benchmark results.

## What is here

- **Target-only reference:** FIFO admission, up to eight active requests, and 128-token prefill chunks.
- **Chunked candidate:** the same scheduling structure with fixed 64-token prefill chunks.
- **Ablation:** reference-sized prefill chunks, used to isolate the chunk-size change.
- **Exact-output checking:** each request is checked against an independent target-only greedy oracle.
- **T4 benchmark harness:** Burst and Streaming Pressure workloads, three trials per variant, raw event data, processed metrics and plots.
- **Edge-case tests:** request bounds, queueing, irregular arrivals, cache isolation and replay deadline behavior using CPU mocks.

## Quick start

The scored runtime is a single NVIDIA T4 in Google Colab with the pinned Qwen2.5-1.5B target. Start with the CPU/mock tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Run the measured experiment on the required Colab T4:

```bash
# Select Runtime → Change runtime type → T4 GPU first.
python benchmark/setup_t4.py
python -m pip install -r benchmark/requirements.txt
./scripts/run_all.sh
```

The setup script checks the required GPU and pinned runtime. Do not treat CPU timings or results from another GPU as comparable scored measurements. `scripts/run_all.sh` prepares public inputs, runs tests, then executes all 18 measured replays (2 workloads × 3 variants × 3 trials) and generates the result artifacts.

## Measured results

The following values are from the v0.1.0 T4 run included in this repository. Values are medians across three trials; exact-request fraction is the minimum across the three trials. Lower latency is better.

| Workload | Metric | FIFO baseline | 64-token candidate | Ablation |
|---|---|---:|---:|---:|
| Burst | p95 TTFT | 7,401.417 ms | 9,257.664 ms | 7,967.410 ms |
| Burst | Makespan | 11,235.097 ms | 12,401.530 ms | 11,214.599 ms |
| Pressure | p95 TTFT | 11,678.136 ms | 13,921.169 ms | 11,909.186 ms |
| Pressure | p95 worst inter-token gap | 322.660 ms | 331.309 ms | 369.073 ms |
| Pressure | Makespan | 13,316.849 ms | 15,026.315 ms | 13,277.017 ms |
| Burst | Exact-request fraction | 1.000 | 1.000 | 1.000 |
| Pressure | Exact-request fraction | 1.000 | **0.917** | 1.000 |

**Interpretation:** in this run, the fixed 64-token candidate is slower than the FIFO reference on both workloads and is not correctness-clean on Streaming Pressure (11 of 12 requests exact in each trial). It uses less peak allocated GPU memory, but that does not offset the latency regression or correctness failure. The ablation is the reference-sized configuration; small differences between it and `baseline` reflect measured run variation, not a separate optimization claim.

Hardware and software: NVIDIA Tesla T4, PyTorch 2.12.0+cu126, Transformers 5.15.1, target revision `8faed761d45a263340a0528343f099c05c9a4323`. Full per-trial data is in [`results/practice.json`](results/practice.json), processed checks and metrics in [`results/processed/trial_summary.json`](results/processed/trial_summary.json), and generated tables in [`reports/benchmark_report.md`](reports/benchmark_report.md). Plots are in [`results/plots/`](results/plots/).

## How it works

The engine accepts newly released tokenized requests through `step(arrivals, emit)`. It maintains unfinished work across calls, admits requests FIFO up to the active-request limit, advances existing decodes, and processes a prefill chunk for the oldest request still in prefill. Each request owns its KV cache. The first output token is selected from the final prefill chunk's logits; subsequent tokens use the committed request history. EOS does not shorten the required output budget.

The current comparison changes only the prefill chunk size: 128 tokens for the reference and 64 tokens for the candidate. There is no adaptive controller, continuous batching, speculative decoding or cross-request prefix-cache reuse in v0.1.0.

For the adapter contract and competition constraints, see [`problem-statement.md`](problem-statement.md) and [`evaluation.md`](evaluation.md). For implementation details, see [`docs/architecture.md`](docs/architecture.md) (to be added as the design stabilizes) and the source modules under `engine/`, `policies/` and `benchmark/`.

## Repository map

```text
engine/          Request execution and KV-cache ownership
policies/        FIFO and fixed-chunk FIFO policies
benchmark/       Replay driver, oracle, metrics, validation and plots
configs/         Reference and candidate settings
submission.py    Judge adapter entry point
tests/           Unit, replay and edge-case tests
results/         Raw public practice run and processed metrics
reports/         Generated benchmark report and report templates
assets/          FLUX project logo
docs/releases/   Versioned release evidence and manifest
```

## Known limitations

- The 64-token candidate is a fixed policy, not adaptive scheduling.
- Its Streaming Pressure output differs from the independent oracle for one of twelve requests in each measured trial. Do not use it as a correctness-passing candidate.
- The CPU/mock edge-case suite does not replace full target-model validation or prove performance on private traces.
- The public traces are not the organizer's private scoring suite.
- The 90-second deadline test uses a deterministic fake clock; actual private-trace completion time still needs validation.
- No causal explanation for the candidate's mismatch or latency regression has been established yet.

## Development

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
python -m compileall -q .
bash -n scripts/run_all.sh
```

Please include the exact hardware/runtime, workload, variant, trial count and raw result artifact when reporting performance. Do not compare runs across different GPUs or runtime versions as if they were controlled experiments.

## Release status

- **v0.1.0:** historical measured baseline and fixed-chunk comparison.
- **v0.2.0:** decode cap of 4 with oldest-first scheduling; implementation complete, T4 benchmark pending.

The v0.1.0 release manifest is [`docs/releases/v0.1.0/MANIFEST.json`](docs/releases/v0.1.0/MANIFEST.json). The Git commit and tag are intentionally pending until the repository contents are approved and committed.
