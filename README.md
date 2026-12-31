<div align="center">
  <img src="assets/flux-logo.png" alt="FLUX logo" width="420" />

  # FLUX — Adaptive Inference Engine

  **Exploring latency-aware scheduling and inference-path optimization for local LLM inference.**

  **Release:** `v0.1.3` · **Status:** Experimental benchmarked candidate · **Benchmark GPU:** NVIDIA Tesla T4
</div>

FLUX is an experimental LLM inference engine focused on the scheduling and execution trade-offs between new requests waiting for their first token and active requests waiting for their next token.

The v0.1.3 candidate evaluates two inference-path optimizations:

1. **Capped decoding** to enforce the configured output-token budget.
2. **Intermediate vocabulary-projection skipping** during prefill chunks whose logits are not consumed.

The benchmark compares an uncapped FIFO baseline, the optimized candidate, and an ablation that retains capped decoding while disabling intermediate projection skipping.

## v0.1.3 implementation

### Capped decoding

The decode path enforces each request's configured output-token budget, preventing generation beyond the requested maximum.

### Skipping intermediate vocabulary projections

During chunked prefill, only the final prefill chunk's logits are required to select the first generated token. For intermediate chunks, FLUX invokes the Qwen2 decoder directly and skips the unused vocabulary projection. The final prefill chunk and subsequent decode steps use the full model path with `logits_to_keep=1`.

This optimization does not skip transformer layers or change the FIFO scheduling policy.

### Compared variants

| Variant | Configuration |
|---|---|
| FIFO baseline | Uncapped FIFO reference |
| Optimized | Capped decoding + intermediate vocabulary-projection skipping |
| Ablation | Capped decoding without intermediate vocabulary-projection skipping |

The benchmark uses the same model, target revision, hardware, workloads and three-trial protocol for all variants.

## T4 benchmark results

<details>
<summary><strong>Environment and protocol</strong></summary>

- GPU: NVIDIA Tesla T4
- PyTorch: `2.12.0+cu126`
- Transformers: `5.15.1`
- Target revision: `8faed761d45a263340a0528343f099c05c9a4323`
- Workloads: Burst and Streaming Pressure
- Trials: 3 per workload and variant (18 measured replays total)
- Correctness: exact-request fraction against the benchmark oracle
- Latency values: median of the three trials
- Exact-request fraction: minimum across the three trials
- Peak allocated memory: reported by the runner for each variant/workload

</details>

### Summary — median across three trials

Lower latency is better. Exact-request fraction should be 1.000.

| Workload | Metric | FIFO baseline | Optimized | Ablation |
|---|---|---:|---:|---:|
| Burst | p95 TTFT | 7,559.542 ms | **5,164.831 ms** | 5,823.316 ms |
| Burst | Makespan | 11,294.899 ms | **11,133.351 ms** | 11,424.857 ms |
| Burst | Peak allocated memory | 3,071.3 MiB | **3,043.0 MiB** | 3,043.0 MiB |
| Burst | Exact-request fraction | 1.000 | 1.000 | 1.000 |
| Pressure | p95 TTFT | 11,924.099 ms | 11,518.302 ms | **11,110.907 ms** |
| Pressure | p95 worst inter-token gap | 386.588 ms | **268.336 ms** | 287.159 ms |
| Pressure | Makespan | 13,283.287 ms | 13,287.985 ms | 13,285.034 ms |
| Pressure | Peak allocated memory | 3,084.7 MiB | 3,103.5 MiB | 3,103.5 MiB |
| Pressure | Exact-request fraction | 1.000 | 1.000 | 1.000 |

### Per-trial measurements

All values below are copied from the benchmark runner output. Times are milliseconds; memory is MiB.

#### Burst

| Variant | Trial | Exact | p95 TTFT | Makespan | Peak memory |
|---|---:|---:|---:|---:|---:|
| FIFO baseline | 1 | 1.000 | 8,074.914 | 11,294.899 | 3,071.3 |
| FIFO baseline | 2 | 1.000 | 7,559.542 | 11,236.102 | 3,071.3 |
| FIFO baseline | 3 | 1.000 | 7,471.259 | 11,421.695 | 3,071.3 |
| Optimized | 1 | 1.000 | 5,072.213 | 11,133.351 | 3,043.0 |
| Optimized | 2 | 1.000 | 5,164.831 | 10,773.389 | 3,043.0 |
| Optimized | 3 | 1.000 | 5,588.847 | 11,142.951 | 3,043.0 |
| Ablation | 1 | 1.000 | 5,856.933 | 11,409.167 | 3,043.0 |
| Ablation | 2 | 1.000 | 5,789.764 | 11,424.857 | 3,043.0 |
| Ablation | 3 | 1.000 | 5,823.316 | 11,446.055 | 3,043.0 |

#### Streaming Pressure

| Variant | Trial | Exact | p95 TTFT | p95 worst gap | Makespan | Peak memory |
|---|---:|---:|---:|---:|---:|---:|
| FIFO baseline | 1 | 1.000 | 11,849.458 | 383.417 | 13,219.801 | 3,084.7 |
| FIFO baseline | 2 | 1.000 | 11,935.176 | 413.420 | 13,295.700 | 3,084.7 |
| FIFO baseline | 3 | 1.000 | 11,924.099 | 386.588 | 13,283.287 | 3,084.7 |
| Optimized | 1 | 1.000 | 11,633.762 | 279.843 | 13,362.482 | 3,103.5 |
| Optimized | 2 | 1.000 | 11,518.302 | 268.336 | 13,183.378 | 3,103.5 |
| Optimized | 3 | 1.000 | 11,358.697 | 263.023 | 13,287.985 | 3,103.5 |
| Ablation | 1 | 1.000 | 11,255.498 | 294.866 | 13,427.112 | 3,103.5 |
| Ablation | 2 | 1.000 | 11,084.669 | 287.159 | 13,194.848 | 3,103.5 |
| Ablation | 3 | 1.000 | 11,110.907 | 185.417 | 13,285.034 | 3,103.5 |

### Result plots

The charts below visualize the three-trial medians from the run above.

#### Burst

![Burst p95 TTFT](assets/plots/burst_p95_ttft_ms.png)

![Burst makespan](assets/plots/burst_makespan_ms.png)

#### Streaming Pressure

![Pressure p95 TTFT](assets/plots/pressure_p95_ttft_ms.png)

![Pressure p95 worst inter-token gap](assets/plots/pressure_p95_worst_gap_ms.png)

![Pressure makespan](assets/plots/pressure_makespan_ms.png)

#### Peak allocated GPU memory

![Burst peak memory](assets/plots/peak_memory_burst_mib.png)

![Pressure peak memory](assets/plots/peak_memory_pressure_mib.png)

### Interpretation

- **Burst p95 TTFT:** the optimized variant's median is 31.7% lower than the FIFO baseline (5,164.831 ms vs 7,559.542 ms). Its median makespan is also 1.4% lower.
- **Pressure p95 TTFT:** the optimized variant's median is 3.4% lower than baseline (11,518.302 ms vs 11,924.099 ms).
- **Pressure p95 worst inter-token gap:** the optimized variant's median is 30.6% lower than baseline (268.336 ms vs 386.588 ms).
- **Pressure makespan:** effectively unchanged between baseline and optimized (13,283.287 ms vs 13,287.985 ms).
- **Correctness:** every measured trial for all three variants reports exact-request fraction `1.000`.
- **Memory:** the optimized variant uses 28.3 MiB less peak allocated memory on Burst, while using 18.8 MiB more on Pressure than the corresponding FIFO baseline.
- **Ablation:** it has the best median Pressure p95 TTFT in this run, while the optimized variant has the best median Pressure inter-token gap. This suggests the two optimizations should be interpreted by workload metric rather than assuming one variant wins every metric.

These are measured results for the stated T4 environment and public workloads. They do not establish performance on private evaluation traces or other GPU/runtime combinations.

## Profiling snapshot

The attached Colab output includes a PyTorch profiler snapshot for four sampled Burst steps. Profiler overhead applies, so these figures are diagnostic and are not directly comparable to end-to-end replay latency.

In that sampled profile:

- The profiler reported `1.157 s` total self CPU time and `350.479 ms` self CUDA time for the four sampled steps.
- `aten::mm` accounted for `242.039 ms` self CUDA time (69.06% in the CPU-operations view).
- The profile replay's exact fraction against the benchmark oracle was `1.000`.

The supplied text log ends immediately after the Pressure profiling command is launched, so no Pressure profiler table is included here.

## How it works

The engine accepts newly released tokenized requests through `engine.step(arrivals, emit)`. It maintains unfinished work across calls, admits requests FIFO up to the active-request limit, advances existing decodes and processes prefill work in chunks. Each request owns its KV cache. The first output token is selected from the final prefill chunk's logits; subsequent tokens use the committed request history.

The v0.1.3 inference changes affect output-budget enforcement and intermediate vocabulary projection work. They do not introduce a new scheduling policy. The implementation does not claim continuous batching, speculative decoding or cross-request prefix-cache reuse.

## Quick start

The benchmark target is a single NVIDIA T4 in Google Colab with the pinned model/runtime configuration.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

For the T4 benchmark environment:

```bash
python benchmark/setup_t4.py
python -m pip install -r benchmark/requirements.txt
./scripts/run_all.sh
```

`./scripts/run_all.sh` regenerates benchmark outputs. Back up existing result artifacts before running it if you need to preserve this recorded run.

## Repository map

```text
engine/          Request execution and KV-cache ownership
policies/        FIFO, capped decoding and projection-skipping policies
benchmark/       Replay driver, oracle, metrics, validation and plots
configs/         Reference and candidate settings
submission.py    Judge adapter entry point
 tests/          Unit, replay and edge-case tests
results/         Raw and processed benchmark artifacts
reports/         Generated benchmark reports and templates
assets/          FLUX logo and benchmark plots
```

## Known limitations

- These measurements cover the supplied public Burst and Streaming Pressure workloads on a Tesla T4.
- The profile is a four-step diagnostic sample; it is not a full-run profile and includes profiler overhead.
- Public practice traces do not guarantee performance on private evaluation traces.
- Results should not be compared directly across different GPUs, driver stacks or framework versions without a controlled rerun.

## Release history

| Version | Description |
|---|---|
| v0.1.0 | Original experimental FIFO baseline and earlier fixed-chunk comparison |
| v0.1.3 | Capped decoding and intermediate vocabulary-projection skipping, with T4 benchmark comparison |

The `v0.1.0` branch preserves the original baseline. `main` and `release/flux-v0.1.3` contain the current v0.1.3 candidate.
