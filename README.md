# FLUX v0.4.11

A stock-shaped, graph-assisted Two Clocks implementation for greedy Qwen2.5-1.5B inference on one NVIDIA T4. v0.4.11 advances v0.4.0 with cheaper stock operations, CUDA graph replay, prefix-cache reuse and a measured scheduling ablation.

## Release status

v0.4.11 is the strongest saved single-request-forward implementation in this release line: every saved variant is 1.000 exact on the public practice workloads, and the optimized scheduler improves TTFT and Pressure inter-token gaps over both baseline and ablation.

| Release | State | Evidence |
|---|---|---|
| v0.1.0 | Measured T4 baseline | Fixed 64-token candidate regressed latency and missed one of twelve Pressure requests per trial |
| v0.2.0 | Implementation milestone | Four-decode oldest-first cap with 128-token prefill |
| v0.2.5 | Measured CPU/practice stage | 50/70 estimated public score: 30/30 exactness, 20/20 Burst, 0/20 Pressure |
| v0.3.0 | Measured T4 candidate | 2.229x Burst and 3.406x Pressure ratios, exact fraction 1.000 |
| v0.4.0 | Frozen T4 candidate | 2.322x Burst and 3.722x Pressure ratios, exact fraction 1.000 |
| v0.4.11 | Saved stock-shaped T4 run | 2.738x Burst TTFT and 2.864x Pressure gap ratios, exact fraction 1.000 |

The v0.4.11 ratios are derived from the median metrics in [results/practice.json](results/practice.json). They are public-practice results, not hidden-suite scores.

## v0.4.11 practice results

Environment: one Tesla T4, PyTorch 2.12.0+cu126, Transformers 5.15.1, target revision `8faed761d45a263340a0528343f099c05c9a4323`.

| Workload | Metric | FIFO baseline | Ablation | v0.4.11 optimized |
|---|---|---:|---:|---:|
| Burst | Median p95 TTFT | 8,268.518 ms | 4,249.476 ms | **3,018.116 ms** |
| Burst | Median makespan | 11,574.366 ms | 6,405.252 ms | **6,380.623 ms** |
| Burst | Peak allocated memory | 3,071.0 MiB | 3,089.4 MiB | **3,089.7 MiB** |
| Burst | Exact fraction | 1.000 | 1.000 | 1.000 |
| Pressure | Median p95 TTFT | 12,102.233 ms | 6,862.643 ms | **6,197.273 ms** |
| Pressure | Median p95 worst gap | 419.908 ms | 183.797 ms | **146.557 ms** |
| Pressure | Median makespan | 13,459.678 ms | 7,945.423 ms | **7,946.858 ms** |
| Pressure | Peak allocated memory | 3,084.4 MiB | 3,174.2 MiB | **3,174.2 MiB** |
| Pressure | Exact fraction | 1.000 | 1.000 | 1.000 |

Headline improvements:

- Burst p95 TTFT is 63.5% lower than baseline: **2.738x** baseline/optimized.
- Pressure p95 TTFT is 48.8% lower than baseline: **1.953x** baseline/optimized.
- Pressure p95 worst gap is 65.1% lower than baseline: **2.864x** baseline/optimized.
- The optimized Burst makespan is slightly faster than the ablation despite only 3.8 MiB more baseline-sized peak memory in that run.

## Design

| Part | File | Function |
|---|---|---|
| Scheduler | `twoclocks/scheduler.py` | Four oldest decoding streams receive one token per cycle; prefill uses oldest-prompt or shortest-remaining policy under a cost budget |
| Stock forward | `twoclocks/forward.py` | Stock Qwen2 operations on stock shapes with a preallocated KV buffer and lower Python overhead |
| CUDA graph | `twoclocks/graphs.py` | Captures attention-adjacent forward pieces once, checks replay against eager execution, and replays graph pieces |
| Prefix cache | `twoclocks/engine.py` | Copies KV for repeated 128-token chunks seen earlier in the same replay |
| Launch and commit | `twoclocks/engine.py` | Reads the next GPU token, performs the exact check, and commits when host-ready |

Exactness is checked by comparing logits and KV against the stock forward at first use. Graph replay is checked against eager execution in the same way. Graph construction occurs during the first engine setup, outside timed replay.

The ablation changes only scheduling policy: forward, prefix cache and commit behavior stay the same.

## Why v0.4.11 differs from v0.4.0

v0.4.0 used a frozen, broader Expanded/ANY engine with extensive qualification evidence. v0.4.11 moves toward simpler stock-shaped execution:

- fewer custom batch layouts;
- graph replay for repeated forward pieces;
- prefix reuse for repeated 128-token chunks;
- eager attention on stream-owned KV;
- one request per forward for exact oracle parity;
- stock-shape fallback whenever graph or KV comparisons differ.

This reduces implementation complexity and memory compared with the v0.4.0 Expanded path, while preserving the public-workload exactness result.

## Research directions

1. **Improve graph coverage.** Profile more shapes and add safe graph captures for repeated attention, MLP and projection pieces.
2. **Test hidden-like scheduling traces.** Randomize releases, prompt lengths, output budgets and prefix overlap beyond public workloads.
3. **Measure graph setup cold cost.** Graph construction is intentionally outside timed replay; private judges may count setup differently.
4. **Reduce host synchronization.** Keep GPU launches batched while avoiding unnecessary host copies and Python scheduling overhead.
5. **Compare prefix-cache policies.** Test pinned-cache budgets, eviction order and repeated-chunk length thresholds.
6. **Preserve stock fallback guarantees.** Keep eager verification for every captured graph shape and KV layout.

## Run

On a Colab T4:

```bash
python kit/benchmark/setup_t4.py
python kit/benchmark/prepare_inputs.py --out public-inputs.json
python -m practice.run
```

CPU and local checks:

```bash
python -m pytest tests -q
python -m experiments.graph_check
python -m experiments.check_gpu
python -m experiments.batching_numerics
python -m experiments.final_chunk_logits
python -m experiments.simulate
```

## Repository map

```text
submission.py       judged make_engine adapter
kit/                benchmark setup, public inputs and participant kit
practice/           replay, reference and practice runner
twoclocks/          scheduler, stock forward, graphs and prefix cache
experiments/        graph, GPU, batching and scheduling experiments
results/            saved public practice results
tests/              CPU and engine tests
colab_t4.ipynb      T4 notebook entry point
```

## Limitations

- Saved public practice evidence does not establish private-trace performance.
- CPU tests do not replace pinned T4 verification.
- Graph timing excludes graph-construction setup.
- Host callback timestamps differ from official judge callback timing.
