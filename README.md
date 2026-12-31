<div align="center">
  <img src="assets/flux-logo.png" alt="FLUX logo" width="600" />
  <h1>FLUX — Adaptive Inference Engine</h1>
  <hr />
  <p><strong>Exploring latency-aware scheduling and inference-path optimization for local LLM inference.</strong></p>
</div>

## v0.4.11

A graph-assisted, stock-shaped Two Clocks implementation for greedy Qwen2.5-1.5B inference on one NVIDIA T4.

FLUX keeps several decoding requests active, schedules four oldest streams at a time, reuses repeated prompt prefixes, and captures repeated forward pieces with CUDA graphs. Eager stock PyTorch forward paths remain available as a verification and fallback path.

## Release Status

**Current status: v0.4.11 measured practice release**

This release is the strongest saved implementation in the FLUX line tested with the same public workloads and a stock-shaped execution path. It is ready as a reproducible practice candidate, with T4 measurements and CPU checks recorded in the repository.

The result is based on public practice workloads, not hidden-suite scoring. Peak memory, setup cost, host timing, and private workload behavior still need to be measured on the final judge environment.

### What v0.4.11 introduces

- A scheduling policy that advances the oldest active decode streams while controlling prefill work.
- Stock-shaped Qwen2 forward operations with lower Python launch overhead.
- CUDA graph replay for repeated attention-adjacent forward pieces.
- Prefix reuse for repeated 128-token prompt chunks.
- Separate eager verification and fallback behavior for graph replay and KV state.
- A measured ablation that isolates the scheduling change from the forward, cache, and commit behavior.

### What v0.4.11 is not claiming

- It is not a hidden-workload benchmark.
- It is not a guaranteed percentage improvement across every trace.
- It does not include graph-construction setup in timed replay measurements.
- It does not replace the stock forward as the correctness reference.

| Release | State | Evidence |
|---|---|---|
| v0.1.0 | Measured T4 baseline | Fixed 64-token candidate regressed latency and missed one of twelve Pressure requests per trial |
| v0.2.0 | Implementation milestone | Four-decode oldest-first cap with 128-token prefill |
| v0.2.5 | Measured CPU/practice stage | 50/70 estimated public score: 30/30 exactness, 20/20 Burst, 0/20 Pressure |
| v0.3.0 | Measured T4 candidate | Burst and Pressure runs reached exact fraction 1.000 |
| v0.4.0 | Frozen T4 candidate | Expanded/ANY engine with exact fraction 1.000 on public practice |
| v0.4.11 | Saved stock-shaped T4 run | Stock-shaped execution with exact fraction 1.000 on public practice |

## v0.4.11 Practice Results

Environment: one Tesla T4, PyTorch 2.12.0+cu126, Transformers 5.15.1, target revision `8faed761d45a263340a0528343f099c05c9a4323`.

![v0.4.11 benchmark and profile run](assets/flux-v0411-run.png)

The run above combines the public-workload metrics with the process profile. All saved variants report exact fraction `1.000` for both practice workloads.

### Summary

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

### Burst profile

The Burst trace combines many concurrent requests. The main gains are in p95 time-to-first-token and end-to-end makespan; the exactness checks still pass.

| Metric | Baseline | Ablation | Optimized |
|---|---:|---:|---:|
| p95 TTFT | 8,268.518 ms | 4,249.476 ms | **3,018.116 ms** |
| Makespan | 11,574.366 ms | 6,405.252 ms | **6,380.623 ms** |

<div align="center">

| CPU profile | GPU profile |
|---|---|
| ![Burst CPU profile](assets/burst-cpu-profile.png) | ![Burst GPU profile](assets/burst-gpu-profile.png) |

</div>

The CPU profile shows host-side scheduling and launch activity, while the GPU profile shows repeated CUDA kernels and their dominant cumulative time.

### Pressure profile

The Pressure trace measures latency under sustained request activity. It is especially sensitive to p95 worst inter-token gap and p95 TTFT.

| Metric | Baseline | Ablation | Optimized |
|---|---:|---:|---:|
| p95 TTFT | 12,102.233 ms | 6,862.643 ms | **6,197.273 ms** |
| p95 worst gap | 419.908 ms | 183.797 ms | **146.557 ms** |
| Makespan | 13,459.678 ms | 7,945.423 ms | **7,946.858 ms** |

<div align="center">

| CPU profile | GPU profile |
|---|---|
| ![Pressure CPU profile](assets/pressure-cpu-profile.png) | ![Pressure GPU profile](assets/pressure-gpu-profile.png) |

</div>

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

For the shared cross-project Colab runner, upload `two_clocks_colab.py` using a Colab cell
like this (do not check it against an older hard-coded SHA-256):

```python
from google.colab import files
from pathlib import Path
import tempfile

uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError("Upload exactly two_clocks_colab.py.")
name, data = next(iter(uploaded.items()))
if name != "two_clocks_colab.py":
    raise ValueError(f"Expected two_clocks_colab.py, got {name!r}.")
helper = Path(tempfile.mkdtemp(prefix="runner-")) / name
helper.write_bytes(data)
exec(compile(data, str(helper), "exec"),
     {"__name__": "__main__", "__file__": str(helper)})
```

The runner then asks for the project ZIP and discovers its layout instead of matching its
SHA-256. The ZIP must contain a compatible project with `submission.py`, the canonical
`public-workloads.json` at its root or under `kit/`, and a T4 setup script under `benchmark/`
or `kit/benchmark/`.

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
two_clocks_colab.py shared Colab runner for compatible project ZIPs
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
