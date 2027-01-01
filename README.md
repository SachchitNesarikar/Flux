<div align="center">
  <img src="assets/flux-logo.png" alt="FLUX logo" width="600" />
  <h1>FLUX — Adaptive Inference Engine</h1>
  <p><strong>Latency-aware scheduling and inference-path optimization for local LLM inference.</strong></p>

  <p>
    <a href="#highlights">Highlights</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#benchmarks">Benchmarks</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#roadmap">Roadmap</a> ·
    <a href="#limitations">Limitations</a>
  </p>
</div>

---

## Overview

FLUX is an **experimental LLM inference optimization engine**: a graph-assisted, stock-shaped **Two Clocks** implementation for greedy Qwen2.5-1.5B inference on a single NVIDIA T4.

It keeps several decoding requests active, schedules the four oldest streams at a time, reuses repeated prompt prefixes, and captures repeated forward pieces with CUDA graphs. Eager stock PyTorch forward paths remain available for verification and fallback.

## Highlights

- **Oldest-first scheduling.** Advances the oldest active decode streams while controlling prefill work.
- **Low-overhead forward.** Stock-shaped Qwen2 operations with less Python launch overhead.
- **CUDA graph replay.** Reuses captured attention-adjacent forward pieces.
- **Prefix reuse.** Copies KV state for repeated 128-token prompt chunks.
- **Verified by design.** Separate eager verification and fallback for graph replay and KV state.
- **Measured in isolation.** An ablation separates the scheduling change from forward, cache and commit behavior.

On the public practice workloads, compared with the FIFO baseline:

| Workload | p95 TTFT | Makespan | Exact fraction |
|---|---:|---:|---:|
| Burst | **63.5% lower** | **44.9% lower** | 1.000 |
| Pressure | **48.8% lower** | **41.0% lower** | 1.000 |

## Quick start

Run on a Colab T4:

```bash
python kit/benchmark/setup_t4.py
python kit/benchmark/prepare_inputs.py --out public-inputs.json
python -m practice.run
```

### Shared Colab runner

To use the shared cross-project runner, upload `two_clocks_colab.py` from a Colab cell (do not check it against an older hard-coded SHA-256):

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

The runner then asks for the project ZIP and discovers its layout instead of matching its SHA-256. The ZIP must contain a compatible project with:

- `submission.py`
- the canonical `public-workloads.json`, at its root or under `kit/`
- a T4 setup script under `benchmark/` or `kit/benchmark/`

### Tests and local checks

For CPU development and test collection, install the shared dependencies and
CPU-only development dependencies:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt -r requirements-dev-cpu.txt
python -m pytest tests -q -m "not gpu"
```

The GPU-marked test and experiments require the pinned T4 setup described in
`kit/benchmark/requirements-t4.txt` and `kit/benchmark/setup_t4.py`:

```bash
python -m pytest tests -q -m gpu
python -m experiments.graph_check
python -m experiments.check_gpu
python -m experiments.batching_numerics
python -m experiments.final_chunk_logits
python -m experiments.simulate
```

## Benchmarks

**Environment:** one Tesla T4 · PyTorch 2.12.0+cu126 · Transformers 5.15.1 · target revision `8faed761d45a263340a0528343f099c05c9a4323`

![v0.4.11 benchmark and profile run](assets/flux-v0411-run.png)

The run above combines the public-workload metrics with the process profile. All saved variants report an exact fraction of `1.000` on both practice workloads.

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

The Burst trace combines many concurrent requests. The main gains are in p95 time-to-first-token (TTFT) and end-to-end makespan, with exactness checks still passing.

| Metric | Baseline | Ablation | Optimized |
|---|---:|---:|---:|
| p95 TTFT | 8,268.518 ms | 4,249.476 ms | **3,018.116 ms** |
| Makespan | 11,574.366 ms | 6,405.252 ms | **6,380.623 ms** |

<div align="center">

| CPU profile | GPU profile |
|---|---|
| ![Burst CPU profile](assets/burst-cpu-profile.png) | ![Burst GPU profile](assets/burst-gpu-profile.png) |

</div>

The CPU profile shows host-side scheduling and launch activity. The GPU profile shows repeated CUDA kernels and their dominant cumulative time.

### Pressure profile

The Pressure trace measures latency under sustained request activity and is especially sensitive to p95 worst inter-token gap and p95 TTFT.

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

## Architecture

See [the architecture guide](docs/architecture.md) and
[benchmark provenance requirements](docs/benchmarking.md).

| Component | File | Responsibility |
|---|---|---|
| Scheduler | `twoclocks/scheduler.py` | Gives the four oldest decoding streams one token per cycle; prefills by oldest-prompt or shortest-remaining policy under a cost budget |
| Stock forward | `twoclocks/forward.py` | Runs stock Qwen2 operations on stock shapes with a preallocated KV buffer and lower Python overhead |
| CUDA graph | `twoclocks/graphs.py` | Captures attention-adjacent forward pieces once, checks replay against eager execution, and replays them |
| Prefix cache | `twoclocks/engine.py` | Copies KV for repeated 128-token chunks seen earlier in the same replay |
| Launch and commit | `twoclocks/engine.py` | Reads the next GPU token, performs the exact check, and commits when host-ready |

### Correctness model

Exactness is checked by comparing logits and KV state against the stock forward at first use. Graph replay is checked against eager execution in the same way. Graph construction occurs during the first engine setup, outside timed replay.

The ablation changes only the scheduling policy: forward, prefix cache and commit behavior stay the same.

### Design changes since v0.4.0

v0.4.0 used a frozen, broader Expanded/ANY engine with extensive qualification evidence. v0.4.11 moves toward simpler, stock-shaped execution:

- fewer custom batch layouts;
- graph replay for repeated forward pieces;
- prefix reuse for repeated 128-token chunks;
- eager attention on stream-owned KV;
- one request per forward for exact oracle parity;
- stock-shape fallback whenever graph or KV comparisons differ.

This reduces implementation complexity and memory compared with the v0.4.0 Expanded path, while preserving exactness on the public workloads.

## Project status

**v0.4.11 — measured practice release**

This is the strongest saved implementation in the FLUX line tested with the same public workloads and a stock-shaped execution path. It is ready as a reproducible practice candidate, with T4 measurements and CPU checks recorded in the repository.

> [!IMPORTANT]
> Results are based on public practice workloads, not hidden-suite scoring. Peak memory, setup cost, host timing and private workload behavior still need to be measured on the final judge environment.

The measured scope is greedy Qwen2.5-1.5B decoding on one Tesla T4, using the
saved public Burst and Pressure practice workloads. The eager forward uses
Qwen2-shaped Transformers module fields; the graph path captures one-token and
128-token pieces when CUDA is available and replay checks pass. These results
are hardware-, software-, model-revision-, and workload-dependent research
evidence. They do not establish general model support or production readiness.

Release and contributor guidance: [contributing](CONTRIBUTING.md),
[release policy](RELEASE_POLICY.md), [changelog](CHANGELOG.md), and
[security policy](SECURITY.md).

**v0.4.11 does not claim:**

- to be a hidden-workload benchmark;
- a guaranteed percentage improvement across every trace;
- that timed replay includes graph-construction setup;
- to replace the stock forward as the correctness reference.

### Release history

| Release | State | Evidence |
|---|---|---|
| v0.1.0 | Measured T4 baseline | Fixed 64-token candidate regressed latency and missed one of twelve Pressure requests per trial |
| v0.2.0 | Implementation milestone | Four-decode oldest-first cap with 128-token prefill |
| v0.2.5 | Measured CPU/practice stage | 50/70 estimated public score: 30/30 exactness, 20/20 Burst, 0/20 Pressure |
| v0.3.0 | Measured T4 candidate | Burst and Pressure runs reached exact fraction 1.000 |
| v0.4.0 | Frozen T4 candidate | Expanded/ANY engine with exact fraction 1.000 on public practice |
| v0.4.11 | Saved stock-shaped T4 run | Stock-shaped execution with exact fraction 1.000 on public practice |

## Roadmap

1. **Improve graph coverage.** Profile more shapes and add safe graph captures for repeated attention, MLP and projection pieces.
2. **Test hidden-like scheduling traces.** Randomize releases, prompt lengths, output budgets and prefix overlap beyond public workloads.
3. **Measure graph setup cold cost.** Graph construction is intentionally outside timed replay; private judges may count setup differently.
4. **Reduce host synchronization.** Keep GPU launches batched while avoiding unnecessary host copies and Python scheduling overhead.
5. **Compare prefix-cache policies.** Test pinned-cache budgets, eviction order and repeated-chunk length thresholds.
6. **Preserve stock fallback guarantees.** Keep eager verification for every captured graph shape and KV layout.

## Repository structure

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

## Contributing

Issues and pull requests are welcome. Before submitting a change:

1. Run `python -m pytest tests -q`.
2. For changes to the forward, graph or KV paths, verify on a T4 and confirm the exact fraction remains `1.000`.
3. For performance claims, include the workload, environment and before/after numbers.

## Limitations

- Saved public practice evidence does not establish private-trace performance.
- CPU tests do not replace pinned T4 verification.
- Graph timing excludes graph-construction setup.
- Host callback timestamps differ from official judge callback timing.
