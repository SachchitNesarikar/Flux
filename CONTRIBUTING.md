# Contributing to FLUX

FLUX is a research implementation specialized around the tested Qwen2.5-1.5B
and single Tesla T4 configuration. Changes to scheduling, forward execution,
CUDA graphs, KV state, or prefix reuse need exactness evidence as well as tests.

## Development setup

Use Python 3.11 for the CI-compatible development environment:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt -r requirements-dev-cpu.txt
```

`requirements.txt` contains the model library dependency. The CPU development
file installs a CPU-only PyTorch wheel so collection and correctness tests do
not require a CUDA toolkit. GPU benchmark dependencies are separate under
`kit/benchmark/requirements-t4.txt`; install them only in the intended T4
environment using `kit/benchmark/setup_t4.py`.

## Checks

```bash
python -m pytest tests -q -m "not gpu"
```

For CUDA graph changes, run the GPU-marked tests and the existing GPU checks on
a T4:

```bash
python -m pytest tests -q -m gpu
python -m experiments.graph_check
python -m experiments.gpu_suite
```

CPU success is not GPU qualification. Do not weaken or remove exactness
assertions to make a check pass.

## Branches and commits

Use short-lived branches such as `feat/scheduler-policy`, `fix/graph-fallback`,
`perf/t4-prefill`, or `docs/benchmark-manifest`. Use Conventional Commit
subjects with one of these types: `feat`, `fix`, `perf`, `test`, `bench`,
`docs`, `refactor`, `ci`, `build`, or `chore`.

Examples:

```text
feat(scheduler): add latency-aware request selection
fix(engine): preserve eager fallback on graph mismatch
perf(cuda): improve graph replay efficiency
test(cache): verify prefix reuse correctness
bench(t4): record pressure workload results
docs(architecture): explain two-clock scheduling
ci(test): add CPU correctness workflow
```

## Pull requests and regressions

Describe the user-visible or research problem, the implementation area, and
the checks actually run. Include compatibility or documentation effects. A
change that makes a performance claim must include the raw measurements and
the complete provenance described in [the benchmark guide](docs/benchmarking.md).
For correctness or performance regressions, include baseline and candidate
commits, exact reproduction commands, environment, workload, trial count,
exactness outcome, and raw artifacts. Never replace historical result files
with a new run under the same name.
