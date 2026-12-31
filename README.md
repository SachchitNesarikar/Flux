# FLUX v0.3.0

FLUX is an adaptive inference engine study for the **Drafts on Two Clocks** challenge. It focuses on keeping exact outputs while reducing Burst TTFT and Pressure inter-token latency on an NVIDIA T4.

## Release status

**v0.3.0 is the strongest measured release in this repository.** It preserves exact greedy output in every audited public-trial run and substantially improves both headline latency ratios.

| Release | State | Current result |
|---|---|---|
| v0.1.0 | Measured T4 baseline | Fixed 64-token candidate was slower and not correctness-clean on Pressure: 0.917 exact fraction |
| v0.2.0 | Implementation only | Decode cap of 4, 128-token prefill; T4 validation not recorded |
| v0.2.5 | Measured CPU/practice stage | 50/70 estimated public score: exactness 30/30, Burst 20/20, Pressure 0/20 |
| v0.3.0 | Measured T4 candidate | Burst ratio 2.229x, Pressure ratio 3.406x, exact fraction 1.000 |

The v0.3 score evidence is stored in [`evidence/ved-benchmark-and-profiles.txt`](evidence/ved-benchmark-and-profiles.txt). The ratios are compared against the uncapped FIFO baseline; this run did not preserve a separate total 70/70 score field in the evidence log, so the auditable headline is the exactness and ratio summary above.

## v0.3.0 T4 results

Environment: one NVIDIA Tesla T4, PyTorch 2.12.0+cu126, Transformers 5.15.1, target revision `8faed761d45a263340a0528343f099c05c9a4323`. All trials below were exact against the public oracle.

| Workload | Metric | FIFO baseline | Ablation | v0.3 optimized |
|---|---|---:|---:|---:|
| Burst | Median p95 TTFT | 9,271.817 ms | 4,512.252 ms | **4,159.127 ms** |
| Burst | Median makespan | 13,014.466 ms | 6,563.057 ms | **6,032.680 ms** |
| Burst | Peak allocated memory | 3,071.3 MiB | 3,346.5 MiB | 5,435.9 MiB |
| Burst | Exact fraction | 1.000 | 1.000 | 1.000 |
| Pressure | Median p95 TTFT | 13,595.036 ms | 6,662.092 ms | **6,160.153 ms** |
| Pressure | Median p95 worst gap | 437.172 ms | 140.797 ms | **128.338 ms** |
| Pressure | Median makespan | 15,132.956 ms | 7,931.448 ms | **7,372.561 ms** |
| Pressure | Peak allocated memory | 3,084.7 MiB | 3,603.6 MiB | 4,949.8 MiB |
| Pressure | Exact fraction | 1.000 | 1.000 | 1.000 |

The key improvements are:

- Burst p95 TTFT improved to roughly 55.1% of the measured FIFO baseline.
- Pressure p95 TTFT improved to roughly 45.3% of the measured FIFO baseline.
- Pressure p95 worst inter-token gap improved to roughly 29.4% of the baseline gap.
- The optimized variant exceeded both ablation and baseline latency ratios while preserving exact output.

## v0.1.0 and v0.2 observations

v0.1.0 showed why a small implementation change is not enough. The 64-token candidate increased Burst p95 TTFT from 7,401.417 ms to 9,257.664 ms and Pressure p95 TTFT from 11,678.136 ms to 13,921.169 ms. It also missed one of twelve Pressure requests in every trial. That run established FIFO, exactness, and result-schema baselines that later releases could improve against.

v0.2.0 introduced a four-decode oldest-first cap and 128-token prefill. v0.2.5 developed the more complete Two Clocks implementation and reached an estimated public score of 50/70: exactness 30/30 and Burst 20/20, with Pressure 0/20. The v0.3.0 run is the first archived release here that combined exactness with strong measured gains in both public workload families.

## What v0.3.0 implements

- Target-only FIFO and ablation variants for controlled comparison.
- A judged `optimized` adapter through [`submission.py`](submission.py).
- Batched decode, prefix reuse, KV-cache pooling, exactness guards, and telemetry.
- Public-practice replay, T4 setup, profiler evidence, and result validation.
- Burst and Streaming Pressure trial artifacts under [`results/`](results/) and [`evidence/`](evidence/).

## Best next research directions

1. **Reduce v0.3 peak memory.** Burst peak reached 5,435.9 MiB and Pressure 4,949.8 MiB. Investigate smaller scratch pools, cache reclamation, and compact decode occupancy.
2. **Improve the Pressure score.** The largest remaining public-workload gain is likely scheduler stability for steady streams, rather than faster individual forwards.
3. **Calibrate KV drift guards.** Characterize drift by prompt shape and decode position; retain exact fallback coverage without overpaying for rebuilds.
4. **Make prefix reuse more selective.** Measure prefix-trie hit quality, pinning cost, and eviction pressure across irregular arrivals.
5. **Test private-style workloads.** Vary prompt lengths, shared prefixes, output budgets, and release offsets beyond the public practice traces.
6. **Separate optimization cost from guard cost.** Profile batched decode, prefix matching, KV writes, exact rebuilds, and host transfers independently.

## Validate and reproduce

CPU and package setup:

```bash
python -m pip install -r requirements-dev-cpu.txt
pytest -q
```

The one-T4 run:

```bash
python benchmark/setup_t4.py
python benchmark/run_practice.py --out results/practice.json
python benchmark/validate_results.py results/practice.json --require-t4 --summary
```

For CPU-only smoke tests:

```bash
python benchmark/live_check.py --smoke-cpu
```

## Repository map

```text
two_clocks/   engine, scheduler, KV pool, prefix cache, guard and telemetry
benchmark/    replay, metrics, calibration, practice runner and validation
submission.py judged make_engine adapter
results/      raw public-practice artifacts
evidence/     v0.3 T4 benchmark and profiler evidence
doc/          design, roadmap and interview preparation
```

## Important limitations

- The v0.3 evidence is from public practice workloads, not private judging traces.
- Profile timings include profiler overhead and are diagnostic, not benchmark scores.
- Memory headroom and thermal behavior should be measured across repeated full-run trials.
- Report performance only on the stated T4/PyTorch/Transformers revision.
