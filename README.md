# FLUX v0.4.0

A measured Drafts on Two Clocks implementation for greedy Qwen2.5-1.5B inference on one NVIDIA T4. v0.4 combines adaptive scheduling, captured WIDE attention shapes and an expanded KV decoder with exact-output auditing.

## Release status

v0.4.0 is the strongest Frozen Engine candidate in this repository. It passed the public timing guards and exactness checks in the saved three-trial T4 run.

| Release | State | Evidence |
|---|---|---|
| v0.1.0 | Measured T4 baseline | 64-token optimization regressed latency and missed one of twelve Pressure requests per trial |
| v0.2.0 | Implementation milestone | Added a four-decode oldest-first cap and 128-token prefill; T4 evidence not recorded |
| v0.2.5 | Measured CPU/practice stage | Estimated 50/70 public score: 30/30 exactness, 20/20 Burst, 0/20 Pressure |
| v0.3.0 | Measured T4 candidate | 2.229x Burst and 3.406x Pressure ratios, with 1.000 exactness |
| v0.4.0 | Frozen T4 candidate | 2.322x Burst and 3.722x Pressure ratios, with 1.000 exactness |

The complete v0.4 investigation is under [Investigations/competetion](Investigations/competetion/), with consolidated conclusions in [C13 findings](Investigations/competetion/findings/C13-findings.md).

## v0.4.0 public practice

Environment: one Tesla T4, PyTorch 2.12.0+cu126, Transformers 5.15.1, CUDA 12.6, and target revision `8faed761d45a263340a0528343f099c05c9a4323`. Latency uses host callback `perf_counter` timestamps.

| Workload | Metric | FIFO baseline | Pieces ablation | v0.4 optimized |
|---|---|---:|---:|---:|
| Burst | Median p95 TTFT | 9,724.052 ms | 4,479.099 ms | **4,187.804 ms** |
| Burst | Median makespan | 13,635.132 ms | 6,475.223 ms | **6,037.614 ms** |
| Burst | Peak allocated memory | 3,071.3 MiB | 3,346.5 MiB | 5,435.9 MiB |
| Burst | Exact fraction | 1.000 | 1.000 | 1.000 |
| Pressure | Median p95 TTFT | 14,380.898 ms | 6,619.760 ms | **6,187.101 ms** |
| Pressure | Median p95 worst gap | 476.258 ms | 143.510 ms | **127.959 ms** |
| Pressure | Median makespan | 16,073.242 ms | 7,940.725 ms | **7,328.254 ms** |
| Pressure | Peak allocated memory | 3,084.7 MiB | 3,603.6 MiB | 4,949.8 MiB |
| Pressure | Exact fraction | 1.000 | 1.000 | 1.000 |

Audit ratios:

- Burst primary metric: **2.322x** over baseline.
- Pressure primary metric: **3.722x** over baseline.
- All three optimized and ablation trials passed exactness and timing guards.

## How v0.4 works

- `Engine.choose` forecasts live decode and prefill work before the adapter commits the step.
- The scheduler processes decoding before the oldest eligible prefill, preserving FIFO admission and the 90-second replay deadline.
- `Wide` captures repeated prefill shapes and avoids unnecessarily varying cache layouts.
- `Expanded` prepares key and value tensors for reuse during optimized decode instead of repeating native dynamic-cache work.
- The pieces ablation keeps the scheduling policy while replacing Expanded decode with native attention under a dynamic cache.
- Exact emitted IDs are checked independently against the saved public oracle.

The implementation entry point is [submission.py](submission.py). Replay behavior is in [replay.py](replay.py), and saved-run auditing is in [audit.py](audit.py).

## Research path

The C10-C13 investigations narrowed v0.4 from broad experiments to one frozen candidate:

- C10-C11 established exact scheduling, segmented prefill, lookup behavior and selective decode candidates.
- C12 showed that pausing any prefill chunk could reduce Pressure gaps while increasing some Burst trade-offs.
- C13 froze the ANY + WIDE + Expanded arrangement after repeated qualification checks.
- Across 68 qualification cases and 81 timed repetitions, the frozen adapter reproduced exact IDs and passed timing guards on all measured public workloads.
- Seven stress workloads exposed a remaining generalization split: four improve strongly, while Sparse and Opaque did not clear the 2x threshold.

See [C12 findings](Investigations/competetion/findings/C12-findings.md) and [C13 findings](Investigations/competetion/findings/C13-findings.md) for the decisions and limitations.

## Best next research directions

1. **Recover memory headroom.** v0.4 reached 5.44 GiB on Burst and 4.95 GiB on Pressure. Test tighter Expanded cache allocation and shorter captured strides.
2. **Generalize pauses.** Verify when an interruptible prefill benefits Sparse, Opaque, short prompts and isolated arrivals without hurting Burst TTFT.
3. **Improve prefix reuse.** Test terminal reuse and trie hit quality on duplicate-heavy workloads; weak hits add little benefit.
4. **Characterize hardware geometry.** Preserve qualified KV allocation and projection strides across T4 kernels because width-shape changes can alter FP16 values.
5. **Test additional private-style traces.** Expand 768-token prompts, pressure triggers, irregular releases, repeated prefixes and 12-64 token output budgets.
6. **Separate total cost.** Profile scheduling, prefill, decode, KV writes, host callbacks and exact guard fallback independently before adding a larger mechanism.

## Reproduce and audit

Run the T4 practice pipeline:

```bash
python benchmark/setup_t4.py
python practice.py
python audit.py results/practice.json
```

The saved run is reproduced with:

```bash
python audit.py results/practice.json
```

Tiny CPU tests:

```bash
python -m unittest discover -s tests -v
```

Additional checks:

```bash
python canary.py
python practice.py --mini
python practice.py --stress
```

## Repository map

```text
submission.py                         judged make_engine adapter
replay.py                             reference replay and FIFO baseline
practice.py                           T4 practice runner
audit.py                             offline evidence auditor
Investigations/                      MLP and competition experiments
Investigations/competetion/findings/  experiment decisions and conclusions
results/practice.json                 saved public T4 practice run
results/practice_evidence/            per-trial traces and independent oracle
public-oracle.json                    public canary output
```

## Limitations

- Saved public evidence does not establish private-suite performance.
- Local stress workloads show both gains and regressions across different traffic shapes.
- Memory measurements are allocation-heavy and should be repeated with locked T4 clocks.
- Profile and callback timing should not be mixed with other GPU or runtime versions.
