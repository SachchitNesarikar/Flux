"""Public practice experiment. Writes results/practice.json.

python -m practice.run                       full experiment (Colab T4)
python -m practice.run --trials 1 --out x.json   quick check
"""
import argparse
import json
from pathlib import Path

import torch
import transformers

from practice.common import REVISION, ROOT, load_context, load_inputs
from practice.reference import BaselineEngine, oracle
from practice.replay import WARMUP, metrics, replay
from submission import make_engine


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["baseline", "optimized", "ablation"])
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--out", type=Path, default=ROOT / "results/practice.json")
    args = ap.parse_args()
    ctx, data = load_context(), load_inputs()
    factory = lambda v: BaselineEngine(ctx) if v == "baseline" else make_engine(ctx, v)
    result = dict(environment=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                                   transformers=transformers.__version__,
                                   target_revision=REVISION), workloads={}, summary={})
    expected = {w: {r["request_id"]: oracle(ctx, r) for r in data[w]} for w in args.workloads}
    for w in args.workloads:
        result["workloads"][w], result["summary"][w] = {}, {}
    # One variant at a time, baseline first, so that its peak memory does not
    # include the buffers that the optimized engine keeps for the process.
    for variant in args.variants:
        for name in args.workloads:
            fixture = data[name]
            replay(factory(variant), WARMUP)
            trials, scores = [], []
            for _ in range(args.trials):
                engine = factory(variant)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                records = replay(engine, fixture, name == "pressure")
                peak = torch.cuda.max_memory_allocated() / 2**20
                scores.append(metrics(records, fixture, expected[name]))
                trials.append(dict(
                    peak_allocated_mib=peak,
                    token_ids={k: r["token_ids"] for k, r in records.items()},
                    scheduled_arrival_ms={k: r["scheduled_arrival_ms"] for k, r in records.items()},
                    commit_ms={k: r["commit_ms"] for k, r in records.items()},
                    counters=getattr(engine, "counters", None)))
                shown = " ".join(f"{k}={v:.3f}" if k == "exact" else f"{k}={v:.0f}"
                                 for k, v in scores[-1].items())
                print(f"{name:8} {variant:9} {shown} peak_mib={peak:.0f}", flush=True)
            result["workloads"][name][variant] = dict(trials=trials)
            median = {k: sorted(s[k] for s in scores)[len(scores) // 2] for k in scores[0]}
            median["exact"] = min(s["exact"] for s in scores)
            result["summary"][name][variant] = median
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
