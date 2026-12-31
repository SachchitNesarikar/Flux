"""Profile one v0.3 public replay separately from official latency measurements."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("burst", "pressure"), default="burst")
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    args = parser.parse_args()

    root = Path.cwd()
    if not (root / "submission.py").is_file() or not (root / "benchmark" / "runner.py").is_file():
        raise RuntimeError("Run this script from the extracted Flux v0.3 project root.")
    if not args.inputs.is_file():
        raise FileNotFoundError(f"{args.inputs} is missing; first run benchmark/prepare_inputs.py.")
    sys.path.insert(0, str(root))

    import torch
    from torch.profiler import ProfilerActivity, profile, schedule
    from benchmark.driver import replay
    from benchmark.runner import load_model, make_variant, warmup
    from policies.capped_decode import MAX_DECODES_PER_STEP

    fixtures = json.loads(args.inputs.read_text(encoding="utf-8"))
    fixture = fixtures[args.workload]
    target, environment = load_model()
    eos_id = int(getattr(target.config, "eos_token_id", 0) or 0)
    context = SimpleNamespace(target=target, device="cuda", max_active=8, eos_id=eos_id)
    warmup(target, "cuda", 8, eos_id, "optimized", MAX_DECODES_PER_STEP)
    torch.cuda.synchronize()
    engine = make_variant(context, "optimized", MAX_DECODES_PER_STEP)
    if not engine.last_token_logits_only or engine.max_decodes_per_step != 4:
        raise RuntimeError("Expected the unmodified v0.3 optimized engine.")
    steady_ids = {str(r["request_id"]) for r in fixture if r.get("steady", False)}

    print("Environment:", json.dumps(environment), flush=True)
    print(f"Profiling {args.workload}; timings include profiler overhead and are not benchmark scores.", flush=True)

    class ProfiledEngine:
        def step(self, arrivals, emit):
            engine.step(arrivals, emit)
            prof.step()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=8, warmup=1, active=4, repeat=1),
    ) as prof:
        records, _ = replay(ProfiledEngine(), fixture, args.workload, steady_ids, deadline_seconds=180.0)
        torch.cuda.synchronize()
    for request in fixture:
        rid = str(request["request_id"])
        if len(records[rid]["token_ids"]) != int(request["output_tokens"]):
            raise RuntimeError(f"Incomplete output for {rid}.")
    print("\n--- CPU operations ---")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
    print("\n--- GPU operations ---")
    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20))
    print("\nDiagnostic only: compare latency and exactness using the normal benchmark.")


if __name__ == "__main__":
    main()
