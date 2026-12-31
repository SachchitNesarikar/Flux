"""Format and profile VedMakes' unchanged TwoClocks implementation."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def load_repo():
    root = Path.cwd()
    required = ("submission.py", "replay.py", "audit.py", "public-workloads.json")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise RuntimeError(f"Run from VedMakes' repository root; missing: {', '.join(missing)}")
    sys.path.insert(0, str(root))
    return root


def format_trials(root):
    from audit import audit

    raw_path = root / "results" / "practice.json"
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    expected_hash = data["environment"]["adapter_sha256"]
    actual_hash = hashlib.sha256((root / "submission.py").read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        raise RuntimeError("Adapter SHA-256 differs from the saved run; rerun practice.py.")
    print("Validated adapter SHA-256:", actual_hash, flush=True)
    audit(raw_path)
    with (root / "results" / "practice_evidence" / "trials.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    print("\n--- Audited per-trial results ---")
    for workload in ("burst", "pressure"):
        for variant in ("baseline", "optimized", "ablation"):
            trials = [r for r in rows if r["workload"] == workload and r["variant"] == variant]
            if len(trials) != 3:
                raise RuntimeError(f"Expected three {workload}/{variant} trials; got {len(trials)}.")
            for row in trials:
                gap = f", p95_worst_gap={float(row['worst_gap_ms']):.3f} ms" if workload == "pressure" else ""
                print(
                    f"[{workload}] {variant} trial {row['trial']}/3: "
                    f"exact={float(row['exact_fraction']):.3f}, "
                    f"p95_ttft={float(row['ttft_ms']):.3f} ms{gap}, "
                    f"makespan={float(row['makespan_ms']):.3f} ms, "
                    f"peak={float(row['peak_allocated_mib']):.1f} MiB"
                )


def profile_replay(root, workload):
    import torch
    import transformers
    from torch.profiler import ProfilerActivity, profile, schedule
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    import replay as driver
    from audit import inspect
    from benchmark.prepare_inputs import TARGET, TARGET_REVISION, prepare

    if torch.__version__ != "2.12.0+cu126" or transformers.__version__ != "5.15.1":
        raise RuntimeError(f"Wrong pinned runtime: torch={torch.__version__}, transformers={transformers.__version__}")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0).split()[-1] != "T4":
        raise RuntimeError("A single NVIDIA T4 is required.")
    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    manifest = json.loads((root / "public-workloads.json").read_text(encoding="utf-8"))
    fixture = prepare(manifest, tokenizer)[workload]
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).eval().to("cuda")
    context = SimpleNamespace(target=model, device="cuda", max_active=8, eos_id=tokenizer.eos_token_id)
    driver.replay(context, "optimized", driver.WARM)
    torch.cuda.synchronize()

    original_factory = driver.factory

    class ProfiledEngine:
        def __init__(self, engine):
            self.engine = engine

        def __getattr__(self, name):
            return getattr(self.engine, name)

        def step(self, arrivals, emit):
            result = self.engine.step(arrivals, emit)
            prof.step()
            return result

    def factory(ctx, variant):
        return ProfiledEngine(original_factory(ctx, variant))

    print(f"\n--- {workload.upper()} PROFILE ---", flush=True)
    print("Four sampled steps after eight wait steps; profiler overhead makes timings non-benchmark data.", flush=True)
    try:
        driver.factory = factory
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=8, warmup=1, active=4, repeat=1),
        ) as prof:
            sample, trace = driver.replay(context, "optimized", fixture)
            torch.cuda.synchronize()
    finally:
        driver.factory = original_factory

    oracle_path = root / "results" / "practice_evidence" / "oracle.json"
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))[workload]
    detail = inspect(sample, trace, fixture, oracle, "optimized")
    if detail["exact_fraction"] != 1:
        raise RuntimeError(f"Profiled output differs from saved oracle: {detail['exact_fraction']:.3f}")
    print("\n--- CPU operations ---")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
    print("\n--- GPU operations ---")
    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20))
    print("Profiled output matches the saved public oracle. Use practice.py for latency and memory scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("format", "profile"))
    parser.add_argument("--workload", choices=("burst", "pressure"), default="pressure")
    args = parser.parse_args()
    root = load_repo()
    if args.command == "format":
        format_trials(root)
    else:
        profile_replay(root, args.workload)


if __name__ == "__main__":
    main()
