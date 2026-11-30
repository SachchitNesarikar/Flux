from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from benchmark.driver import replay
from benchmark.metrics import request_metrics
from benchmark.oracle import generate_oracle
from policies.fifo import build_baseline
from submission import make_engine

ROOT = Path(__file__).resolve().parents[1]
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
TARGET_MODEL = "Qwen/Qwen2.5-1.5B"
VARIANTS = ("baseline", "optimized", "ablation")


def load_model():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a Colab T4 runtime for scored measurements.")
    if torch.__version__ != "2.12.0+cu126":
        raise RuntimeError(f"Expected PyTorch 2.12.0+cu126, found {torch.__version__!r}.")
    if transformers.__version__ != "5.15.1":
        raise RuntimeError(f"Expected Transformers 5.15.1, found {transformers.__version__!r}.")
    if torch.version.cuda != "12.6":
        raise RuntimeError(f"Expected CUDA 12.6, found {torch.version.cuda!r}.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly one GPU, found {torch.cuda.device_count()}.")
    gpu = torch.cuda.get_device_name(0)
    if gpu.split()[-1] != "T4" or torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError(f"Official measurements require one NVIDIA T4; found {gpu!r}.")
    model = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL,
        revision=TARGET_REVISION,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.to("cuda")
    return model, {
        "gpu": gpu,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_revision": TARGET_REVISION,
    }


def make_variant(context, variant: str, optimized_chunk_size: int):
    if variant == "baseline":
        return build_baseline(context)
    if variant == "optimized":
        return make_engine(context, "optimized") if optimized_chunk_size == 64 else make_engine_with_chunk(context, optimized_chunk_size)
    if variant == "ablation":
        return make_engine(context, "ablation")
    raise ValueError(variant)


def make_engine_with_chunk(context, chunk_size: int):
    from policies.chunked_fifo import build_chunked_fifo
    return build_chunked_fifo(context, chunk_size=chunk_size)


def warmup(target, device: str, max_active: int, eos_id: int, variant: str,
           optimized_chunk_size: int):
    context = SimpleNamespace(target=target, device=device, max_active=max_active, eos_id=eos_id)
    engine = make_variant(context, variant, optimized_chunk_size)
    warmup_requests = [
        {"request_id": "warmup-a", "arrival_ms": 0.0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "warmup-b", "arrival_ms": 0.0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    counts = {r["request_id"]: 0 for r in warmup_requests}

    def emit(rid, token):
        counts[rid] += 1

    engine.step(warmup_requests, emit)
    while any(counts[r["request_id"]] < 3 for r in warmup_requests):
        engine.step([], emit)


def run_one(target, workload: str, fixture: list[dict],
            variant: str, optimized_chunk_size: int):
    import torch

    max_active = 8
    eos_id = int(getattr(target.config, "eos_token_id", 0) or 0)
    context = SimpleNamespace(target=target, device="cuda", max_active=max_active, eos_id=eos_id)

    # Required fixed warmup is performed separately for each variant/workload run.
    warmup(target, "cuda", max_active, eos_id, variant, optimized_chunk_size)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    engine = make_variant(context, variant, optimized_chunk_size)
    steady_ids = {str(r["request_id"]) for r in fixture if r.get("steady", False)}
    records, replay_meta = replay(engine, fixture, workload, steady_ids, deadline_seconds=90.0)
    torch.cuda.synchronize()
    peak_mib = float(torch.cuda.max_memory_allocated() / (2 ** 20))

    # Every request must have exactly its requested number of commits.
    for req in fixture:
        rid = str(req["request_id"])
        expected_count = int(req["output_tokens"])
        if len(records[rid]["token_ids"]) != expected_count:
            raise RuntimeError(f"{rid}: emitted {len(records[rid]['token_ids'])}, expected {expected_count}")

    metrics = request_metrics(records, steady_ids if workload == "pressure" else None)
    metrics["peak_allocated_mib"] = peak_mib
    metrics["elapsed_ms"] = replay_meta["elapsed_ms"]
    metrics["trigger_ms"] = replay_meta["trigger_ms"]
    return records, metrics


def exact_fraction(records: dict, oracle: dict) -> tuple[float, dict]:
    """Compare every expected request against the independent greedy oracle."""
    checks = {
        rid: (rid in records and records[rid]["token_ids"] == tokens)
        for rid, tokens in oracle.items()
    }
    return (sum(checks.values()) / len(checks) if checks else 1.0), checks


def run(args):
    inputs_path = Path(args.inputs)
    if not inputs_path.is_absolute():
        inputs_path = (Path.cwd() / inputs_path).resolve()
    if not inputs_path.exists():
        raise FileNotFoundError(f"Missing tokenized inputs: {inputs_path}. Run benchmark/prepare_inputs.py first.")
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    target, environment = load_model()

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = ROOT / "results" / "processed" / "trial_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    selected_workloads = [args.workload] if args.workload != "all" else ["burst", "pressure"]
    selected_variants = list(VARIANTS) if args.variant == "all" else (
        ["baseline"] if args.variant == "baseline" else ["baseline", args.variant]
    )
    raw = {
        "environment": environment,
        "workloads": {name: {} for name in selected_workloads},
    }
    sidecar = {"environment": environment, "workloads": {name: {} for name in selected_workloads}}

    for workload in selected_workloads:
        fixture = inputs[workload]
        # Generate the correctness oracle outside timed replays. Each request is
        # evaluated independently with the prescribed 128-token prefill chunks.
        oracle = generate_oracle(target, "cuda", fixture, max_active=1, prefill_chunk_size=128)
        for variant in selected_variants:
            trials = []
            trial_summaries = []
            for trial in range(args.trials):
                records, metrics = run_one(
                    target, workload, fixture, variant,
                    args.optimized_chunk_size,
                )
                fraction, checks = exact_fraction(records, oracle)
                raw_trial = {"peak_allocated_mib": metrics["peak_allocated_mib"]}
                for rid, record in records.items():
                    raw_trial[rid] = record
                trials.append(raw_trial)
                trial_summaries.append({**metrics, "exact_request_fraction": fraction,
                                        "exact_requests": checks})
                gap_text = (f", p95_worst_gap={metrics['p95_worst_gap_ms']:.3f} ms"
                            if "p95_worst_gap_ms" in metrics else "")
                print(f"[{workload}] {variant} trial {trial + 1}/{args.trials}: "
                      f"exact={fraction:.3f}, p95_ttft={metrics['p95_ttft_ms']:.3f} ms"
                      f"{gap_text}, makespan={metrics['makespan_ms']:.3f} ms, "
                      f"peak={metrics['peak_allocated_mib']:.1f} MiB")
            raw["workloads"][workload][variant] = {"trials": trials}
            sidecar["workloads"][workload][variant] = {"trials": trial_summaries}

    # Keep the official raw schema clean: only measured runs and required fields.
    if (set(selected_workloads) == {"burst", "pressure"}
            and set(selected_variants) == set(VARIANTS) and args.trials == 3):
        from benchmark.validate_results import validate_practice
        validate_practice(raw, inputs)
    output_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote raw practice data: {output_path}")
    print(f"Wrote correctness/metric sidecar: {summary_path}")

    if set(selected_workloads) == {"burst", "pressure"} and set(selected_variants) == set(VARIANTS) and args.trials == 3:
        from benchmark.report import generate_report
        generate_report(output_path, summary_path, ROOT / "reports" / "benchmark_report.md")


def main():
    parser = argparse.ArgumentParser(description="Run the public two-clocks practice benchmark on a T4.")
    parser.add_argument("--inputs", default="public-inputs.json")
    parser.add_argument("--output", default="results/practice.json")
    parser.add_argument("--workload", choices=["all", "burst", "pressure"], default="all")
    parser.add_argument("--variant", choices=["all", *VARIANTS], default="all")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--optimized-chunk-size", type=int, default=64)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    if args.optimized_chunk_size < 1:
        parser.error("--optimized-chunk-size must be >= 1")
    # The required full report run must use baseline -> optimized -> ablation ordering.
    if args.variant not in ("all", "baseline") and args.variant != "optimized":
        print("Note: correctness comparisons require a baseline trial from the same run.")
    run(args)


if __name__ == "__main__":
    main()
