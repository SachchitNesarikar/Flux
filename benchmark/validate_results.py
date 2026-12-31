from __future__ import annotations

import json
from pathlib import Path

REQUIRED_VARIANTS = {"baseline", "optimized", "ablation"}
REQUIRED_ENVIRONMENT = {"gpu", "torch", "transformers", "target_revision"}


def validate_practice(data: dict, public_inputs: dict | None = None) -> None:
    missing_env = REQUIRED_ENVIRONMENT - set(data.get("environment", {}))
    if missing_env:
        raise ValueError(f"environment missing fields: {sorted(missing_env)}")
    workloads = data.get("workloads", {})
    if set(workloads) != {"burst", "pressure"}:
        raise ValueError("workloads must contain exactly burst and pressure")
    for workload_name, workload in workloads.items():
        if set(workload) != REQUIRED_VARIANTS:
            raise ValueError(f"{workload_name}: expected variants {sorted(REQUIRED_VARIANTS)}")
        expected_ids = None
        expected_counts = {}
        if public_inputs is not None:
            expected_ids = {str(r["request_id"]) for r in public_inputs[workload_name]}
            expected_counts = {str(r["request_id"]): int(r["output_tokens"])
                               for r in public_inputs[workload_name]}
        for variant_name, variant in workload.items():
            trials = variant.get("trials")
            if not isinstance(trials, list) or len(trials) != 3:
                raise ValueError(f"{workload_name}/{variant_name}: expected exactly three trials")
            for trial_index, trial in enumerate(trials, 1):
                if "peak_allocated_mib" not in trial or float(trial["peak_allocated_mib"]) < 0:
                    raise ValueError(f"{workload_name}/{variant_name}/trial {trial_index}: invalid peak memory")
                request_ids = set(trial) - {"peak_allocated_mib"}
                if expected_ids is not None and request_ids != expected_ids:
                    raise ValueError(f"{workload_name}/{variant_name}/trial {trial_index}: request IDs mismatch")
                for rid in request_ids:
                    record = trial[rid]
                    required = {"token_ids", "scheduled_arrival_ms", "commit_ms"}
                    if not required.issubset(record):
                        raise ValueError(f"{rid}: missing raw record fields")
                    tokens, times = record["token_ids"], record["commit_ms"]
                    if not isinstance(tokens, list) or not all(isinstance(x, int) for x in tokens):
                        raise ValueError(f"{rid}: token_ids must be integer list")
                    if not isinstance(times, list) or len(times) != len(tokens):
                        raise ValueError(f"{rid}: commit_ms length must match token_ids")
                    if expected_counts and len(tokens) != expected_counts[rid]:
                        raise ValueError(f"{rid}: expected {expected_counts[rid]} tokens, got {len(tokens)}")
                    if not isinstance(record["scheduled_arrival_ms"], (int, float)):
                        raise ValueError(f"{rid}: scheduled_arrival_ms must be numeric")
                    if not all(isinstance(x, (int, float)) for x in times):
                        raise ValueError(f"{rid}: commit_ms must contain numeric timestamps")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Validate the participant-kit practice JSON structure.")
    parser.add_argument("--results", default="results/practice.json")
    parser.add_argument("--inputs", default="public-inputs.json")
    args = parser.parse_args()
    data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    validate_practice(data, inputs)
    print("practice.json structure and public request coverage are valid")


if __name__ == "__main__":
    main()
