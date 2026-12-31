import pytest

from benchmark.validate_results import validate_practice


def _valid_payload():
    env = {"gpu": "NVIDIA T4", "torch": "2.12.0+cu126",
           "transformers": "5.15.1", "target_revision": "pinned"}
    workloads = {}
    inputs = {}
    for workload in ("burst", "pressure"):
        requests = [{"request_id": f"{workload}-r0", "output_tokens": 2}]
        inputs[workload] = requests
        variants = {}
        for variant in ("baseline", "optimized", "ablation"):
            variants[variant] = {"trials": [
                {"peak_allocated_mib": 100.0,
                 f"{workload}-r0": {"token_ids": [1, 2],
                                    "scheduled_arrival_ms": 0.0,
                                    "commit_ms": [1.0, 2.0]}}
                for _ in range(3)
            ]}
        workloads[workload] = variants
    return {"environment": env, "workloads": workloads}, inputs


def test_valid_practice_schema_and_request_coverage():
    payload, inputs = _valid_payload()
    validate_practice(payload, inputs)


def test_validator_rejects_missing_trial():
    payload, inputs = _valid_payload()
    payload["workloads"]["burst"]["optimized"]["trials"].pop()
    with pytest.raises(ValueError, match="three trials"):
        validate_practice(payload, inputs)


def test_validator_rejects_missing_request_record():
    payload, inputs = _valid_payload()
    payload["workloads"]["pressure"]["baseline"]["trials"][0].pop("pressure-r0")
    with pytest.raises(ValueError, match="request IDs mismatch"):
        validate_practice(payload, inputs)
