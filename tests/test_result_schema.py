import pytest

from benchmark.validate_results import validate_practice


def make_trial(ids):
    trial = {"peak_allocated_mib": 123.0}
    for rid in ids:
        trial[rid] = {"token_ids": [4, 5], "scheduled_arrival_ms": 0.0, "commit_ms": [1.0, 2.0]}
    return trial


def make_data():
    ids = ["r0"]
    variants = {name: {"trials": [make_trial(ids) for _ in range(3)]}
                for name in ("baseline", "optimized", "ablation")}
    return {
        "environment": {"gpu": "NVIDIA T4", "torch": "2.12.0+cu126",
                        "transformers": "5.15.1", "target_revision": "pinned"},
        "workloads": {"burst": variants, "pressure": variants},
    }


def test_valid_practice_shape():
    public = {"burst": [{"request_id": "r0", "output_tokens": 2}],
              "pressure": [{"request_id": "r0", "output_tokens": 2}]}
    validate_practice(make_data(), public)


def test_rejects_missing_variant():
    data = make_data()
    del data["workloads"]["burst"]["ablation"]
    with pytest.raises(ValueError):
        validate_practice(data)
