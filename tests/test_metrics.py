import pytest

from benchmark.metrics import nearest_rank, request_metrics


def test_nearest_rank_p95_is_max_for_12_values():
    assert nearest_rank(list(range(1, 13)), 0.95) == 12


def test_nearest_rank_p95_is_max_for_four_values():
    assert nearest_rank([10, 20, 30, 40], 0.95) == 40


def test_empty_percentile_rejected():
    with pytest.raises(ValueError):
        nearest_rank([])


def test_pressure_metrics_use_only_designated_steady_gaps():
    records = {
        "s0": {"scheduled_arrival_ms": 0, "commit_ms": [1, 3, 8]},
        "s1": {"scheduled_arrival_ms": 0, "commit_ms": [2, 5, 7]},
        "p0": {"scheduled_arrival_ms": 10, "commit_ms": [30, 500]},
    }
    result = request_metrics(records, {"s0", "s1"})
    assert result["p95_worst_gap_ms"] == 5
