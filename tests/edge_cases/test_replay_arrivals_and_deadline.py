import pytest

import benchmark.driver as driver
from benchmark.driver import ReplayTimeout, replay


class ImmediateEngine:
    def __init__(self):
        self.batches = []

    def step(self, arrivals, emit):
        self.batches.append([r["request_id"] for r in arrivals])
        for request in arrivals:
            emit(request["request_id"], 7)


def test_simultaneous_and_irregular_arrivals_are_delivered_in_time_order():
    requests = [
        {"request_id": "a", "arrival_ms": 0.0, "prompt_ids": [1], "output_tokens": 1},
        {"request_id": "b", "arrival_ms": 0.0, "prompt_ids": [2], "output_tokens": 1},
        {"request_id": "c", "arrival_ms": 1.25, "prompt_ids": [3], "output_tokens": 1},
        {"request_id": "d", "arrival_ms": 4.5, "prompt_ids": [4], "output_tokens": 1},
    ]
    engine = ImmediateEngine()
    records, _ = replay(engine, requests, "burst", set())

    assert engine.batches[0] == ["a", "b"]
    assert [records[rid]["scheduled_arrival_ms"] for rid in ("a", "b", "c", "d")] == [0.0, 0.0, 1.25, 4.5]


def test_replay_raises_when_90_second_deadline_is_exceeded(monkeypatch):
    clock = {"seconds": 0.0}
    monkeypatch.setattr(driver.time, "perf_counter", lambda: clock["seconds"])

    class SlowEngine:
        def step(self, arrivals, emit):
            clock["seconds"] += 90.1

    request = {"request_id": "slow", "arrival_ms": 0.0, "prompt_ids": [1], "output_tokens": 1}
    with pytest.raises(ReplayTimeout):
        replay(SlowEngine(), [request], "burst", set(), deadline_seconds=90.0)
