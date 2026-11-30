from benchmark.driver import replay


class TwoSteadyFakeEngine:
    """Emits the fourth token for two steady streams in the same step."""

    def __init__(self):
        self.calls = 0
        self.delayed_arrival = None
        self.first_fourth_commit = None

    def step(self, arrivals, emit):
        self.calls += 1
        if self.calls == 1:
            for rid in ("s0", "s1"):
                for token in range(3):
                    emit(rid, token)
        elif self.calls == 2:
            emit("s0", 3)
            emit("s1", 3)
        else:
            delayed = [r for r in arrivals if r["request_id"] == "p0"]
            if delayed:
                self.delayed_arrival = delayed[0]["arrival_ms"]
                emit("p0", 9)


def test_pressure_trigger_latches_first_fourth_token_timestamp():
    engine = TwoSteadyFakeEngine()
    requests = [
        {"request_id": "s0", "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 4, "steady": True},
        {"request_id": "s1", "arrival_ms": 0, "prompt_ids": [2], "output_tokens": 4, "steady": True},
        {"request_id": "p0", "arrival_ms": 0, "prompt_ids": [3], "output_tokens": 1},
    ]
    records, meta = replay(engine, requests, "pressure", {"s0", "s1"})
    first_stream_fourth = records["s0"]["commit_ms"][3]
    assert meta["trigger_ms"] == first_stream_fourth
    assert engine.delayed_arrival == first_stream_fourth
    assert len(records["p0"]["token_ids"]) == 1
