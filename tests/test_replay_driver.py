from benchmark.driver import replay


class OneTokenPerStep:
    def __init__(self):
        self.remaining = {}
        self.received_keys = []

    def step(self, arrivals, emit):
        for request in arrivals:
            self.received_keys.append(set(request))
            self.remaining[request["request_id"]] = int(request["output_tokens"])
        for rid in list(self.remaining):
            emit(rid, 7)
            self.remaining[rid] -= 1
            if self.remaining[rid] == 0:
                del self.remaining[rid]


def test_pressure_trigger_releases_long_requests_relative_to_fourth_commit():
    fixture = [
        {"request_id": f"s{i}", "arrival_ms": 0, "prompt_ids": [1],
         "output_tokens": 4, "steady": True}
        for i in range(4)
    ] + [
        {"request_id": "p0", "arrival_ms": 0, "prompt_ids": [2],
         "output_tokens": 2, "steady": False},
        {"request_id": "p1", "arrival_ms": 1, "prompt_ids": [3],
         "output_tokens": 2, "steady": False},
    ]
    engine = OneTokenPerStep()
    steady = {f"s{i}" for i in range(4)}
    records, meta = replay(engine, fixture, "pressure", steady, deadline_seconds=2)
    assert meta["trigger_ms"] is not None
    assert records["p0"]["scheduled_arrival_ms"] == meta["trigger_ms"]
    assert records["p1"]["scheduled_arrival_ms"] == meta["trigger_ms"] + 1
    assert all("steady" not in keys for keys in engine.received_keys)
    assert all(len(records[f"s{i}"]["token_ids"]) == 4 for i in range(4))
