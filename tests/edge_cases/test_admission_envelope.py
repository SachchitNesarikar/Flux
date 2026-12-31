import pytest

from engine.inference import InferenceEngine


class DeterministicEngine(InferenceEngine):
    def __init__(self, max_active=8):
        super().__init__(target=None, device="cpu", max_active=max_active,
                         prefill_chunk_size=1)
        self.max_seen_active = 0

    def _forward(self, input_ids, past_key_values, cache_position):
        return [0.0, 1.0], (past_key_values or 0) + len(input_ids)

    def _admit(self):
        super()._admit()
        self.max_seen_active = max(self.max_seen_active, len(self.active))


def make_request(i):
    return {
        "request_id": f"r{i:02d}",
        "arrival_ms": 0.0,
        "prompt_ids": [i + 1],
        "output_tokens": 1,
    }


def test_engine_never_admits_more_than_eight_and_drains_24_fifo():
    engine = DeterministicEngine(max_active=8)
    emitted = []
    requests = [make_request(i) for i in range(24)]

    engine.step(requests, lambda rid, token: emitted.append(rid))
    while engine.has_pending_work():
        engine.step([], lambda rid, token: emitted.append(rid))

    assert engine.max_seen_active <= 8
    assert emitted == [f"r{i:02d}" for i in range(24)]
    assert engine.completed_count() == 24


@pytest.mark.parametrize("max_active", [0, 9, 100])
def test_rejects_active_limits_outside_official_bound(max_active):
    with pytest.raises(ValueError, match="max_active"):
        DeterministicEngine(max_active=max_active)
