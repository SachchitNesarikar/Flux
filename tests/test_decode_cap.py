from engine.inference import InferenceEngine


class HistoryEngine(InferenceEngine):
    """Records each request's forward inputs, keyed by its first prompt token."""

    def __init__(self, cap):
        super().__init__(target=None, device="cpu", prefill_chunk_size=2,
                         max_decodes_per_step=cap)
        self.history = {}

    def _forward(self, input_ids, past_key_values, cache_position):
        key = past_key_values if past_key_values is not None else input_ids[0]
        self.history.setdefault(key, []).append(tuple(input_ids))
        return [0.0, 1.0], key


def drain(cap):
    engine = HistoryEngine(cap)
    order = []
    engine.step([{"request_id": str(i), "arrival_ms": 0, "prompt_ids": [10 + i] * 3,
                  "output_tokens": 4} for i in range(8)],
                lambda rid, tok: order.append(rid))
    while engine.has_pending_work():
        before = len(order)
        engine.step([], lambda rid, tok: order.append(rid))
        if cap:
            assert len(order) - before <= cap + 1  # decodes plus one first token
    return engine.history, order


def test_cap_reorders_work_without_changing_any_request_forwards():
    capped_history, capped_order = drain(4)
    full_history, full_order = drain(None)
    assert capped_history == full_history
    assert sorted(capped_order) == sorted(full_order)
