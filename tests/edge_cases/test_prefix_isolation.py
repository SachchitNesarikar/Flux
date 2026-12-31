from engine.inference import InferenceEngine


class CacheRecordingEngine(InferenceEngine):
    def __init__(self):
        super().__init__(target=None, device="cpu", max_active=8,
                         prefill_chunk_size=2)
        self.cache_inputs = []

    def _forward(self, input_ids, past_key_values, cache_position):
        self.cache_inputs.append((tuple(input_ids), past_key_values, cache_position))
        # Model each request's KV state as its own immutable token history.
        history = tuple(past_key_values or ()) + tuple(input_ids)
        return [0.0, 1.0], history


def test_identical_and_partially_matching_prompts_keep_independent_caches():
    engine = CacheRecordingEngine()
    emitted = []
    requests = [
        {"request_id": "same-a", "arrival_ms": 0, "prompt_ids": [1, 2, 3, 4], "output_tokens": 2},
        {"request_id": "same-b", "arrival_ms": 0, "prompt_ids": [1, 2, 3, 4], "output_tokens": 2},
        {"request_id": "near", "arrival_ms": 0, "prompt_ids": [1, 2, 3, 9], "output_tokens": 2},
    ]

    engine.step(requests, lambda rid, token: emitted.append((rid, token)))
    while engine.has_pending_work():
        engine.step([], lambda rid, token: emitted.append((rid, token)))

    assert {rid for rid, _ in emitted} == {"same-a", "same-b", "near"}
    # Each request's first forward starts from an empty cache; no prefix-derived
    # KV state is reused across request IDs by this baseline implementation.
    first_forwards = [entry for entry in engine.cache_inputs if entry[2] == 0]
    assert len(first_forwards) == 3
    assert all(cache is None for _, cache, _ in first_forwards)
