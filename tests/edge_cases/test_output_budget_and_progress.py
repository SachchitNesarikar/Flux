from engine.inference import InferenceEngine


class DeterministicEngine(InferenceEngine):
    def __init__(self):
        super().__init__(target=None, device="cpu", max_active=8,
                         prefill_chunk_size=768)
        self.forward_calls = 0

    def _forward(self, input_ids, past_key_values, cache_position):
        self.forward_calls += 1
        return [0.0, 1.0], (past_key_values or 0) + len(input_ids)


def test_empty_arrival_steps_continue_existing_request_to_64_tokens():
    engine = DeterministicEngine()
    emitted = []
    request = {
        "request_id": "long-output",
        "arrival_ms": 0.0,
        "prompt_ids": [1],
        "output_tokens": 64,
    }

    engine.step([request], lambda rid, token: emitted.append(token))
    while engine.has_pending_work():
        engine.step([], lambda rid, token: emitted.append(token))

    assert emitted == [1] * 64
    assert engine.completed_count() == 1
    assert engine.forward_calls == 64
