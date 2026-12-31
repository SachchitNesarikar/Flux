from engine.inference import InferenceEngine


class FakeEngine(InferenceEngine):
    def __init__(self, chunk=2, max_active=2):
        super().__init__(target=None, device="cpu", max_active=max_active,
                         prefill_chunk_size=chunk)
        self.calls = []

    def _forward(self, input_ids, past_key_values, cache_position):
        self.calls.append((list(input_ids), cache_position, past_key_values))
        # Deterministic constant logits; token 1 wins.
        return [0.0, 2.0, 1.0], (past_key_values or 0) + len(input_ids)


def test_prefill_is_chunked_and_first_token_comes_from_final_chunk():
    engine = FakeEngine(chunk=2)
    output = []
    req = {"request_id": "a", "arrival_ms": 0, "prompt_ids": [10, 11, 12], "output_tokens": 2}
    engine.step([req], lambda rid, tok: output.append((rid, tok)))
    assert output == []
    engine.step([], lambda rid, tok: output.append((rid, tok)))
    assert output == [("a", 1)]
    assert engine.calls[0][0] == [10, 11]
    assert engine.calls[1][0] == [12]
    assert engine.calls[1][1] == 2
    engine.step([], lambda rid, tok: output.append((rid, tok)))
    assert output == [("a", 1), ("a", 1)]
    assert engine.calls[2][0] == [1]
    assert engine.calls[2][1] == 3


def test_decode_runs_before_one_prefill_chunk_each_step():
    engine = FakeEngine(chunk=1, max_active=2)
    out = []
    emit = lambda rid, tok: out.append((rid, tok))
    engine.step([
        {"request_id": "a", "arrival_ms": 0, "prompt_ids": [10], "output_tokens": 3},
        {"request_id": "b", "arrival_ms": 0, "prompt_ids": [20, 21], "output_tokens": 2},
    ], emit)
    # a's prompt completes and emits its first token; b gets no prefill yet.
    assert out == [("a", 1)]
    engine.calls.clear()
    engine.step([], emit)
    # Existing decode for a is executed before b's first prefill chunk.
    assert engine.calls[0][0] == [1]
    assert engine.calls[1][0] == [20]


def test_eos_does_not_end_output_budget():
    class EosEngine(FakeEngine):
        def _forward(self, input_ids, past_key_values, cache_position):
            return [0.0, 0.0, 5.0], past_key_values
    engine = EosEngine(chunk=8)
    out = []
    engine.step([{"request_id": "e", "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 3}],
                lambda rid, tok: out.append(tok))
    engine.step([], lambda rid, tok: out.append(tok))
    engine.step([], lambda rid, tok: out.append(tok))
    assert out == [2, 2, 2]


def test_more_than_max_active_is_queued_fifo():
    engine = FakeEngine(chunk=1, max_active=1)
    out = []
    requests = [
        {"request_id": rid, "arrival_ms": 0, "prompt_ids": [i], "output_tokens": 1}
        for i, rid in enumerate(("a", "b", "c"), start=1)
    ]
    engine.step(requests, lambda rid, tok: out.append(rid))
    assert out == ["a"]
    engine.step([], lambda rid, tok: out.append(rid))
    assert out == ["a", "b"]
    engine.step([], lambda rid, tok: out.append(rid))
    assert out == ["a", "b", "c"]


def test_oracle_runs_requests_independently(monkeypatch):
    from benchmark.oracle import generate_oracle

    def fake_forward(self, input_ids, past_key_values, cache_position):
        # Predict token 7 at every position and preserve a simple cache length.
        return [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0], (past_key_values or 0) + len(input_ids)

    monkeypatch.setattr(InferenceEngine, "_forward", fake_forward)
    requests = [
        {"request_id": "x", "arrival_ms": 0, "prompt_ids": [1, 2, 3], "output_tokens": 2},
        {"request_id": "y", "arrival_ms": 0, "prompt_ids": [4], "output_tokens": 1},
    ]
    assert generate_oracle(None, "cpu", requests) == {"x": [7, 7], "y": [7]}
