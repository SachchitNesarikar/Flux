import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from policies.capped_decode import build_capped_decode
from policies.skip_intermediate_logits import build_skip_intermediate_logits
from policies.skip_intermediate_logits import SkipIntermediateLogitsEngine


class Positions:
    def unsqueeze(self, dim):
        return self

    def __getitem__(self, index):
        return self


def test_intermediate_prefill_uses_decoder_and_final_uses_full_model(monkeypatch):
    calls = []
    positions = Positions()
    torch = SimpleNamespace(
        tensor=lambda values, **kwargs: values,
        arange=lambda start, end, **kwargs: positions,
        long=object(),
        Tensor=type("Tensor", (), {}),
        inference_mode=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    cache = object()

    class Logits:
        def __getitem__(self, index):
            return [0, 1]

    class Target:
        def model(self, **kwargs):
            calls.append(("decoder", kwargs))
            return SimpleNamespace(past_key_values=cache)

        def __call__(self, **kwargs):
            calls.append(("full", kwargs))
            return SimpleNamespace(logits=Logits(), past_key_values=cache)

    engine = SkipIntermediateLogitsEngine(Target(), "cpu", prefill_chunk_size=2)
    engine.last_token_logits_only = True
    emitted = []
    engine.step([{"request_id": "a", "arrival_ms": 0, "prompt_ids": [1, 2, 3],
                  "output_tokens": 1}], lambda rid, tok: emitted.append((rid, tok)))
    assert emitted == []
    assert calls[0][0] == "decoder"
    assert calls[0][1]["past_key_values"] is None
    engine.step([], lambda rid, tok: emitted.append((rid, tok)))
    assert calls[1][0] == "full"
    assert calls[1][1]["past_key_values"] is cache
    assert calls[1][1]["logits_to_keep"] == 1
    assert emitted == [("a", 1)]


@pytest.mark.parametrize("prompt_length", [4, 8, 11])
def test_tiny_qwen_matches_v03_across_prefill_and_decode(prompt_length):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(7)
    target = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=32,
    )).eval()
    context = SimpleNamespace(target=target, device="cpu")
    optimized = build_skip_intermediate_logits(context)
    ablation = build_capped_decode(context, last_token_logits_only=True)
    optimized.prefill_chunk_size = ablation.prefill_chunk_size = 4
    prompt = [i % 32 for i in range(prompt_length)]
    optimized_cache = ablation_cache = None

    for start in range(0, prompt_length, 4):
        chunk = prompt[start:start + 4]
        final = start + len(chunk) == prompt_length
        actual, optimized_cache = optimized._prefill_forward(
            chunk, optimized_cache, start, final
        )
        expected, ablation_cache = ablation._forward(chunk, ablation_cache, start)
        assert optimized_cache.get_seq_length() == ablation_cache.get_seq_length()
        for actual_layer, expected_layer in zip(optimized_cache.layers, ablation_cache.layers):
            torch.testing.assert_close(actual_layer.keys, expected_layer.keys, rtol=0, atol=0)
            torch.testing.assert_close(actual_layer.values, expected_layer.values, rtol=0, atol=0)
        if final:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            assert actual is None

    request = {"request_id": "a", "arrival_ms": 0, "prompt_ids": prompt,
               "output_tokens": 4}
    outputs = []
    for engine in (optimized, ablation):
        emitted = []
        engine.step([request], lambda rid, tok: emitted.append((rid, tok)))
        while engine.has_pending_work():
            engine.step([], lambda rid, tok: emitted.append((rid, tok)))
        outputs.append(emitted)
    assert len(outputs[0]) == 4
    assert outputs[0] == outputs[1]
