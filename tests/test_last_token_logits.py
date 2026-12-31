import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from engine.inference import InferenceEngine


class Positions:
    def unsqueeze(self, dim):
        assert dim == 0
        return self

    def __getitem__(self, index):
        assert index == 0
        return self


class Logits:
    def __getitem__(self, index):
        assert index == (0, -1)
        return [0.0, 1.0]


@pytest.mark.parametrize("optimized", [False, True])
def test_forward_selects_last_position_without_changing_cache_inputs(monkeypatch, optimized):
    positions = Positions()
    fake_torch = SimpleNamespace(
        tensor=lambda values, **kwargs: values,
        arange=lambda start, end, **kwargs: positions,
        long=object(),
        inference_mode=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    calls = []
    cache = object()

    def target(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(logits=Logits(), past_key_values=cache)

    engine = InferenceEngine(target=target, device="cpu")
    engine.last_token_logits_only = optimized
    logits, returned_cache = engine._forward([7, 8], cache, 3)

    assert logits == [0.0, 1.0]
    assert returned_cache is cache
    assert calls[0]["input_ids"] == [[7, 8]]
    assert calls[0]["past_key_values"] is cache
    assert calls[0]["cache_position"] is positions
    assert calls[0]["position_ids"] is positions
    assert calls[0]["use_cache"] is True
    assert calls[0].get("logits_to_keep") == (1 if optimized else None)
