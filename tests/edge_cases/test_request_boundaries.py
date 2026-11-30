import pytest

from engine.request import RequestState


def request(prompt, budget=1):
    return {
        "request_id": "r",
        "arrival_ms": 0.0,
        "prompt_ids": prompt,
        "output_tokens": budget,
    }


@pytest.mark.parametrize("prompt_length", [1, 767, 768])
def test_valid_prompt_length_boundaries(prompt_length):
    state = RequestState.from_request(request([17] * prompt_length))
    assert len(state.prompt_ids) == prompt_length


@pytest.mark.parametrize("prompt_length", [0, 769])
def test_invalid_prompt_length_boundaries(prompt_length):
    with pytest.raises(ValueError):
        RequestState.from_request(request([17] * prompt_length))


@pytest.mark.parametrize("budget", [1, 64])
def test_valid_output_budget_boundaries(budget):
    state = RequestState.from_request(request([17], budget))
    assert state.output_tokens == budget


@pytest.mark.parametrize("budget", [0, 65])
def test_invalid_output_budget_boundaries(budget):
    with pytest.raises(ValueError):
        RequestState.from_request(request([17], budget))
