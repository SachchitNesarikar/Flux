from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestState:
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int
    prompt_cursor: int = 0
    generated: list[int] = field(default_factory=list)
    past_key_values: Any = None
    cache_length: int = 0
    phase: str = "prefill"
    completed: bool = False

    @classmethod
    def from_request(cls, request: dict) -> "RequestState":
        prompt = [int(x) for x in request["prompt_ids"]]
        budget = int(request["output_tokens"])
        if not prompt:
            raise ValueError("prompt_ids must be non-empty")
        if len(prompt) > 768:
            raise ValueError("prompt_ids cannot exceed 768 tokens")
        if not 1 <= budget <= 64:
            raise ValueError("output_tokens must be in [1, 64]")
        return cls(
            request_id=str(request["request_id"]),
            arrival_ms=float(request["arrival_ms"]),
            prompt_ids=prompt,
            output_tokens=budget,
        )
