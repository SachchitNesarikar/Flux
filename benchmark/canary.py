"""Pure-Python synthetic adapter canary; no model or GPU required."""
from __future__ import annotations

import json
from pathlib import Path


def greedy_argmax_lowest(values) -> int:
    if not values:
        raise ValueError("logit row cannot be empty")
    best_i, best_v = 0, values[0]
    for i, value in enumerate(values[1:], 1):
        if value > best_v:
            best_i, best_v = i, value
    return best_i


def run_canary(path: str | Path) -> list[int]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tokens = [greedy_argmax_lowest(row) for row in data["next_token_logits"]]
    if tokens != data["expected_token_ids"]:
        raise AssertionError(f"canary mismatch: got {tokens}, expected {data['expected_token_ids']}")
    return tokens
