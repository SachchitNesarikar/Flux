"""Capped-decode policy: cap decodes per step, oldest streams first.

Prefill keeps the 128-token reference chunks, so every request sees the same
forward passes as the oracle. Only the order of work across requests changes.
Trade-off: active streams beyond the cap pause until an older one finishes.
"""
from policies.fifo import build_baseline

MAX_DECODES_PER_STEP = 4


def build_capped_decode(context, max_decodes: int = MAX_DECODES_PER_STEP,
                        last_token_logits_only: bool = False):
    engine = build_baseline(context)
    if max_decodes < 1:
        raise ValueError("max_decodes must be positive")
    engine.max_decodes_per_step = max_decodes
    engine.last_token_logits_only = last_token_logits_only
    return engine
