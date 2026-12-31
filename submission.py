from __future__ import annotations

from typing import Literal

from policies.capped_decode import build_capped_decode
from policies.skip_intermediate_logits import build_skip_intermediate_logits


def make_engine(context, variant: Literal["optimized", "ablation"]):
    """Create a fresh judge engine.

    optimized: skips the vocabulary projection on intermediate prefill chunks.
    ablation:  capped decoding with final-position-only logits.
    """
    if variant == "optimized":
        return build_skip_intermediate_logits(context)
    if variant == "ablation":
        return build_capped_decode(context, last_token_logits_only=True)
    raise ValueError(f"unsupported variant: {variant!r}")
