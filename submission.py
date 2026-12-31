from __future__ import annotations

from typing import Literal

from policies.capped_decode import build_capped_decode


def make_engine(context, variant: Literal["optimized", "ablation"]):
    """Create a fresh judge engine.

    optimized: v0.2 capped decoding with last-token-only logits.
    ablation:  v0.2 capped decoding with full logits.
    """
    if variant == "optimized":
        return build_capped_decode(context, last_token_logits_only=True)
    if variant == "ablation":
        return build_capped_decode(context)
    raise ValueError(f"unsupported variant: {variant!r}")
