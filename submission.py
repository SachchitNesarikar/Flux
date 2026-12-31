from __future__ import annotations

from typing import Literal

from policies.capped_decode import build_capped_decode
from policies.fifo import build_baseline


def make_engine(context, variant: Literal["optimized", "ablation"]):
    """Create a fresh judge engine.

    optimized: at most 4 decodes per step, oldest first; 128-token prefill.
    ablation:  FIFO reference behavior (decode cap off).
    """
    if variant == "optimized":
        return build_capped_decode(context)
    if variant == "ablation":
        return build_baseline(context)
    raise ValueError(f"unsupported variant: {variant!r}")
