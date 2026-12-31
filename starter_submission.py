from __future__ import annotations

from typing import Literal

from policies.chunked_fifo import build_chunked_fifo
from policies.fifo import build_baseline


def make_engine(context, variant: Literal["optimized", "ablation"]):
    """Create a fresh judge engine.

    optimized: 64-token chunked FIFO prefill.
    ablation:   128-token FIFO reference behavior (chunk-size optimization off).
    """
    if variant == "optimized":
        return build_chunked_fifo(context, chunk_size=64)
    if variant == "ablation":
        return build_baseline(context)
    raise ValueError(f"unsupported variant: {variant!r}")
