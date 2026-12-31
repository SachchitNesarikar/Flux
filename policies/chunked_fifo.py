"""Fixed-size chunked FIFO policy.

This first experimental variant changes only the prefill chunk size from the
128-token reference to 64 tokens. Admission and decode ordering remain FIFO.
"""

OPTIMIZED_PREFILL_CHUNK_SIZE = 64


def build_chunked_fifo(context, chunk_size: int = OPTIMIZED_PREFILL_CHUNK_SIZE):
    from engine.inference import InferenceEngine
    return InferenceEngine(
        target=context.target,
        device=context.device,
        max_active=getattr(context, "max_active", 8),
        prefill_chunk_size=chunk_size,
        eos_id=getattr(context, "eos_id", None),
    )
