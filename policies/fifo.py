"""Reference FIFO policy constants."""

BASELINE_PREFILL_CHUNK_SIZE = 128


def build_baseline(context):
    from engine.inference import InferenceEngine
    return InferenceEngine(
        target=context.target,
        device=context.device,
        max_active=getattr(context, "max_active", 8),
        prefill_chunk_size=BASELINE_PREFILL_CHUNK_SIZE,
        eos_id=getattr(context, "eos_id", None),
    )
