"""Avoid projecting vocabulary logits for non-final prefill chunks."""

from engine.inference import InferenceEngine
from policies.capped_decode import MAX_DECODES_PER_STEP
from policies.fifo import BASELINE_PREFILL_CHUNK_SIZE


class SkipIntermediateLogitsEngine(InferenceEngine):
    def _prefill_forward(self, input_ids, past_key_values, cache_position, final):
        if final:
            return self._forward(input_ids, past_key_values, cache_position)

        import torch

        ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        positions = torch.arange(
            cache_position, cache_position + len(input_ids),
            dtype=torch.long, device=self.device,
        ).unsqueeze(0)
        with torch.inference_mode():
            outputs = self.target.model(
                input_ids=ids,
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=positions[0],
                position_ids=positions,
            )
        return None, outputs.past_key_values


def build_skip_intermediate_logits(context, max_decodes=MAX_DECODES_PER_STEP):
    engine = SkipIntermediateLogitsEngine(
        target=context.target,
        device=context.device,
        max_active=getattr(context, "max_active", 8),
        prefill_chunk_size=BASELINE_PREFILL_CHUNK_SIZE,
        eos_id=getattr(context, "eos_id", None),
        max_decodes_per_step=max_decodes,
    )
    engine.last_token_logits_only = True
    return engine
