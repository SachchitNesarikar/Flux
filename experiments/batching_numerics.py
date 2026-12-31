"""Does batching decode requests change FP16 greedy tokens?

Feeds the oracle's own tokens to (a) the oracle forward and (b) a batched
forward over equal-length prompts, then compares the logits at each position.
Run: python -m experiments.batching_numerics
"""
import copy

import torch
from transformers import DynamicCache

from practice.common import load_context, load_inputs
from practice.reference import ReferenceForward, _Stream


def main(ctx=None):
    ctx = ctx or load_context()
    data = load_inputs()
    forward = ReferenceForward(ctx.target, ctx.device)
    positions = flips = ties = near = 0
    worst = 0.0
    everything = data["burst"] + data["pressure"]
    for length in sorted({len(r["prompt_ids"]) for r in everything}):
        group = [r for r in everything if len(r["prompt_ids"]) == length][:8]
        steps = min(r["output_tokens"] for r in group)
        streams, rows, prefill = [], [], []
        for r in group:
            s = _Stream(r)
            while forward.advance(s) is None:
                pass
            prefill.append(copy.deepcopy(s.cache))
            mine = []
            for _ in range(steps - 1):
                row = forward.logits(s)
                s.tokens.append(int((row == row.max()).nonzero()[0, 0]))
                mine.append(row.float().cpu())
            streams.append(s)
            rows.append(mine)
        cache = DynamicCache()
        for i in range(len(prefill[0].layers)):
            cache.update(torch.cat([c.layers[i].keys for c in prefill]),
                         torch.cat([c.layers[i].values for c in prefill]), i)
        with torch.inference_mode():
            for t in range(steps - 1):
                ids = torch.tensor([[s.tokens[t]] for s in streams], device=ctx.device)
                out = ctx.target(input_ids=ids, past_key_values=cache, use_cache=True)
                for b, row in enumerate(out.logits[:, -1].float().cpu()):
                    ref = rows[b][t]
                    top = ref.topk(2).values
                    margin = float(top[0] - top[1])
                    positions += 1
                    ties += margin == 0
                    near += margin < 0.1
                    worst = max(worst, float((row - ref).abs().max()))
                    flips += int((row == row.max()).nonzero()[0, 0]) != streams[b].tokens[t + 1]
    print(f"device={torch.cuda.get_device_name(0)} positions={positions} "
          f"batched_flips={flips} exact_ties={ties} margin_below_0.1={near} "
          f"max_logit_change={worst:.4f}")


if __name__ == "__main__":
    main()
