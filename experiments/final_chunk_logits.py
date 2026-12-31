"""Does the first token depend on projecting the whole final chunk or only its
last position? The brief does not say which one the judge's oracle does.
Run: python -m experiments.final_chunk_logits
"""
import random

import torch

from practice.common import load_context, load_inputs
from practice.reference import ReferenceForward, _Stream


@torch.inference_mode()
def main(ctx=None, count=150):
    ctx, rng = ctx or load_context(), random.Random(5)
    text = [r["prompt_ids"] for r in load_inputs()["pressure"] if len(r["prompt_ids"]) == 768]
    model, forward = ctx.target, ReferenceForward(ctx.target, ctx.device)
    lowest = lambda row: int((row == row.max()).nonzero()[0, 0])
    changed_logits = changed_token = 0
    for _ in range(count):
        n, source = rng.randint(2, 256), rng.choice(text)
        at = rng.randint(0, 768 - n)
        s = _Stream(dict(request_id="x", prompt_ids=source[at:at + n], output_tokens=1))
        hidden = []
        hook = model.model.norm.register_forward_hook(lambda m, i, o: hidden.append(o))
        while not s.decoding:
            row = forward.logits(s)
        hook.remove()
        last = model.lm_head(hidden[-1][:, -1:])[0, -1]
        changed_logits += not torch.equal(row, last)
        changed_token += lowest(row) != lowest(last)
    print(f"device={torch.cuda.get_device_name(0)} prompts={count} "
          f"logits_differ={changed_logits} first_token_differs={changed_token}")


if __name__ == "__main__":
    main()
