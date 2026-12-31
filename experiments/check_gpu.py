"""Check exactness and measure the cost of each forward on this GPU.
Run: python -m experiments.check_gpu
"""
import json
import time

import torch

from practice.common import ROOT, load_context
from practice.reference import ReferenceForward, _Stream, oracle
from twoclocks.engine import forward_for
from twoclocks.forward import FastForward


def median_ms(fn, n=15):
    times = []
    for _ in range(n + 3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return sorted(times[3:])[n // 2]


@torch.inference_mode()
def main(ctx=None):
    ctx = ctx or load_context()
    canary = json.loads((ROOT / "kit/public-oracle.json").read_text())
    print("gpu", torch.cuda.get_device_name(0))
    print("official canary matches:", oracle(ctx, canary["request"]) == canary["expected_token_ids"])
    print("forward in use:", type(forward_for(ctx.target)).__name__)
    fast = FastForward(ctx.target)

    def stock_chunk():
        s = _Stream(dict(request_id="x", prompt_ids=[21] * 129, output_tokens=1))
        ReferenceForward(ctx.target, ctx.device).logits(s)

    s = _Stream(dict(request_id="x", prompt_ids=[21] * 128, output_tokens=64))
    stock = ReferenceForward(ctx.target, ctx.device)
    stock.advance(s)
    kv = fast.new_cache(512)
    ids = torch.full((1, 128), 21, device=ctx.device)
    one = ids[:, :1]
    fast.hidden(ids, kv, 0)
    print(f"stock  chunk={median_ms(stock_chunk):.1f} ms decode={median_ms(lambda: stock.advance(s)):.1f} ms")
    decode = lambda: fast.pick(fast.logits(fast.hidden(one, kv, 128)))
    print(f"fast   chunk={median_ms(lambda: fast.hidden(ids, kv, 128)):.1f} ms decode={median_ms(decode):.1f} ms")
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        decode()
    launch = (time.perf_counter() - t) * 50
    torch.cuda.synchronize()
    print(f"fast decode back to back: host launch={launch:.1f} ms total={(time.perf_counter() - t) * 50:.1f} ms")


if __name__ == "__main__":
    main()
