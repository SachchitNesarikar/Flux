"""Bitwise check, memory and cost of CUDA-graph replay on the real model.
Run: python -m experiments.graph_check
"""
import time

import torch

from experiments.check_gpu import median_ms
from practice.common import load_context
from twoclocks.forward import FastForward, matches_stock
from twoclocks.graphs import GraphForward


@torch.inference_mode()
def main(ctx=None):
    ctx = ctx or load_context()
    fast = FastForward(ctx.target)
    print("eager forward is bit-identical to stock:", matches_stock(fast), flush=True)
    free = torch.cuda.mem_get_info()[0]
    g = GraphForward(fast)
    used = (free - torch.cuda.mem_get_info()[0]) / 2**20
    print(f"graphs: {len(g.one.graphs) + len(g.chunk.graphs)}, built in {g.build_s:.1f} s, "
          f"{used:.0f} MiB of device memory", flush=True)
    print("graph replay is bit-identical to eager:", g.check(), flush=True)
    kv = g.new_cache(832)
    kv.zero_()
    one, ids = torch.full((1, 1), 21, device="cuda"), torch.full((1, 128), 21, device="cuda")
    print(f"eager decode={median_ms(lambda: fast.decode(one, kv, 300)):.1f} ms "
          f"chunk={median_ms(lambda: fast.prefill(ids, kv, 256, False)):.1f} ms")
    print(f"graph decode={median_ms(lambda: g.decode(one, kv, 300)):.1f} ms "
          f"chunk={median_ms(lambda: g.prefill(ids, kv, 256, False)):.1f} ms "
          f"final chunk={median_ms(lambda: g.prefill(ids, kv, 256, True)):.1f} ms", flush=True)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        g.decode(one, kv, 300)
    launch = (time.perf_counter() - t) * 50
    torch.cuda.synchronize()
    print(f"graph decode back to back: host launch={launch:.1f} ms total={(time.perf_counter() - t) * 50:.1f} ms")


if __name__ == "__main__":
    main()
