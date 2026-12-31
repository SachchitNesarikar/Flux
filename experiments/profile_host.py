"""Where does the time in one fast decode go? python -m experiments.profile_host"""
import time

import torch

from practice.common import load_context
from twoclocks.forward import FastForward


@torch.inference_mode()
def main(ctx=None):
    x = torch.ones(8, device="cuda")
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(2000):
        x + 1
    print(f"small op launch, before model load: {(time.perf_counter() - t) * 500:.1f} us", flush=True)
    ctx = ctx or load_context()
    print(f"allocated={torch.cuda.memory_allocated() >> 20} MiB free={torch.cuda.mem_get_info()[0] >> 20} MiB")
    t = time.perf_counter()
    for _ in range(2000):
        x + 1
    print(f"small op launch, after model load:  {(time.perf_counter() - t) * 500:.1f} us")
    fast = FastForward(ctx.target)
    kv, one = fast.new_cache(512), torch.full((1, 1), 21, device="cuda")
    fast.hidden(one.expand(1, 128).contiguous(), kv, 0)
    decode = lambda: fast.pick(fast.logits(fast.hidden(one, kv, 128)))
    for i in range(12):
        t = time.perf_counter()
        decode()
        a = time.perf_counter()
        torch.cuda.synchronize()
        print(f"decode {i}: launch={(a - t) * 1000:.1f} ms total={(time.perf_counter() - t) * 1000:.1f} ms", flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as p:
        decode()
        torch.cuda.synchronize()
    print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=40))


if __name__ == "__main__":
    main()
