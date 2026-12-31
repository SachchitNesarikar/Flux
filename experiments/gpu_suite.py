"""Run the GPU experiments with one model load.
python -m experiments.gpu_suite [check batching final]
"""
import sys
import time

from experiments import batching_numerics, check_gpu, final_chunk_logits
from practice.common import load_context

PARTS = dict(check=check_gpu, batching=batching_numerics, final=final_chunk_logits)

if __name__ == "__main__":
    ctx = load_context()
    for name in sys.argv[1:] or PARTS:
        start = time.perf_counter()
        print(f"== {name}", flush=True)
        PARTS[name].main(ctx)
        print(f"({time.perf_counter() - start:.0f} s)", flush=True)
