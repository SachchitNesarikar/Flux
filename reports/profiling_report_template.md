# GPU and inference profiling notes

> Fill this file only with measurements collected on the required T4. Do not infer GPU utilization or kernel time from request-level latency.

## Environment

- GPU model:
- PyTorch / CUDA:
- Transformers:
- Target revision:
- Git commit:

## Instrumentation

Record the measurement source, sampling interval, synchronization behavior, and overhead for every metric. CUDA event timings and host commit timestamps measure different intervals; explain which one is used.

## Observations

| Measurement | Baseline | Chunked FIFO | Notes |
|---|---:|---:|---|
| Peak allocated GPU MiB | Pending | Pending | From `torch.cuda.max_memory_allocated()` |
| GPU utilization | Not collected | Not collected | Optional DCGM observation |
| Prefill forward count | Pending | Pending | Internal engine counter |
| Decode forward count | Pending | Pending | Internal engine counter |
| Mean prefill forward duration | Pending | Pending | CUDA events, if collected |
| Mean decode forward duration | Pending | Pending | CUDA events, if collected |

## Interpretation

Describe only measured observations. Separate measured facts from hypotheses about why they occurred.
