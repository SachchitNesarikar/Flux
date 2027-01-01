# Architecture

FLUX is a research inference path for greedy Qwen2.5-1.5B decoding, with its
saved benchmark evidence tied to a single Tesla T4 and two public practice
workloads. It is not a general-purpose model serving interface.

## Package responsibilities

- `twoclocks/scheduler.py` contains pure-Python reference and two-clock work
  selection policies.
- `twoclocks/forward.py` implements Qwen2-shaped eager forward operations and
  a Transformers-backed stock fallback.
- `twoclocks/graphs.py` captures selected one-token and 128-token forward
  pieces in CUDA graphs and provides an eager comparison.
- `twoclocks/engine.py` admits requests, owns per-request KV buffers, reuses
  chunk-aligned prefixes, launches work, and commits tokens.
- `practice/` contains public workload loading, an oracle/baseline, replay, and
  the practice experiment runner.
- `kit/benchmark/` prepares public inputs and checks the T4 environment.

## Request lifecycle

```text
arrival → active slot → prefill chunks → decode launches → host commit → done
                         ↘ prefix copy when a matching chunk is cached
```

The engine fills an active slot when one is available. A request's prompt is
processed in chunks of up to 128 tokens. Once prefill produces the first token,
the policy selects subsequent forwards. A host token copy is committed in
launch order; the engine can keep a small number of launches in flight, bounded
by its configured `depth`.

`TwoClockPolicy` protects up to four oldest decoding streams and puts each in
the next cycle. Remaining work is budgeted using the configured quiet/busy
cycle costs and the code's measured T4 chunk-cost constant. Background work
prefers prefill; with requests queued, it can prefer the shortest remaining
prompt to free an active slot sooner. If no prefill is waiting, spare work goes
to other decoders. The reference policy schedules every decoder and at most one
oldest prefill per cycle. These are scheduling policies, not hard latency
guarantees.

`forward_for` first checks the custom eager forward against the stock
Transformers path on the active device. On CUDA, it then attempts graph setup
and checks replay against eager results. A failed comparison or graph setup
selects or retains the eager path. This is implemented fallback behavior, not
a guarantee that every model/version/device combination is supported.

`GraphForward` captures one-token and 128-token shapes. Each capture stores
operations around the layer attention calls; attention itself runs between
graph replays. Other prefill lengths use the eager custom forward. Capture
construction happens when the engine is initialized, outside the saved timed
replay path. CUDA graph setup and exactness still require a compatible device
and environment.

The `PrefixCache` is scoped to an engine replay. Entries are keyed by parent
prefix and chunk token IDs; matching KV slices are copied into the request
buffer. Only full 128-token chunks can be reused. Existing test coverage
compares output token IDs and includes selected forward/KV exactness checks.

## Scope and limitations

The forward path reads Qwen2 module fields directly and assumes compatible
Qwen2 tensor layout and stock-shaped operations. CUDA graph use requires CUDA
and compatible replay shapes. Saved measurements use greedy decoding and the
declared public practice workload; they do not establish behavior for other
models, GPUs, sampling modes, concurrency patterns, or private traces. Review
the source and run the relevant checks before making broader claims.
