"""The serving engine: admission, prefix reuse, launch and commit."""
from collections import deque

import torch

from .forward import CHUNK, FastForward, StockForward, matches_stock
from .graphs import GraphForward
from .scheduler import ReferencePolicy, TwoClockPolicy

_FORWARDS = {}  # weight views, tables and compiled graphs; no request state


@torch.inference_mode()
def forward_for(model, graphs=True):
    """The fastest forward that is bit-identical to the stock one on this device."""
    key = (id(model), graphs)
    if key not in _FORWARDS:
        forward = FastForward(model)
        if not matches_stock(forward):
            forward = StockForward(model)
        elif graphs and model.device.type == "cuda":
            try:
                graphed = GraphForward(forward)
                if graphed.check():
                    forward = graphed
                else:
                    print("CUDA graphs disabled: replay is not bit-identical")
            except RuntimeError as error:       # e.g. too little memory: stay eager
                print("CUDA graphs disabled:", error)
        _FORWARDS[key] = forward
    return _FORWARDS[key]


class Stream:
    __slots__ = ("id", "prompt", "budget", "admitted", "kv", "filled", "launched",
                 "emitted", "last", "last_launch", "key")

    def __init__(self, request, admitted):
        self.id = request["request_id"]
        self.prompt = request["prompt_ids"]
        self.budget = request["output_tokens"]
        self.admitted = admitted
        self.kv = None
        self.filled = 0        # prompt positions already in kv
        self.launched = 0      # output tokens whose forward has been launched
        self.emitted = 0
        self.last = None       # newest token, still on the GPU
        self.last_launch = 0
        self.key = None        # prefix-cache key of the filled chunks

    @property
    def prefill_left(self):
        return -(-(len(self.prompt) - self.filled) // CHUNK)

    @property
    def tokens_left(self):
        return self.budget - self.launched


class PrefixCache:
    """Chunk-aligned prefix reuse within one replay.

    An entry maps (parent entry, chunk token IDs) to the KV buffer that already
    holds that chunk. The oracle would compute the same chunk from the same
    state with the same shapes, so a copy is bit-identical to recomputing it.
    """

    def __init__(self, limit_bytes):
        self.limit, self.bytes = limit_bytes, 0
        self.entries, self.buffers = {}, set()

    def get(self, parent, chunk):
        return self.entries.get((parent, chunk))

    def put(self, parent, chunk, kv, token):
        key = (parent, chunk)
        if key in self.entries:
            number, donor, known = self.entries[key]
            if known is None and token is not None:     # was an inner chunk until now
                self.entries[key] = (number, donor, token)
            return number
        if id(kv) not in self.buffers:
            if self.bytes + kv.nbytes > self.limit:
                return None
            self.buffers.add(id(kv))
            self.bytes += kv.nbytes
        self.entries[key] = (len(self.entries) + 1, kv, token)
        return self.entries[key][0]


class TwoClocksEngine:
    def __init__(self, context, policy=None, prefix_cache=True, depth=2, graphs=True):
        self.forward = forward_for(context.target, graphs)
        self.device = context.device
        self.max_active = context.max_active
        self.policy = policy or TwoClockPolicy()
        self.depth = depth          # launched forwards the host may run ahead by
        self.queue, self.active = deque(), []
        self.inflight = deque()     # (event, stream or None, host token)
        self.admissions = self.clock = 0
        free = torch.cuda.mem_get_info()[0] if self.device == "cuda" else 2**32
        self.prefix = PrefixCache(free // 4) if prefix_cache else None
        self.counters = dict(prefill_chunks=0, decodes=0, reused_chunks=0, host_waits=0)
        self.trace = []             # (clock, kind, request id) per launch

    @torch.inference_mode()
    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(Stream(self.queue.popleft(), self.admissions))
            self.admissions += 1
        stream = self.policy.choose(self.active, len(self.queue))
        if stream is not None:
            self.clock += 1
            if stream.prefill_left:
                self._prefill(stream)
            else:
                self._decode(stream)
        self._commit(emit, wait_all=stream is None)

    def _prefill(self, s):
        if s.kv is None:
            s.kv = self.forward.new_cache(len(s.prompt) + s.budget)
        while s.prefill_left:
            chunk = tuple(s.prompt[s.filled:s.filled + CHUNK])
            end = s.filled + len(chunk)
            hit = self.prefix.get(s.key, chunk) if self.prefix and (s.filled == 0 or s.key) else None
            if hit is None:
                break
            parent = s.key
            s.key, donor, token = hit
            s.kv[..., s.filled:end, :].copy_(donor[..., s.filled:end, :])
            s.filled = end
            self.counters["reused_chunks"] += 1
            self.trace.append((self.clock, "reuse", s.id))
            if not s.prefill_left:
                if token is None:   # stored as an inner chunk: rerun it for its logits
                    s.filled -= len(chunk)
                    s.key = parent
                    break
                self._launch_token(s, token)
                return
        ids = torch.tensor([chunk])
        if self.device == "cuda":       # a pageable copy would block until the GPU is idle
            ids = ids.pin_memory().to(self.device, non_blocking=True)
        token = self.forward.prefill(ids, s.kv, s.filled, end == len(s.prompt))
        s.filled = end
        self.counters["prefill_chunks"] += 1
        self.trace.append((self.clock, "prefill", s.id))
        if self.prefix is not None and (end <= CHUNK or s.key):
            s.key = self.prefix.put(s.key, chunk, s.kv, token)
        if token is not None:
            self._launch_token(s, token)
        else:
            self._track(None, None)

    def _decode(self, s):
        position = len(s.prompt) + s.launched - 1
        token = self.forward.decode(s.last, s.kv, position)
        self.counters["decodes"] += 1
        self.trace.append((self.clock, "decode", s.id))
        self._launch_token(s, token)

    def _launch_token(self, s, token):
        """The next forward reads the token on the GPU, so the host never blocks
        between forwards. The copy to the host is what gets committed."""
        s.last = token
        s.launched += 1
        s.last_launch = self.clock
        self._track(s, token.to("cpu", non_blocking=True))

    def _track(self, stream, host):
        event = None
        if self.device == "cuda":
            event = torch.cuda.Event()
            event.record()
        self.inflight.append((event, stream, host))

    def _commit(self, emit, wait_all):
        while self.inflight:
            event, s, host = self.inflight[0]
            if event is not None and not event.query():
                if len(self.inflight) < self.depth and not wait_all:
                    return
                self.counters["host_waits"] += 1
                event.synchronize()
            self.inflight.popleft()
            if s is None:
                continue
            emit(s.id, int(host))
            s.emitted += 1
            if s.emitted == s.budget:
                self.active.remove(s)


def make(context, variant):
    if variant == "optimized":
        return TwoClocksEngine(context)
    if variant == "ablation":       # same forward and cache, baseline order
        return TwoClocksEngine(context, policy=ReferencePolicy())
    raise ValueError(f"unknown variant: {variant}")
