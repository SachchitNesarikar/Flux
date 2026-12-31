"""Target-only reference: the FIFO baseline engine and the run-alone oracle.

Both use the stock Transformers forward, one request per forward, with
128-token prefill chunks, exactly as the participant brief describes.
"""
from collections import deque

import torch
from transformers import DynamicCache

CHUNK = 128


class _Stream:
    def __init__(self, request):
        self.id = request["request_id"]
        self.prompt = request["prompt_ids"]
        self.budget = request["output_tokens"]
        self.cache = DynamicCache()
        self.filled = 0
        self.tokens = []

    @property
    def decoding(self):
        return self.filled == len(self.prompt)


class ReferenceForward:
    """One stock forward for one request. Returns the committed token, if any."""

    def __init__(self, model, device, logits_to_keep=0):
        self.model, self.device, self.logits_to_keep = model, device, logits_to_keep

    @torch.inference_mode()
    def logits(self, stream):
        if stream.decoding:
            ids = stream.tokens[-1:]
        else:
            ids = stream.prompt[stream.filled:stream.filled + CHUNK]
            stream.filled += len(ids)
        out = self.model(input_ids=torch.tensor([ids], device=self.device),
                         past_key_values=stream.cache, use_cache=True,
                         logits_to_keep=self.logits_to_keep)
        return out.logits[0, -1]

    def advance(self, stream):
        row = self.logits(stream)
        if not stream.decoding:
            return None
        # torch.argmax does not document tie order, so take the lowest ID explicitly.
        token = int((row == row.max()).nonzero()[0, 0])
        stream.tokens.append(token)
        return token


class BaselineEngine:
    """FIFO up to max_active; one token per decoder, then one prefill chunk."""

    def __init__(self, context):
        self.forward = ReferenceForward(context.target, context.device)
        self.max_active = context.max_active
        self.queue, self.active = deque(), []

    def step(self, arrivals, emit):
        self.queue.extend(_Stream(r) for r in arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(self.queue.popleft())
        prefill = next((s for s in self.active if not s.decoding), None)
        for s in [s for s in self.active if s.decoding]:
            emit(s.id, self.forward.advance(s))
        if prefill is not None:
            token = self.forward.advance(prefill)
            if token is not None:
                emit(prefill.id, token)
        self.active = [s for s in self.active if len(s.tokens) < s.budget]


def oracle(context, request):
    forward, s = ReferenceForward(context.target, context.device), _Stream(request)
    while len(s.tokens) < s.budget:
        forward.advance(s)
    return s.tokens
