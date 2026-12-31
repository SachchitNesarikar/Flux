"""CUDA-graph replay of the single-request forward.

An eager decode launches over a thousand small kernels from Python, which takes
longer than the GPU needs to run them. A graph records launches once and replays
them with one call. Shapes and kernels are unchanged, so results are too; `check`
compares them bit for bit with the eager forward.

A graph has fixed shapes, but attention grows with the KV length. So the forward
is cut at every attention call. The pieces between attention calls depend only on
the number of input tokens and are graphs. Attention runs eagerly on the stream's
own KV buffer. One set of pieces serves decode (1 token) and one serves full
prefill chunks (128 tokens). Shorter final chunks run eagerly.

Graphs hold no request state between forwards. They are built once per process,
before timing.
"""
import gc
import time

import torch
import torch.nn.functional as F

from .forward import CHUNK


class _Pieces:
    """Graphs for one input length n: piece i ends just before attention i."""

    def __init__(self, fast, n, pool, stream):
        self.fast, self.n = fast, n
        make = lambda *shape, dtype=fast.dtype: torch.zeros(*shape, dtype=dtype, device=fast.device)
        width = fast.embed.shape[1]
        self.ids = make(1, n, dtype=torch.long)
        self.cos, self.sin = make(1, 1, n, fast.head_dim), make(1, 1, n, fast.head_dim)
        self.x = make(1, n, width)                                  # residual stream
        self.q = make(1, fast.heads, n, fast.head_dim)
        self.kv = make(2, 1, fast.kv_heads, n, fast.head_dim)       # new keys and values
        self.attn = make(1, n, fast.heads * fast.head_dim)
        self.row = make(fast.lm_head.shape[0])
        self.token = make(1, 1, dtype=torch.long)
        count = len(fast.layers)
        for i in range(count + 1):                                  # warm library caches
            self._piece(i)
        torch.cuda.synchronize()
        self.graphs = []
        with torch.cuda.stream(stream):
            for i in range(count + 1):
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=pool)
                try:
                    self._piece(i)
                finally:
                    graph.capture_end()
                self.graphs.append(graph)

    def _piece(self, i):
        f, n = self.fast, self.n
        if i == 0:
            x = F.embedding(self.ids, f.embed)
        else:                                                       # finish layer i - 1
            ow, n2, gate, up, down = f.layers[i - 1][7:]
            x = self.x + F.linear(self.attn, ow)
            h = f._norm(x, n2)
            x = x + F.linear(F.silu(F.linear(h, gate)) * F.linear(h, up), down)
        if i == len(f.layers):
            row = f.logits(x)
            self.row.copy_(row)
            self.token.copy_(f.pick(row))
            return
        n1, qw, qb, kw, kb, vw, vb = f.layers[i][:7]                # start layer i
        h = f._norm(x, n1)
        split = lambda w, b: F.linear(h, w, b).view(1, n, -1, f.head_dim).transpose(1, 2)
        q, k, v = split(qw, qb), split(kw, kb), split(vw, vb)
        self.q.copy_(f._rotate(q, self.cos, self.sin))
        self.kv[0].copy_(f._rotate(k, self.cos, self.sin))
        self.kv[1].copy_(v)
        self.x.copy_(x)

    def run(self, ids, kv, start, final):
        f, end = self.fast, start + self.n
        self.ids.copy_(ids)
        self.cos.copy_(f.cos[:, :, start:end])
        self.sin.copy_(f.sin[:, :, start:end])
        mask, causal = f.masking(self.n, start)
        for i in range(len(f.layers)):
            self.graphs[i].replay()
            layer = kv[i]
            layer[:, :, :, start:end].copy_(self.kv)
            h = f.attend(self.q, layer, end, mask, causal)
            self.attn.copy_(h.transpose(1, 2).reshape(1, self.n, -1))
        if not final:       # the last MLP feeds only the logits, not the KV
            return None
        self.graphs[-1].replay()
        return self.token.clone()


class GraphForward:
    def __init__(self, fast):
        self.fast, self.device, self.new_cache = fast, fast.device, fast.new_cache
        start, enabled = time.perf_counter(), gc.isenabled()
        gc.disable()        # a collection during capture could free CUDA objects
        try:
            pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
            self.one = _Pieces(fast, 1, pool, stream)
            self.chunk = _Pieces(fast, CHUNK, pool, stream)
        finally:
            if enabled:
                gc.enable()
        torch.cuda.synchronize()
        self.build_s = time.perf_counter() - start

    def decode(self, token, kv, position):
        return self.one.run(token, kv, position, True)

    def prefill(self, ids, kv, start, final):
        n = ids.shape[1]
        if n == CHUNK:
            return self.chunk.run(ids, kv, start, final)
        if n == 1:
            return self.one.run(ids, kv, start, final)
        return self.fast.prefill(ids, kv, start, final)

    def check(self, decodes=64):
        """Replay against the eager forward: same logits, token and KV bits."""
        f, total = self.fast, 768 + decodes
        vocab = min(f.lm_head.shape[0], 150_000)
        a, b = self.new_cache(total), self.new_cache(total)
        ids = torch.tensor([[(7919 * i + 13) % vocab for i in range(total)]], device=self.device)

        def same(pieces, at, n):
            piece = ids[:, at:at + n]
            row = f.logits(f.hidden(piece, a, at))
            token = pieces.run(piece, b, at, True)
            return (torch.equal(row, pieces.row) and torch.equal(token, f.pick(row))
                    and torch.equal(a[..., at:at + n, :], b[..., at:at + n, :]))

        return (all(same(self.chunk, at, CHUNK) for at in range(0, 768, CHUNK))
                and all(same(self.one, p, 1) for p in (0, 1, 2, 63, 127, 128, 129, 300, 511))
                and all(same(self.one, p, 1) for p in range(768, total)))
