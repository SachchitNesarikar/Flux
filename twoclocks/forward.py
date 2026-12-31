"""Single-request Qwen2 forward with a preallocated KV buffer.

Runs the same tensor operations on the same shapes as the stock Transformers
forward, without its per-layer Python overhead, so logits are bit-identical.
`matches_stock` checks that claim on the live device.
"""
import torch
import torch.nn.functional as F

CHUNK = 128


class FastForward:
    def __init__(self, model, max_len=1024):
        cfg = model.config
        self.model, self.device = model, model.device
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.repeat = self.heads // self.kv_heads
        self.head_dim = model.model.layers[0].self_attn.head_dim
        self.eps = cfg.rms_norm_eps
        self.dtype = model.lm_head.weight.dtype
        self.embed = model.model.embed_tokens.weight
        self.final_norm = model.model.norm.weight
        self.lm_head = model.lm_head.weight
        self.layers = []
        for l in model.model.layers:
            a, m = l.self_attn, l.mlp
            self.layers.append((
                l.input_layernorm.weight,
                a.q_proj.weight, a.q_proj.bias, a.k_proj.weight, a.k_proj.bias,
                a.v_proj.weight, a.v_proj.bias, a.o_proj.weight,
                l.post_attention_layernorm.weight,
                m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight))
        with torch.inference_mode():
            pos = torch.arange(max_len, device=self.device)[None]
            cos, sin = model.model.rotary_emb(self.embed[:1, None], pos)
            self.cos, self.sin = cos[:, None], sin[:, None]
            self.causal = torch.ones(CHUNK, max_len, dtype=torch.bool, device=self.device)
            self.ids = torch.arange(self.lm_head.shape[0], device=self.device)

    def new_cache(self, length):
        return torch.empty(len(self.layers), 2, 1, self.kv_heads, length, self.head_dim,
                           dtype=self.dtype, device=self.device)

    def _norm(self, x, weight):
        h = x.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return weight * h.to(x.dtype)

    def _rotate(self, x, cos, sin):
        a, b = x.chunk(2, -1)
        return (x * cos) + (torch.cat((-b, a), -1) * sin)

    def masking(self, n, start):
        """The stock choice of (attn_mask, is_causal) for n tokens after start."""
        if n == 1 or start == 0:
            return None, n > 1
        return self.causal[:n, :start + n].tril(start)[None, None], False

    def attend(self, q, layer, end, mask, causal):
        keys, values = layer[0, :, :, :end], layer[1, :, :, :end]
        if mask is not None:        # stock repeats KV heads itself only when masked
            keys, values = self._repeat(keys), self._repeat(values)
        return F.scaled_dot_product_attention(q, keys, values, attn_mask=mask,
                                              is_causal=causal, enable_gqa=mask is None)

    def _repeat(self, x):
        n = x.shape[2]
        x = x[:, :, None].expand(1, self.kv_heads, self.repeat, n, self.head_dim)
        return x.reshape(1, self.heads, n, self.head_dim)

    def hidden(self, ids, kv, start):
        """ids: [1, n] on the device. Writes positions start..start+n of kv."""
        n = ids.shape[1]
        end = start + n
        x = F.embedding(ids, self.embed)
        cos, sin = self.cos[:, :, start:end], self.sin[:, :, start:end]
        mask, causal = self.masking(n, start)
        for i, (n1, qw, qb, kw, kb, vw, vb, ow, n2, gate, up, down) in enumerate(self.layers):
            h = self._norm(x, n1)
            q = F.linear(h, qw, qb).view(1, n, -1, self.head_dim).transpose(1, 2)
            k = F.linear(h, kw, kb).view(1, n, -1, self.head_dim).transpose(1, 2)
            v = F.linear(h, vw, vb).view(1, n, -1, self.head_dim).transpose(1, 2)
            q, k = self._rotate(q, cos, sin), self._rotate(k, cos, sin)
            layer = kv[i]
            layer[0, :, :, start:end] = k
            layer[1, :, :, start:end] = v
            h = self.attend(q, layer, end, mask, causal)
            h = h.transpose(1, 2).reshape(1, n, -1)
            x = x + F.linear(h, ow)
            h = self._norm(x, n2)
            x = x + F.linear(F.silu(F.linear(h, gate)) * F.linear(h, up), down)
        return x

    def logits(self, hidden):
        """Project every position, as the stock forward does, and keep the last."""
        return F.linear(self._norm(hidden, self.final_norm), self.lm_head)[0, -1]

    def decode(self, token, kv, position):
        return self.pick(self.logits(self.hidden(token, kv, position)))

    def prefill(self, ids, kv, start, final):
        hidden = self.hidden(ids, kv, start)
        return self.pick(self.logits(hidden)) if final else None

    def pick(self, row):
        """Lowest ID among the maxima, without a host sync. Shape [1, 1]."""
        return torch.where(row == row.max(), self.ids, self.ids.shape[0]).min().view(1, 1)


class StockForward(FastForward):
    """Fallback with the same interface that calls the Transformers model."""

    def hidden(self, ids, kv, start):
        from transformers import DynamicCache
        cache, end = DynamicCache(), start + ids.shape[1]
        if start:
            for i in range(len(self.layers)):
                cache.update(kv[i, 0, :, :, :start], kv[i, 1, :, :, :start], i)
        self._row = self.model(input_ids=ids, past_key_values=cache, use_cache=True).logits
        for i, layer in enumerate(cache.layers):
            kv[i, 0, :, :, start:end] = layer.keys[:, :, start:]
            kv[i, 1, :, :, start:end] = layer.values[:, :, start:]
        return None

    def logits(self, hidden):
        return self._row[0, -1]


@torch.inference_mode()
def matches_stock(fast, prompt_len=300, steps=6):
    """Bitwise comparison of logits and KV against the stock forward."""
    stock = StockForward(fast.model)
    vocab = min(fast.lm_head.shape[0], 150_000)
    prompt = [(7919 * i + 13) % vocab for i in range(prompt_len)]
    a, b = fast.new_cache(prompt_len + steps), fast.new_cache(prompt_len + steps)
    start = 0
    pieces = [prompt[i:i + CHUNK] for i in range(0, prompt_len, CHUNK)]
    ids = None
    for turn in range(len(pieces) + steps):
        if turn < len(pieces):
            ids = torch.tensor([pieces[turn]], device=fast.device)
        x = fast.logits(fast.hidden(ids, a, start))
        y = stock.logits(stock.hidden(ids, b, start))
        start += ids.shape[1]
        if not torch.equal(x, y) or not torch.equal(a[..., :start, :], b[..., :start, :]):
            return False
        ids = fast.pick(x)
    return True
