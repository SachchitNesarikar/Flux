"""CPU tests on a tiny random Qwen2, plus the kit's synthetic canary.
Run: python -m pytest tests -q
"""
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from practice.reference import BaselineEngine, oracle
from practice.replay import replay
from submission import make_engine
from twoclocks.engine import forward_for
from twoclocks.forward import FastForward, matches_stock
from twoclocks.scheduler import ReferencePolicy, TwoClockPolicy


@pytest.fixture(scope="module")
def ctx():
    torch.manual_seed(0)
    torch.set_num_threads(2)     # small tensors: more threads only add overhead
    cfg = Qwen2Config(vocab_size=97, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = Qwen2ForCausalLM(cfg).eval()
    return SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)


def req(i, prompt, out, at=0, **kw):
    return dict(request_id=f"r{i}", arrival_ms=at, prompt_ids=prompt, output_tokens=out, **kw)


_oracle = {}


def expected(ctx, r):
    key = (tuple(r["prompt_ids"]), r["output_tokens"])
    if key not in _oracle:
        _oracle[key] = oracle(ctx, r)
    return _oracle[key]


def check(ctx, fixture, variant="optimized", pressure=False):
    engine = make_engine(ctx, variant)
    active = []
    step = engine.step

    def spy(arrivals, emit):
        step(arrivals, emit)
        active.append(len(engine.active))
    engine.step = spy
    got = replay(engine, fixture, pressure)
    assert max(active) <= 8
    for r in fixture:
        assert got[r["request_id"]]["token_ids"] == expected(ctx, r), r["request_id"]
    return engine


def test_fast_forward_is_bitwise_stock(ctx):
    assert matches_stock(FastForward(ctx.target))
    assert type(forward_for(ctx.target)) is FastForward


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
def test_random_traces(ctx, variant):
    rng = random.Random(1)
    for _ in range(4):
        fixture = [req(i, [rng.randrange(97) for _ in range(rng.choice([1, 2, 127, 128, 129, 300, 768]))],
                       rng.choice([1, 2, 13, 64]), rng.randrange(0, 200))
                   for i in range(rng.randrange(1, 25))]
        check(ctx, fixture, variant)


def test_prefix_reuse(ctx):
    base = [(5 * i + 3) % 97 for i in range(768)]
    near = base[:200] + [1] + base[201:]
    prompts = [base, base, base[:128], base[:256], base[:300], base[:128], near,
               base[:128] * 2, base[:128] * 3, base[:256] + base[128:256] + [4], base[:127], base]
    engine = check(ctx, [req(i, p, 5) for i, p in enumerate(prompts)])
    assert engine.counters["reused_chunks"] > 0
    for seed in range(6):      # the entry order decides which reuse path runs
        random.Random(seed).shuffle(prompts)
        check(ctx, [req(i, p, 3) for i, p in enumerate(prompts)])


def test_pressure_trace(ctx):
    rng = random.Random(3)
    mk = lambda n: [rng.randrange(97) for _ in range(n)]
    fixture = [req(i, mk(128), 48, steady=True) for i in range(4)]
    fixture += [req(4 + i, mk(768), 16, at) for i, at in enumerate([0, 0, 40, 40])]
    check(ctx, fixture, pressure=True)
    assert all(v["token_ids"] == expected(ctx, r) for r, v in
               zip(fixture, replay(BaselineEngine(ctx), fixture, True).values()))


def test_state_is_fresh(ctx):
    a, b = make_engine(ctx, "optimized"), make_engine(ctx, "optimized")
    assert a.prefix is not b.prefix and not b.prefix.entries


def test_canary_ties_and_eos():
    data = json.loads((Path(__file__).parents[1] / "kit/adapter-canary.json").read_text())
    pick = lambda row: int(FastForward.pick(SimpleNamespace(ids=torch.arange(len(row))),
                                            torch.tensor(row)))
    assert [pick(r) for r in data["next_token_logits"]] == data["expected_token_ids"]


class Fake:
    def __init__(self, n, chunks, tokens):
        self.admitted, self.prefill_left, self.tokens_left, self.last_launch = n, chunks, tokens, 0


@pytest.mark.parametrize("policy", [TwoClockPolicy, ReferencePolicy])
def test_policy_finishes_everything(policy):
    policy, streams = policy(), [Fake(i, i % 4, 1 + i) for i in range(8)]
    for t in range(500):
        s = policy.choose(streams, 0)
        if s is None:
            break
        if s.prefill_left:
            s.prefill_left -= 1
            s.tokens_left -= s.prefill_left == 0
        else:
            s.tokens_left -= 1
        s.last_launch = t
    assert all(s.tokens_left == 0 and s.prefill_left == 0 for s in streams)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.gpu
def test_graph_replay_on_gpu():
    from twoclocks.graphs import GraphForward
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = Qwen2ForCausalLM(cfg).to("cuda", torch.float16).eval()
    gpu = SimpleNamespace(target=model, device="cuda", eos_id=0, max_active=8)
    forward = forward_for(model)
    assert type(forward) is GraphForward
    rng = random.Random(2)
    base = [rng.randrange(97) for _ in range(768)]
    lengths = [1, 2, 127, 128, 129, 256, 300, 640, 768]
    _oracle.clear()
    for variant in ("optimized", "ablation"):
        fixture = [req(i, base[:rng.choice(lengths)] if i % 2 else
                       [rng.randrange(97) for _ in range(rng.choice(lengths))],
                       rng.choice([1, 2, 13, 40]), rng.randrange(0, 100)) for i in range(16)]
        engine = check(gpu, fixture, variant)
        assert engine.counters["reused_chunks"] > 0
    _oracle.clear()
