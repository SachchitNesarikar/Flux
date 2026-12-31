"""Score the engine on random traces drawn from the official evaluation envelope.

One trial per trace, official formula, real baseline and oracle on this GPU.
python -m experiments.hidden_like --traces 3 --seed 1
"""
import argparse
import random

from practice.common import load_context, load_inputs
from practice.reference import BaselineEngine, oracle
from practice.replay import WARMUP, metrics, replay
from submission import make_engine


def make_trace(rng, texts, pressure, vocab=151_643):
    """Shared prefixes, near matches, repeats, random IDs and odd lengths."""
    shared = rng.choice(texts)

    def prompt(n):
        kind = rng.choice(["text", "shared", "near", "random"])
        if kind == "random":
            return [rng.randrange(vocab) for _ in range(n)]
        if kind == "text":
            t, at = rng.choice(texts), rng.randrange(0, 200)
            return (t[at:] + t)[:n]
        out = list(shared[:n])
        if kind == "near":
            out[rng.randrange(n)] = rng.randrange(vocab)
        return out

    length = lambda: rng.choice([rng.randint(1, 768), rng.randint(1, 768), 128, 256, 512, 768])
    count = rng.randint(5, 24) if pressure else rng.randint(1, 24)
    span = rng.choice([0, 300, 1500, 5000])
    trace = []
    for i in range(count):
        steady = pressure and i < 4
        n = rng.choice([64, 128, 256, rng.randint(1, 768)]) if steady else length()
        r = dict(request_id=f"q{i}", arrival_ms=0 if steady or i == 4 else rng.randint(0, span),
                 prompt_ids=prompt(n), output_tokens=rng.randint(12, 64) if steady else rng.randint(1, 64))
        if pressure:
            r["steady"] = steady
        trace.append(r)
    return trace


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    ctx, rng = load_context(), random.Random(a.seed)
    texts = [r["prompt_ids"] for r in load_inputs()["pressure"] if len(r["prompt_ids"]) == 768]
    for v in ("baseline", "optimized"):
        replay(BaselineEngine(ctx) if v == "baseline" else make_engine(ctx, v), WARMUP)
    for family in ("burst", "pressure"):
        pressure, total = family == "pressure", 0
        key = "p95_worst_gap_ms" if pressure else "p95_ttft_ms"
        for i in range(a.traces):
            trace = make_trace(rng, texts, pressure)
            expected = {r["request_id"]: oracle(ctx, r) for r in trace}
            base = metrics(replay(BaselineEngine(ctx), trace, pressure), trace, expected)
            engine = make_engine(ctx, "optimized")
            opt = metrics(replay(engine, trace, pressure), trace, expected)
            guards = opt["makespan_ms"] <= 1.25 * base["makespan_ms"] and (
                not pressure or opt["p95_ttft_ms"] <= 1.25 * base["p95_ttft_ms"])
            points = 20 * min(1, base[key] / (2 * opt[key])) if guards and opt["exact"] == 1 else 0
            total += points
            print(f"{family:8} n={len(trace):2} exact={opt['exact']:.3f} guards={'ok' if guards else 'FAIL'} "
                  f"{key} {base[key]:.0f} -> {opt[key]:.0f} makespan {base['makespan_ms']:.0f} -> "
                  f"{opt['makespan_ms']:.0f} reused={engine.counters['reused_chunks']} points={points:.1f}", flush=True)
        print(f"{family} average {total / a.traces:.2f} / 20", flush=True)


if __name__ == "__main__":
    main()
