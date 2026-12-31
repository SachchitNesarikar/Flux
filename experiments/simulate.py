"""Score scheduling policies on random traces inside the official envelope.

Uses the real policy classes with a fixed cost per forward (milliseconds).
Prefix reuse is not modelled. The numbers rank policies; they are not results.
python -m experiments.simulate --base 40 35 --fast 26.5 19.2
"""
import argparse
import random
from concurrent.futures import ProcessPoolExecutor

from practice.replay import p95
from twoclocks.scheduler import ReferencePolicy, TwoClockPolicy


class S:
    def __init__(self, r, n):
        self.r, self.admitted, self.last_launch = r, n, 0
        self.prefill_left, self.tokens_left = -(-r["p"] // 128), r["out"]
        self.commits = []


def run(policy, trace, pressure, chunk_ms, decode_ms):
    wait = sorted((r for r in trace if not pressure or r["steady"]), key=lambda r: r["at"])
    held = [r for r in trace if pressure and not r["steady"]]
    t, n, queue, active, done = 0.0, 0, [], [], []
    at = {id(r): r["at"] for r in wait}
    while wait or queue or active:
        while wait and at[id(wait[0])] <= t:
            queue.append(wait.pop(0))
        while queue and len(active) < 8:
            active.append(S(queue.pop(0), n))
            n += 1
        s = policy.choose(active, len(queue))
        if s is None:
            t = max(t, at[id(wait[0])])
            continue
        prefill = s.prefill_left > 0
        t += chunk_ms if prefill else decode_ms
        s.last_launch = t
        if prefill:
            s.prefill_left -= 1
        if s.prefill_left == 0:
            s.tokens_left -= 1
            s.commits.append(t)
            if held and s.r["steady"] and len(s.commits) == 4:
                for r in held:
                    at[id(r)] = t + r["at"]
                wait = sorted(wait + held, key=lambda r: at[id(r)])
                held = []
            if s.tokens_left == 0:
                active.remove(s)
                done.append(s)
    ttft = p95([s.commits[0] - at[id(s.r)] for s in done])
    gap = p95([max(b - a for a, b in zip(s.commits, s.commits[1:]))
               for s in done if s.r["steady"]]) if pressure else None
    return ttft, gap, max(s.commits[-1] for s in done) - min(at.values())


def random_trace(rng, pressure):
    n = rng.randint(5, 24) if pressure else rng.randint(1, 24)
    span = rng.choice([0, 200, 1000, 5000])
    trace = [dict(p=rng.choice([rng.randint(1, 768), 128, 512, 768]), out=rng.randint(1, 64),
                  at=rng.randint(0, span), steady=False) for _ in range(n)]
    if pressure:
        for r in trace[:4]:
            r.update(steady=True, at=0, out=rng.randint(12, 64), p=rng.choice([64, 128, 256, rng.randint(1, 768)]))
        trace[4]["at"] = 0
    return trace


def score(policy, pressure, base, fast, count):
    rng, points, guard = random.Random(7), [], 0
    for _ in range(count):
        trace = random_trace(rng, pressure)
        b = run(ReferencePolicy(), trace, pressure, *base)
        o = run(policy(), trace, pressure, *fast)
        ok = o[2] <= 1.25 * b[2] and (not pressure or o[0] <= 1.25 * b[0])
        guard += not ok
        k = 1 if pressure else 0
        points.append(ok * 20 * min(1, b[k] / (2 * o[k])))
    return sum(points) / count, guard


def evaluate(job):
    setting, base, fast, count = job
    policy = ReferencePolicy if setting is None else lambda: TwoClockPolicy(*setting)
    name = "reference order" if setting is None else "protected=%d quiet=%.1f busy=%.1f crowd=%d" % setting
    x, gx = score(policy, False, base, fast, count)
    y, gy = score(policy, True, base, fast, count)
    return (f"{name:42} burst={x:5.2f} pressure={y:5.2f} total={x + y:5.2f} "
            f"guard_fails={gx}+{gy}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs=2, type=float, default=[40, 35], help="chunk, decode ms")
    ap.add_argument("--fast", nargs=2, type=float, default=[26.5, 19.2], help="chunk, decode ms")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--protected", nargs="+", type=int, default=[4])
    ap.add_argument("--quiet", nargs="+", type=float, default=[5.5])
    ap.add_argument("--busy", nargs="+", type=float, default=[5.5, 6.9])
    ap.add_argument("--crowd", nargs="+", type=int, default=[7])
    a = ap.parse_args()
    names = [None] + [(p, q, b, c) for p in a.protected for q in a.quiet for b in a.busy
                      for c in a.crowd if b > q or c == a.crowd[0]]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for line in pool.map(evaluate, [(n, a.base, a.fast, a.count) for n in names]):
            print(line, flush=True)
