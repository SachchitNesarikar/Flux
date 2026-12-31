"""Practice replay driver and the metrics from the scoring rules."""
import math
import time

WARMUP = [
    dict(request_id="w0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
    dict(request_id="w1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3),
]
LIMIT_MS = 90_000
MAX_COMMITS_PER_STEP = 8


def replay(engine, fixture, pressure=False):
    """Run one replay. In a pressure trace, non-steady offsets count from the
    first fourth-token commit of any steady stream."""
    steady = {r["request_id"] for r in fixture if r.get("steady")} if pressure else set()
    order = {r["request_id"]: i for i, r in enumerate(fixture)}
    budget = {r["request_id"]: r["output_tokens"] for r in fixture}
    pending = [dict(r) for r in fixture if not pressure or r["request_id"] in steady]
    held = [dict(r) for r in fixture if pressure and r["request_id"] not in steady]
    pending.sort(key=lambda r: (r["arrival_ms"], order[r["request_id"]]))
    records, live, per_step = {}, set(), {}
    start = time.perf_counter()
    now = lambda: (time.perf_counter() - start) * 1000

    def emit(rid, token):
        t = now()
        if type(rid) is not str or type(token) is not int:
            raise TypeError("emit needs (str, int)")
        if rid not in live:
            raise RuntimeError(f"commit for a request that is not live: {rid}")
        per_step[rid] = per_step.get(rid, 0) + 1
        if per_step[rid] > MAX_COMMITS_PER_STEP:
            raise RuntimeError("more than eight commits for one request in a step")
        rec = records[rid]
        rec["token_ids"].append(token)
        rec["commit_ms"].append(t)
        if len(rec["token_ids"]) == budget[rid]:
            live.discard(rid)
        if held and rid in steady and len(rec["token_ids"]) == 4:
            for r in held:
                r["arrival_ms"] += t
            pending.extend(held)
            pending.sort(key=lambda r: (r["arrival_ms"], order[r["request_id"]]))
            held.clear()

    while pending or live:
        t = now()
        if t > LIMIT_MS:
            raise TimeoutError("90 s replay limit")
        due = []
        while pending and pending[0]["arrival_ms"] <= t:
            r = pending.pop(0)
            r.pop("steady", None)
            due.append(r)
            live.add(r["request_id"])
            records[r["request_id"]] = dict(scheduled_arrival_ms=r["arrival_ms"],
                                            token_ids=[], commit_ms=[])
        if not due and not live:
            time.sleep(max(0.0, (pending[0]["arrival_ms"] - now()) / 1000))
            continue
        per_step.clear()
        engine.step(due, emit)
    return records


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def metrics(records, fixture, expected):
    ttft = [r["commit_ms"][0] - r["scheduled_arrival_ms"] for r in records.values()]
    out = dict(
        exact=sum(records[k]["token_ids"] == expected[k] for k in expected) / len(expected),
        p95_ttft_ms=p95(ttft),
        makespan_ms=max(r["commit_ms"][-1] for r in records.values())
        - min(r["scheduled_arrival_ms"] for r in records.values()),
    )
    steady = [r["request_id"] for r in fixture if r.get("steady")]
    if steady:
        out["p95_worst_gap_ms"] = p95([
            max(b - a for a, b in zip(records[k]["commit_ms"], records[k]["commit_ms"][1:]))
            for k in steady])
    return out
