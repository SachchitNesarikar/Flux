from __future__ import annotations

import time
from typing import Callable


class ReplayTimeout(TimeoutError):
    pass


def replay(engine, requests: list[dict], workload: str, steady_ids: set[str],
           deadline_seconds: float = 90.0) -> tuple[dict, dict]:
    """Replay a public workload and timestamp host-ready commits.

    Pressure requests marked non-steady are withheld until the first fourth
    token commit by any steady stream. Their fixture offsets are then relative
    to that trigger. The engine never receives the `steady` label.
    """
    started = time.perf_counter()
    request_by_id = {str(r["request_id"]): r for r in requests}
    completed_tokens: dict[str, list[int]] = {rid: [] for rid in request_by_id}
    records: dict[str, dict] = {}
    scheduled: dict[str, float] = {}
    arrived: set[str] = set()
    trigger_ms: float | None = None

    if workload == "pressure":
        initial = [r for r in requests if str(r["request_id"]) in steady_ids]
        held = [r for r in requests if str(r["request_id"]) not in steady_ids]
        events: list[tuple[float, int, dict]] = []
        for i, req in enumerate(initial):
            events.append((float(req["arrival_ms"]), i, req))
    else:
        held = []
        events = [(float(r["arrival_ms"]), i, r) for i, r in enumerate(requests)]

    events.sort(key=lambda x: (x[0], x[1]))
    event_cursor = 0

    def elapsed_ms() -> float:
        return (time.perf_counter() - started) * 1000.0

    def emit(request_id: str, token_id: int):
        rid = str(request_id)
        stamp = elapsed_ms()
        completed_tokens[rid].append(int(token_id))
        if rid not in records:
            records[rid] = {
                "token_ids": [],
                "scheduled_arrival_ms": float(scheduled[rid]),
                "commit_ms": [],
            }
        records[rid]["token_ids"].append(int(token_id))
        records[rid]["commit_ms"].append(stamp)
        if workload == "pressure" and trigger_ms is None and nonlocal_trigger[0] is None and rid in steady_ids and len(completed_tokens[rid]) == 4:
            # The first fourth-token callback across steady streams is the trigger.
            nonlocal_trigger[0] = stamp

    nonlocal_trigger = [None]
    total_expected = sum(int(r["output_tokens"]) for r in requests)

    while True:
        now = elapsed_ms()
        if now > deadline_seconds * 1000:
            raise ReplayTimeout(f"replay exceeded {deadline_seconds:.1f}s")

        if workload == "pressure" and trigger_ms is None and nonlocal_trigger[0] is not None:
            trigger_ms = float(nonlocal_trigger[0])
            base_index = len(events)
            for j, req in enumerate(held):
                absolute = trigger_ms + float(req["arrival_ms"])
                events.append((absolute, base_index + j, req))
            events.sort(key=lambda x: (x[0], x[1]))
            # Preserve already-consumed events while sorting newly released ones.
            consumed_ids = set(arrived)
            events = [e for e in events if str(e[2]["request_id"]) not in consumed_ids]
            event_cursor = 0

        due = []
        while event_cursor < len(events) and events[event_cursor][0] <= now:
            event_time, _, req = events[event_cursor]
            event_cursor += 1
            rid = str(req["request_id"])
            if rid in arrived:
                continue
            arrived.add(rid)
            scheduled[rid] = float(event_time)
            # Strip fixture-only metadata before passing request to the engine.
            due.append({
                "request_id": rid,
                "arrival_ms": float(event_time),
                "prompt_ids": list(req["prompt_ids"]),
                "output_tokens": int(req["output_tokens"]),
            })

        done = sum(len(v) for v in completed_tokens.values())
        if done == total_expected:
            break

        unfinished_arrived = any(
            rid in arrived and len(completed_tokens[rid]) < int(request_by_id[rid]["output_tokens"])
            for rid in request_by_id
        )
        if not unfinished_arrived and not due and event_cursor < len(events):
            wait_ms = max(0.0, events[event_cursor][0] - elapsed_ms())
            if wait_ms > 0:
                time.sleep(wait_ms / 1000.0)
            continue
        if not unfinished_arrived and not due and event_cursor >= len(events):
            # In pressure, this indicates the trigger was never reached.
            raise RuntimeError("replay has no runnable requests and no future arrivals")

        engine.step(due, emit)

    # Include requests that completed without a callback only as a hard failure.
    if len(records) != len(requests):
        missing = sorted(set(request_by_id) - set(records))
        raise RuntimeError(f"requests produced no commits: {missing}")
    return records, {
        "elapsed_ms": elapsed_ms(),
        "trigger_ms": trigger_ms,
        "request_count": len(requests),
    }
