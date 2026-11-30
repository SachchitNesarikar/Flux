from __future__ import annotations

import math
from statistics import median


def nearest_rank(values, percentile: float = 0.95):
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(float(x) for x in values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def request_metrics(records: dict, steady_ids: set[str] | None = None) -> dict:
    ttfts = []
    makespan_candidates = []
    worst_gaps = []
    for request_id, record in records.items():
        commits = record["commit_ms"]
        arrival = record["scheduled_arrival_ms"]
        if commits:
            ttfts.append(commits[0] - arrival)
            makespan_candidates.extend(commits)
        if steady_ids is not None and request_id in steady_ids:
            if len(commits) >= 2:
                worst_gaps.append(max(b - a for a, b in zip(commits, commits[1:])))
            else:
                worst_gaps.append(0.0)
    result = {
        "p95_ttft_ms": nearest_rank(ttfts),
        "makespan_ms": (max(makespan_candidates) - min(r["scheduled_arrival_ms"] for r in records.values())) if records else 0.0,
        "mean_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else 0.0,
    }
    if steady_ids is not None:
        result["p95_worst_gap_ms"] = nearest_rank(worst_gaps)
    return result


def median_metric(trial_metrics: list[dict], key: str) -> float:
    return float(median(item[key] for item in trial_metrics))
