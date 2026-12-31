from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def fmt(value):
    return f"{value:.3f}"


def generate_report(raw_path: str | Path, summary_path: str | Path, output_path: str | Path):
    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    lines = [
        "# Public benchmark report",
        "",
        "> Automatically generated from measured run artifacts. Do not hand-edit metric values.",
        "> The report is valid only for the environment and commit recorded alongside the results.",
        "",
        "## Environment",
        "",
    ]
    for key in ("gpu", "torch", "transformers", "target_revision"):
        lines.append(f"- **{key}:** `{raw['environment'].get(key, 'NOT RECORDED')}`")
    lines += ["", "## Results", ""]

    for workload, variants in summary["workloads"].items():
        lines += [f"### {workload.title()}", ""]
        headers = ["Variant", "Minimum exact-request fraction", "Median p95 TTFT (ms)", "Median makespan (ms)", "Median peak allocated (MiB)"]
        if workload == "pressure":
            headers.insert(3, "Median p95 worst gap (ms)")
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["---"] * len(headers)) + "|")
        for variant, payload in variants.items():
            trials = payload["trials"]
            exact = min(t["exact_request_fraction"] for t in trials)
            ttft = median(t["p95_ttft_ms"] for t in trials)
            makespan = median(t["makespan_ms"] for t in trials)
            peak = median(t["peak_allocated_mib"] for t in trials)
            row = [variant, f"{exact:.3f}", fmt(ttft), fmt(makespan), fmt(peak)]
            if workload == "pressure":
                row.insert(3, fmt(median(t["p95_worst_gap_ms"] for t in trials)))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines += [
        "## Interpretation notes",
        "",
        "- Correctness is checked against an independent per-request target-only oracle using 128-token prefill chunks.",
        "- The optimized variant skips the vocabulary projection for non-final prefill chunks. The optimized decode cap can be overridden on the command line.",
        "- The ablation uses capped decoding and projects the last position on every chunk; the baseline is uncapped FIFO.",
        "- All variants use 128-token prefill chunks.",
        "- Exact-request fraction is reported as the worst (minimum) trial fraction, matching the evaluation rule.",
        "- A latency improvement is not a correctness pass unless every optimized trial is fully exact.",
        "- This report does not infer causality beyond the measured comparison. Add a timestamped scheduler trace and discuss regressions in the team's hand-authored final report.",
        "",
        "## Raw artifacts",
        "",
        f"- Raw practice JSON: `{Path(raw_path).as_posix()}`",
        f"- Trial summary: `{Path(summary_path).as_posix()}`",
        "",
    ]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    return Path(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="results/practice.json")
    parser.add_argument("--summary", default="results/processed/trial_summary.json")
    parser.add_argument("--out", default="reports/benchmark_report.md")
    args = parser.parse_args()
    generate_report(args.raw, args.summary, args.out)
    print(f"Generated {args.out}")


if __name__ == "__main__":
    main()
