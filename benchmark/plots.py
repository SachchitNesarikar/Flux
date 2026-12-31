from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Plot medians from the measured trial summary.")
    parser.add_argument("--summary", default="results/processed/trial_summary.json")
    parser.add_argument("--out-dir", default="results/plots")
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = ["p95_ttft_ms", "makespan_ms", "peak_allocated_mib"]
    for workload, variants in summary["workloads"].items():
        for metric in metrics + (["p95_worst_gap_ms"] if workload == "pressure" else []):
            labels, values = [], []
            for variant, payload in variants.items():
                vals = [trial[metric] for trial in payload["trials"]]
                labels.append(variant)
                values.append(sorted(vals)[len(vals) // 2])
            fig, ax = plt.subplots()
            ax.bar(labels, values)
            ax.set_title(f"{workload}: median {metric}")
            ax.set_ylabel(metric)
            fig.tight_layout()
            fig.savefig(out / f"{workload}_{metric}.png", dpi=160)
            plt.close(fig)
    print(f"Plots written to {out}")


if __name__ == "__main__":
    main()
