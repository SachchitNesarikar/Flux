#!/usr/bin/env bash
set -euo pipefail
python -m benchmark.report --raw results/practice.json --summary results/processed/trial_summary.json --out reports/benchmark_report.md
python -m benchmark.plots --summary results/processed/trial_summary.json --out-dir results/plots
