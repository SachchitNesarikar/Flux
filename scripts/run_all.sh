#!/usr/bin/env bash
set -euo pipefail
python benchmark/prepare_inputs.py --out public-inputs.json
python -m pytest -q
python -m benchmark.runner --workload all --variant all --trials 3 --output results/practice.json
python -m benchmark.validate_results --results results/practice.json --inputs public-inputs.json
python -m benchmark.plots --summary results/processed/trial_summary.json --out-dir results/plots
