#!/usr/bin/env bash
set -euo pipefail
python benchmark/prepare_inputs.py --out public-inputs.json
python -m pytest -q
python -m benchmark.runner --workload all --variant baseline --trials 3 --output results/baseline_only.json
