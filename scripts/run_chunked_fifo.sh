#!/usr/bin/env bash
set -euo pipefail
python benchmark/prepare_inputs.py --out public-inputs.json
python -m pytest -q
python -m benchmark.runner --workload all --variant optimized --trials 3 --output results/chunked_fifo_comparison.json
