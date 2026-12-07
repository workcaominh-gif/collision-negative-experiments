#!/bin/bash
# Regenerates the summary chart from results/results.json after a synthetic self-test.
set -e
cd "$(dirname "$0")/.."
python tests/smoke_test.py
python scripts/plot_summary.py results/results.json media/summary.png
