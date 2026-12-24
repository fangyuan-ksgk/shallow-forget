#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python analyze.py
python dynamics.py
python rollout.py
python drift.py
python figures.py
