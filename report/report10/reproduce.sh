#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python score.py
python summarize.py
python controls.py
python verify.py
python figures.py
