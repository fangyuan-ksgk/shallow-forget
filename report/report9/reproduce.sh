#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python analyze.py
python overlap.py
python sensitivity.py
python movement.py
python dose.py
python verify.py
python figures.py
