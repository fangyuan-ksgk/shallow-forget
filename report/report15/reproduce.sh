#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python geometry.py
python solo.py
python audit.py
python factorial.py
python figures.py
