#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python analysis.py
python screen.py
python match.py
python control.py
python verify.py
python publish.py
