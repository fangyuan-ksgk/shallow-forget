#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python build.py
python style.py
python analyze.py
python verify.py
python first_token.py
python accuracy.py
python figures.py
