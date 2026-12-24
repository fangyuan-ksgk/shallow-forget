#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python -u run.py m160 replay conflict alias fresh rotated keep4 change32 mix0 mix1
python -u run.py p160 replay conflict alias foreign
