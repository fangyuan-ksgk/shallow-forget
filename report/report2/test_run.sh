#!/bin/bash
set -eu
python analyze.py
python controls.py
python verify.py
