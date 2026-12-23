set -e
export OPENBLAS_NUM_THREADS=2
python -u replay.py
python -u probes.py
python -u edits.py
python -u measure.py
python -u joint.py
python -u independent.py
