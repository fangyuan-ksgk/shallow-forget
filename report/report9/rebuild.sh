#!/usr/bin/env bash
# Run from a checkout containing Reports 4 and 9, in a CUDA environment.
set -euo pipefail
cd "$(dirname "$0")"
target="$(realpath -m "${1:?Pass an unused output directory}")"
mkdir "$target"
mkdir -p "$target/report4/data" "$target/report9"
cp ../report4/*.py "$target/report4/"
cp ../report4/data/{manifest.csv,measurements.zip,*.json} "$target/report4/data/"
cp ./*.py ./{launch,reproduce}.sh "$target/report9/"
export NEWS_DIR="$target/news" NIGHT_DIR="$target/work" TEST_OUT="$target/work/association" OPENBLAS_NUM_THREADS=1
unset MASTERY
cd "$target/report4"
python rebuild.py
# Only post-A weights are needed. Retain original reference measurements for comparison.
for stage in 0 1; do
    MASTERY="$stage" python - <<'PY'
import transfer as tr
for seed in tr.seeds:
    for source in tr.corpora:
        tr.getA(160, source, seed)
PY
done
python - <<'PY'
import zipfile
with zipfile.ZipFile('data/measurements.zip') as f:
    for k in f.namelist():
        if k.startswith('m160_') and k.endswith('_own.npz'):
            f.extract(k,'data')
PY
cd "$target/report9"
python overlap.py --prepare
bash launch.sh
python analyze.py --pack
bash reproduce.sh
