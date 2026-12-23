"""CPU replay by default. Use --train DIR to reproduce the released training schedule separately."""

import os, sys, subprocess, shutil, json
from pathlib import Path
import argparse

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--train", type=Path, help="Fresh directory for training, checkpoints and inputs")
parser.add_argument("--dry-run", action="store_true")
parser.add_argument("--no-pdf", action="store_true")
args = parser.parse_args()
folder = base
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
env.pop("MASTERY", None)


def launch(cmd):
    print(cmd, flush=True)
    if not args.dry_run:
        subprocess.run([sys.executable, "-u"] + cmd.split(), check=True, cwd=folder, env=env)


if args.train:
    target = args.train.expanduser().resolve()
    if target.exists() and any(target.iterdir()):
        parser.error("choose an empty directory to protect previous work")
    folder = target / "study"
    if not args.dry_run:
        (folder / "data").mkdir(exist_ok=False, parents=True)
        for f in (
            list(base.glob("*.py"))
            + [base / "previous.csv"]
            + list((base / "data").glob("*.json"))
            + [base / "data" / "manifest.csv"]
        ):
            shutil.copy2(f, folder / f.relative_to(base))
    env.update(NEWS_DIR=str(target / "news"), NIGHT_DIR=str(target / "work"))
    launch("rebuild.py")
    jobs = (base / "completed.txt").read_text().strip().splitlines()
    for cmd in jobs:
        launch(cmd)
    launch("bundle.py")
launch("unit_tests.py")
launch("summarize.py --archive")
launch("rank.py --archive")
launch("mechanisms.py --archive")
launch("inference.py")
launch("comparison.py")
launch("concentration.py")
launch("tradeoff.py")
launch("verify.py")
launch("check_replay.py")
if not args.no_pdf and not args.train:
    launch("report_pdf.py")
