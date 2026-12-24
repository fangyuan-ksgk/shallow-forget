"""Save blocks for offline replay. The Report 10 extracts carry all outcome labels."""

from pathlib import Path
import os, zipfile

D = Path(__file__).resolve().parent
here = Path(os.environ.get("LAYER_DIR", D.parents[2] / "night/layers11"))
for m in ("m160", "p160", "p70"):
    files = [
        here / f"{m}_{s}_{r}.npz" for r in range(101, 109) for s in ["cnn", "xsum", "dialog", "arxiv"]
    ]
    assert all(p.is_file() for p in files)
    with zipfile.ZipFile(D / (m + ".zip"), "w") as f:
        for p in files:
            f.writestr(zipfile.ZipInfo(p.name), p.read_bytes())
with zipfile.ZipFile(D / "extra.zip", "w") as f:
    for p in sorted(here.glob("extra_m160_*.npz")):
        f.writestr(zipfile.ZipInfo(p.name), p.read_bytes())
    assert len(f.namelist()) == 32
