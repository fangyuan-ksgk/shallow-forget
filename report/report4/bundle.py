"""Export numeric results for CPU use without retaining model outputs or source text."""

from summarize import check_manifest, get, home
from io import BytesIO
from zipfile import ZipFile, ZipInfo
import numpy as np, hashlib
from pathlib import Path


def release():
    sets = check_manifest()
    archive = home / "data" / "measurements.zip"
    tmp = archive.with_suffix(".tmp")
    with ZipFile(tmp, "w") as z:
        for path in sorted(archive.parent.glob("*.npz")):
            model, corpus, seed, kind, *rest = path.stem.split("_")
            d = get(path)
            if "old" in d and "changed" not in d:
                continue
            if "kl1" in d and "changed32" not in d:
                continue
            for key in list(d):
                if key.startswith(("pred", "bpred")) or key in ("v8", "v32", "v80"):
                    part = "B1" if key.startswith("bpred") else ("V" if key.startswith("v") else "A")
                    d[key] = d[key] == sets[corpus + seed + "_" + part][:, 64:]
            assert all(v.dtype.kind != "O" for v in d.values())
            buf = BytesIO()
            np.savez_compressed(buf, **d)
            z.writestr(ZipInfo(path.name), buf.getvalue())
    print(len(z.filelist), "files", hashlib.sha256(tmp.read_bytes()).hexdigest())
    tmp.replace(archive)


if __name__ == "__main__":
    release()
