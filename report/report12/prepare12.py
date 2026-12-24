from pathlib import Path
from download import D, root, sources
import numpy as np, hashlib, csv, os
import pyarrow.parquet as pq
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(
    Path(os.environ.get("NEWS_DIR", D.parents[2] / "experiments/news")) / "pythia", local_files_only=True
)


def records(file):
    if file.name.startswith("samsum"):
        with file.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                yield row["dialogue"], row["summary"]
    else:
        x, y = ("text", "summary") if file.name.startswith("billsum") else ("article", "abstract")
        for chunk in pq.ParquetFile(file).iter_batches(batch_size=128, columns=[x, y]):
            yield from zip(chunk[x].to_pylist(), chunk[y].to_pylist())


digests = [
    "8e1c74de2bd749e62b0bf218b2f0c9f5d25b8ecec605327065c2abe3c458f040",
    "7ca4e515ad7502ef579a055c2d64e6dfa0d64200017c15bca00f323a34cd2ae3",
    "4591b521c623947b13e7ad3afd6e86a0f23652948678ed7d0e83283f82725aba",
]
if __name__ == "__main__":
    data = {}
    manifest = []
    docs = set()
    targets = set()
    for key, digest in zip(sources, digests):
        path = root / key
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
        name = path.stem
        pool = []
        for i, (x, y) in enumerate(records(path)):
            if not x or not y:
                continue
            a = tuple(tok.encode(" ".join(x.split())[:1400])[:64])
            b = tuple(tok.encode(" " + " ".join(y.split())[:500])[:16])
            if len(a) != 64 or len(b) != 16 or a in docs or b in targets:
                continue
            pool.append((i, np.array(a + b, dtype="<i4")))
            docs.add(a)
            targets.add(b)
            if len(pool) == 2048:
                break
        assert len(pool) >= 1280
        print(key, len(pool), i, flush=True)
        order = np.random.default_rng(12027).permutation(len(pool))[:1280].reshape(16, 80)
        for r, ix in enumerate(order, 201):
            for split, rows in [("A", ix[:16]), ("B", ix[16:])]:
                if r >= 209 and (name == "billsum" or (name == "pubmed" and split == "A")):
                    continue
                data[f"{name}_{r}_{split}"] = np.stack([pool[q][1] for q in rows])
                for item, q in enumerate(rows):
                    idx, z = pool[q]
                    manifest.append((name, r, split, item, idx, hashlib.sha256(z.tobytes()).hexdigest()))
    np.savez(root / "sets.npz", **data)
    with (D / "manifest.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "seed", "split", "item", "row", "tokens_sha256"])
        w.writerows(manifest)
