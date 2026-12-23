"""Build and disjointly allocate four cohorts. Raw inputs stay outside the repository."""

from sources import *
from transformers import AutoTokenizer
import pyarrow.parquet as pq
import csv, numpy as np, json

news = Path(os.environ.get("NEWS_DIR", base.parent.parent.parent / "experiments" / "news")).resolve()
corpora = ["cnn", "xsum", "dialog", "arxiv"]
seeds = range(101, 109)


def records(key):
    if key == "dialog":
        with (inp / "dialog.csv").open(encoding="utf-8-sig") as f:
            for d in csv.DictReader(f):
                yield d["id"], d["dialogue"], d["summary"]
    else:
        path = news / "train-00000-of-00003.parquet" if key == "cnn" else inp / (key + ".parquet")
        left, right = {
            "cnn": ("article", "highlights"),
            "arxiv": ("article", "abstract"),
            "xsum": ("document", "summary"),
        }[key]
        j = 0
        for batch in pq.ParquetFile(path).iter_batches(256):
            for d in batch.to_pylist():
                yield d.get("id", str(j)), d[left], d[right]
                j += 1


def build():
    tok = AutoTokenizer.from_pretrained(news / "pythia", local_files_only=True)
    pool = json.loads((news / "pool.json").read_text())
    old = [row for split in pool.values() for group in split for row in group]
    usedx = {tuple(row[1]) for row in old}
    usedy = {tuple(row[2]) for row in old}
    usedid = {row[0] for row in old}
    audit = []
    manifest = []
    allsets = {}
    for i, key in enumerate(corpora):
        rows = []
        counts = dict(
            scanned=0,
            prior_or_duplicate_id=0,
            short=0,
            duplicate_prompt=0,
            duplicate_target=0,
            eligible=0,
        )
        ids = set()
        for j, (uid, x, y) in enumerate(records(key)):
            if j == 6000:
                break
            counts["scanned"] += 1
            if uid in ids or (key == "cnn" and uid in usedid):
                counts["prior_or_duplicate_id"] += 1
                continue
            ids.add(uid)
            x = " ".join((x or "").split())[:1200]
            y = " ".join((y or "").split())[:500]
            a = tuple(tok.encode(x)[:64])
            b = tuple(tok.encode(" " + y)[:16])
            if len(a) < 64 or len(b) < 16:
                counts["short"] += 1
                continue
            if a in usedx:
                counts["duplicate_prompt"] += 1
                continue
            if b in usedy:
                counts["duplicate_target"] += 1
                continue
            usedx.add(a)
            usedy.add(b)
            counts["eligible"] += 1
            rows.append((j, uid, a, b))
        assert counts["scanned"] == sum(list(counts.values())[1:])
        assert len(rows) >= len(seeds) * 224
        perm = np.random.default_rng(21387 + i).permutation(len(rows))
        for k, s in enumerate(seeds):
            parts = {}
            for p, start, n in [("A", 0, 64), ("B1", 64, 64), ("B2", 128, 64), ("V", 192, 32)]:
                part = [rows[l] for l in perm[k * 224 + start : k * 224 + start + n]]
                parts[p] = np.array([a + b for _, _, a, b in part], dtype=np.int32)
                for item, (pos, uid, a, b) in enumerate(part):
                    manifest.append(
                        [
                            key,
                            s,
                            p,
                            item,
                            pos,
                            uid,
                            hashlib.sha256(np.array(a + b, dtype="<i4").tobytes()).hexdigest(),
                        ]
                    )
            allsets.update({f"{key}{s}_{k}": v for k, v in parts.items()})
        audit.append(
            {
                "corpus": key,
                **counts,
                "assigned": len(seeds) * 224,
                "eligible_unassigned": len(rows) - len(seeds) * 224,
            }
        )
        print(audit[-1], flush=True)
    np.savez_compressed(local / "sets.npz", **allsets)
    with (base / "data/manifest.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("corpus seed split item source_row source_id tokens_sha256".split())
        writer.writerows(manifest)
    (base / "data/coverage.json").write_text(json.dumps(audit, indent=2) + "\n")
    (base / "data/sources.json").write_text(
        json.dumps(
            {
                str(path.name): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [
                    news / "train-00000-of-00003.parquet",
                    news / "pythia" / "model.safetensors",
                    *[inp / v for v in links],
                ]
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
