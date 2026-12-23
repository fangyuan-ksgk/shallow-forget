"""Recover the exact 7,168 selected examples from the public row manifest."""

from prepare import *
import pandas as pd
from model70 import fetch
from itertools import islice
from concurrent.futures import ThreadPoolExecutor


def file_hash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obtain(job):
    path, uri, digest = job
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        with requests.get(uri, stream=True, timeout=180) as res:
            res.raise_for_status()
            with tmp.open("wb") as f:
                for b in res.iter_content(1048576):
                    f.write(b)
        assert file_hash(tmp) == digest
        tmp.replace(path)
    assert file_hash(path) == digest
    print(path.name, "verified")


def restore():
    cfg = json.loads((base / "data" / "inputs.json").read_text())
    jobs = []
    for fname, digest in cfg.items():
        if fname.startswith("pythia/"):
            url = (
                "https://huggingface.co/EleutherAI/pythia-160m/resolve/50f5173d932e8e61f858120bcb800b97af589f46/"
                + fname.split("/")[1]
            )
        else:
            url = (
                "https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0/"
                + fname
            )
        jobs.append((news / fname, url, digest))
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(obtain, jobs))
    for k in links:
        download(k)
    expected = json.loads((base / "data" / "sources.json").read_text())
    for k in links:
        assert file_hash(inp / k) == expected[k]
    fetch()
    tok = AutoTokenizer.from_pretrained(news / "pythia", local_files_only=True)
    man = pd.read_csv(base / "data" / "manifest.csv", dtype={"source_id": str})
    result = {}
    for c in corpora:
        rows = list(islice(records(c), 6000))
        for (s, k), g in man[man.corpus == c].groupby(["seed", "split"]):
            items = []
            for record in g.sort_values("item").itertuples():
                uid, x, y = rows[record.source_row]
                assert str(uid) == record.source_id
                x = " ".join(x.split())[:1200]
                y = " ".join(y.split())[:500]
                ids = np.array(tok.encode(x)[:64] + tok.encode(" " + y)[:16], dtype="<i4")
                assert hashlib.sha256(ids.tobytes()).hexdigest() == record.tokens_sha256
                items.append(ids)
            result[f"{c}{s}_{k}"] = np.stack(items)
    assert len(result) == 128 and sum(len(v) for v in result.values()) == 7168
    if (local / "sets.npz").exists():
        with np.load(local / "sets.npz") as z:
            for k, v in result.items():
                assert np.array_equal(z[k], v)
    else:
        np.savez_compressed(local / "sets.npz", **result)
    print("Restored 7,168 examples with verified hashes.")


if __name__ == "__main__":
    restore()
