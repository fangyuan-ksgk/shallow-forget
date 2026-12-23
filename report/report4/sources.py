from pathlib import Path
import os, hashlib, requests, concurrent.futures

base = Path(__file__).resolve().parent
local = Path(os.getenv("NIGHT_DIR", base.parent.parent.parent / "night")).resolve()
inp = local / "input"
inp.mkdir(parents=True, exist_ok=True)
links = {
    "xsum.parquet": (
        "EdinburghNLP/xsum",
        "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9",
        "data/train-00000-of-00001.parquet",
    ),
    "dialog.csv": ("knkarthick/dialogsum", "a968e7aee0602e257935f1321a02e4287f7d5848", "train.csv"),
    "arxiv.parquet": (
        "ccdv/arxiv-summarization",
        "240aaf1a969b3f8cd0ade6986bfad0cd730ee288",
        "document/train-00000-of-00015.parquet",
    ),
}


def download(key):
    repo, rev, name = links[key]
    dest = inp / key
    if dest.exists():
        return
    for tag in [rev, "main"]:
        try:
            uri = "https://huggingface.co/datasets/" + repo + "/resolve/" + tag + "/" + name
            with requests.get(uri, stream=True, timeout=90) as r:
                print(key, r.status_code, r.headers.get("Content-Length"), flush=True)
                r.raise_for_status()
                with dest.with_suffix(".partial").open("wb") as f:
                    for buf in r.iter_content(2**20):
                        f.write(buf)
                if key.endswith("parquet"):
                    import pyarrow.parquet as pq

                    assert pq.ParquetFile(f.name).metadata.num_rows > 1000
                Path(f.name).rename(dest)
                print(dest.name, hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)
                return
        except Exception as exc:
            print(type(exc).__name__, key, flush=True)
    raise RuntimeError(key)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        list(ex.map(download, links))
