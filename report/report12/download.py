from pathlib import Path
import requests, hashlib, concurrent.futures, os

D = Path(__file__).resolve().parent
root = Path(os.environ.get("DEPTH_DIR", D.parents[2] / "night/depth"))
root.mkdir(parents=True, exist_ok=True)
sources = {
    "samsum.csv": ("knkarthick/samsum", "6b929ff10edec703164e3ddb2e94aae058c9ab5f", "train.csv"),
    "billsum.parquet": (
        "FiscalNote/billsum",
        "3d8510441c06a3d9dfb32eb0d7f80151730bcc4f",
        "data/train-00000-of-00001.parquet",
    ),
    "pubmed.parquet": (
        "ccdv/pubmed-summarization",
        "6b30a2cae59b11ed77cb19959bffccbbd18e1106",
        "document/train-00000-of-00005.parquet",
    ),
}


def fetch(key):
    repo, rev, path = sources[key]
    dest = root / key
    if not dest.exists():
        for branch in [rev, "main"]:
            try:
                with requests.get(
                    "https://huggingface.co/datasets/" + repo + "/resolve/" + branch + "/" + path,
                    stream=True,
                    timeout=100,
                ) as res:
                    print(key, branch, res.status_code, res.headers.get("Content-Length"), flush=True)
                    if not res.ok:
                        continue
                    with dest.with_suffix(".part").open("wb") as f:
                        for buf in res.iter_content(2**20):
                            f.write(buf)
                    dest.with_suffix(".part").rename(dest)
                    break
            except requests.RequestException as exc:
                print(key, type(exc).__name__, flush=True)
    if dest.exists():
        with dest.open("rb") as handle:
            print(
                key, dest.stat().st_size, hashlib.file_digest(handle, "sha256").hexdigest(), flush=True
            )


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, sources))
