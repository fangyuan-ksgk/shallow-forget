"""Obtain the smaller model for a matched architecture-size replication."""

from sources import *
import json


def fetch():
    dst = local / "pythia70"
    dst.mkdir(exist_ok=True)
    link = "https://huggingface.co/EleutherAI/pythia-70m"
    info = requests.get(
        "https://huggingface.co/api/models/EleutherAI/pythia-70m?blobs=true", timeout=30
    ).json()
    files = {q["rfilename"]: q for q in info["siblings"]}
    meta = base / "data/pythia70.json"
    sha = json.loads(meta.read_text())["revision"] if meta.exists() else info["sha"]
    kept = {}
    for name in [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]:
        if name not in files:
            continue
        path = dst / name
        if not path.exists():
            for tag in [sha, "main"]:
                q = requests.get(f"{link}/resolve/{tag}/{name}", timeout=150)
                if q.ok:
                    break
            q.raise_for_status()
            path.write_bytes(q.content)
        kept[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if "lfs" in files[name]:
            assert kept[name] == files[name]["lfs"]["sha256"]
        print(name, kept[name], flush=True)
    if meta.exists():
        assert kept == json.loads(meta.read_text())["files"]
    meta.write_text(json.dumps(dict(revision=sha, files=kept), indent=2) + "\n")


if __name__ == "__main__":
    fetch()
