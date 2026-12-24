"""Optional --pairs repeats every arm with the first fault also corrected."""

from pathlib import Path
import sys, io, zipfile, torch, numpy as np

D = Path(__file__).resolve().parent
R = D.parent
sys.path.insert(0, str(R / "report4"))
import transfer as tr

pairs = "--pairs" in sys.argv
dest = tr.local / ("pairs15" if pairs else "solo15")
dest.mkdir(exist_ok=True)


def read(f, n):
    return dict(np.load(io.BytesIO(f.read(n))))


@torch.inference_mode()
def trial(m, a, idx, pre, ok, path):
    # Each row appears in a free control followed by 16 single-token conditions.
    # No continuation beyond j receives any more teacher forcing.
    y = a[:, -16:]
    rows = tr.t(np.repeat(idx, 17))
    slots = tr.t(np.tile(np.arange(-1, 16), len(idx)))
    first = tr.t((~ok).argmax(1))
    record = {"item": idx, "pre": pre, "ok": ok}
    results = []
    for b, k in zip(rows.split(128), slots.split(128)):
        if not len(b):
            continue
        q = a[b, :-16]
        ref = y[b]
        hits = []
        cache = None
        for j in range(16):
            h = m.gpt_neox(q, past_key_values=cache, use_cache=True)
            cache = h.past_key_values
            choice = m.get_output_embeddings()(h.last_hidden_state[:, -1]).argmax(-1)
            force = (k == j) | (first[b] == j) if pairs else k == j
            choice = torch.where(force, ref[:, j], choice)
            hits.append(choice == ref[:, j])
            q = choice[:, None]
        results.append(torch.stack(hits, 1))
    hit = tr.arr(torch.cat(results)).reshape(-1, 17, 16) if results else np.empty((0, 17, 16), bool)
    record["hit"] = hit
    assert hit[:, 1:].diagonal(axis1=1, axis2=2).all()
    tr.save(path, **record)
    print(path.stem, len(idx), flush=True)


def main():
    m = tr.model(160)
    sys.path.insert(0, str(R / "report3"))
    import common as news

    paths = []
    with zipfile.ZipFile(R / "report14/inputs.zip") as f, zipfile.ZipFile(
        R / "report4/data/measurements.zip"
    ) as old:
        for tag in ["class", "m160", "p160"]:
            if tag == "class":
                keys = news.runs
            else:
                keys = [
                    f"{tag}_{s}_{r}_{b}"
                    for i, s in enumerate(tr.corpora)
                    for r in tr.seeds
                    for b in (["own"] if tag == "m160" else ["own", tr.corpora[(i + 1) % 4]])
                ]
            for stem in keys:
                path = dest / (stem + ".npz")
                paths.append(path)
                if path.exists():
                    continue
                if tag == "class":
                    news.restore(m, stem, "B")
                    x, y, _ = news.unpack(stem)[0]
                    a = torch.cat([news.prompt(x), y], 1)
                    d = read(f, path.name)
                    pre, ok = d["pre"], d["after"]
                else:
                    _, s, r, b = stem.split("_")
                    tr.load(m, stem + "_32")
                    a = tr.cohort(s, int(r), "A")
                    pre = read(old, stem.rsplit("_", 1)[0] + "_initial.npz")["ok"]
                    ok = read(old, path.name)["ok32"]
                idx = np.flatnonzero(pre.all(1) & ~ok.all(1))
                trial(m, a, idx, pre, ok, path)
    with zipfile.ZipFile(D / ("pairs.zip" if pairs else "solo.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, p.name)


if __name__ == "__main__":
    main()
