"""GPU replication on the 64 saved Report 4 checkpoints. No updates to weights."""

import sys, zipfile, io
from pathlib import Path
import torch, numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "report4"))
import transfer as tr

dest = tr.local / "prefix13"
dest.mkdir(exist_ok=True)


def first(ok):
    return torch.where(ok.all(1), 16, (~ok).long().argmax(1))


@torch.inference_mode()
def run():
    m = tr.model(160)
    archive = zipfile.ZipFile(here.parent / "report4/data/measurements.zip")
    files = []
    for i, c in enumerate(tr.corpora):
        for s in tr.seeds:
            a = tr.cohort(c, s, "A")
            y = a[:, -16:]
            for b in ["own", tr.corpora[(i + 1) % 4]]:
                stem = f"p160_{c}_{s}_{b}"
                path = dest / (stem + ".npz")
                files.append(path)
                if path.exists():
                    continue
                tr.load(m, stem + "_32")
                d = np.load(io.BytesIO(archive.read(path.name)))
                ok = tr.t(d["ok32"]).bool()
                out = {}
                for k in range(16):
                    for fake in ([False, True] if k in [1, 4, 8] else [False]):
                        x = a.clone()
                        if fake:
                            x[:, -16 : k - 16] = y.roll(1, 0)[:, :k]
                            out[f"same{k}"] = (x[:, -16 : k - 16] == y[:, :k]).all(1)
                        results = []
                        for q in x.split(32):
                            cache = None
                            inp = q[:, : k - 16]
                            seq = []
                            for j in range(k, 16):
                                h = m.gpt_neox(inp, past_key_values=cache, use_cache=True)
                                cache = h.past_key_values
                                inp = m.get_output_embeddings()(h.last_hidden_state[:, -1:]).argmax(-1)
                                seq.append(inp)
                            results.append(torch.cat(seq, 1))
                        hit = torch.cat(results) == y[:, k:]
                        if not fake:
                            flag = first(hit) != first(ok[:, k:])
                            out[f"flag{k}"] = flag
                            for block in (torch.where(flag)[0] // 8).unique().tolist():
                                sl = slice(8 * block, 8 * block + 8)
                                z = x[sl].clone()
                                z[:, k - 16 :] = 0
                                for j in range(k, 16):
                                    z[:, j - 16] = tr.logits(m, z)[:, j].argmax(1)
                                hit[sl] = z[:, k - 16 :] == y[sl, k:]
                            tr.check(first(hit), first(ok[:, k:]), 0)
                        out[("swap" if fake else "hit") + str(k)] = hit
                tr.save(path, **out)
                print(
                    stem,
                    "baseline discrepancies",
                    np.sum(tr.arr(out["hit0"]) != d["pred32"]),
                    flush=True,
                )
    with zipfile.ZipFile(here / "decoded.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for p in files:
            archive.write(p, p.name)


if __name__ == "__main__":
    run()
