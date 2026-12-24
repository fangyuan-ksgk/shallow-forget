"""Optional GPU run, using existing local checkpoints. Store correctness only."""

from pathlib import Path
import os, sys, zipfile, io
import numpy as np, torch

D = Path(__file__).resolve().parent
R = D.parent
sys.path.insert(0, str(R / "report4"))
import transfer as tr

dest = tr.local / "recovery14"
dest.mkdir(exist_ok=True)


def first(hit):
    return torch.where(hit.all(1), 16, (~hit).long().argmax(1))


@torch.inference_mode()
def decode(m, z, ok, path):
    y = z[:, -16:]
    ok = tr.t(ok).bool()
    out = {"ok": ok}
    for k in range(16):
        chunks = []
        for q in z.split(32):
            cache = None
            inp = q[:, : k - 16]
            seq = []
            for j in range(k, 16):
                h = m.gpt_neox(inp, past_key_values=cache, use_cache=True)
                cache = h.past_key_values
                inp = m.get_output_embeddings()(h.last_hidden_state[:, -1:]).argmax(-1)
                seq.append(inp)
            chunks.append(torch.cat(seq, 1))
        hit = torch.cat(chunks) == y[:, k:]
        flag = first(hit) != first(ok[:, k:])
        for block in (torch.where(flag)[0] // 8).unique().tolist():
            sl = slice(8 * block, 8 * block + 8)
            seq = z[sl].clone()
            seq[:, k - 16 :] = 0
            for j in range(k, 16):
                seq[:, j - 16] = tr.logits(m, seq)[:, j].argmax(1)
            hit[sl] = seq[:, k - 16 :] == y[sl, k:]
        tr.check(first(hit), first(ok[:, k:]), 0)
        out[f"hit{k}"] = hit
        out[f"flag{k}"] = flag
    tr.save(path, **out)
    print(path.name, flush=True)


def main():
    files = []
    m = tr.model(160)
    sys.path.insert(0, str(R / "report3"))
    import common as news

    for run in news.runs:
        path = dest / (run + ".npz")
        files.append(path)
        if path.exists():
            continue
        news.restore(m, run, "B")
        x, y, _ = news.unpack(run)[0]
        decode(m, torch.cat([news.prompt(x), y], 1), news.reference(run)["a80_ok"], path)
    with zipfile.ZipFile(R / "report4/data/measurements.zip") as z:
        for c in tr.corpora:
            for r in tr.seeds:
                stem = f"m160_{c}_{r}_own"
                path = dest / (stem + ".npz")
                files.append(path)
                if path.exists():
                    continue
                tr.load(m, stem + "_32")
                with np.load(io.BytesIO(z.read(path.name))) as b:
                    decode(m, tr.cohort(c, r, "A"), b["ok32"], path)
    with zipfile.ZipFile(D / "greedy.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.name)


if __name__ == "__main__":
    main()
