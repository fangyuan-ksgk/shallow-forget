"""Recover pre-B neighbor scores and the three FFN layers from existing post-A weights."""

import sys, zipfile, io, hashlib, os
from pathlib import Path
import torch
import numpy as np

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "report4"))
import transfer as tr
import torch.nn.functional as F

out = Path(os.environ.get("PROBE_DIR", tr.local / "neighbors10"))
out.mkdir(parents=True, exist_ok=True)
arch = zipfile.ZipFile(D.parent / "report4/data/measurements.zip")


def load(tag):
    with np.load(io.BytesIO(arch.read(tag + ".npz"))) as z:
        return dict(z)


@torch.inference_mode()
def collect(model, seq, indices):
    units = {i: [] for i in indices}

    def save(i):
        def hook(mod, args):
            units[i].append(args[0][:, -16:].topk(64, -1).indices)

        return hook

    hooks = [
        model.gpt_neox.layers[i].mlp.dense_4h_to_h.register_forward_pre_hook(save(i)) for i in indices
    ]
    try:
        h = F.normalize(torch.cat([tr.hidden(model, mb) for mb in seq.split(8)]), dim=-1).flatten(0, 1)
    finally:
        for hook in hooks:
            hook.remove()
    return h, [torch.cat(units[i]).reshape(1024, 64) for i in indices]


@torch.inference_mode()
def probe(model, size, tag, s, seed):
    layers = [n * len(model.gpt_neox.layers) // 3 - 1 for n in [1, 2, 3]]
    tr.load(model, tag)
    a = tr.cohort(s, seed, "A")
    ha, ua = collect(model, a, layers)
    width = model.gpt_neox.layers[-1].mlp.dense_4h_to_h.in_features
    crowd = (ha @ ha.T).fill_diagonal_(-torch.inf).topk(8).values.mean(1)
    tr.check(crowd.view(64, 16), load(tag + "_initial")["crowd"], 2e-5)
    rec = {}
    for name, split in [("own", "B1"), ("repeat", "B2")]:
        b = tr.cohort(s, seed, split)
        hb, ub = collect(model, b, layers)
        sim = ha @ hb.T
        # Stable tie break by earlier index.
        idx = sim.argsort(dim=1, descending=True, stable=True)[:, :8]
        top = sim.gather(1, idx)
        same = a[:, -16:].reshape(-1, 1) == b[:, -16:].flatten()[idx]
        ref = load(tag + "_" + name)
        tr.check(top[:, 0].view(64, 16), ref["cos"], 2e-5)
        rec[name + "_cos"] = top
        rec[name + "_same"] = same
        rec[name + "_index"] = idx.short()
        for k, (x, y) in enumerate(zip(ua, ub), 1):

            def bits(u):
                return torch.zeros((1024, width), device=u.device).scatter_(1, u, 1.0)

            overlap = bits(x) @ bits(y).T
            rec[name + "_shared" + str(k)] = overlap.max(1).values.byte()
    tr.save(out / (tag + ".npz"), **rec)


if __name__ == "__main__":
    for m, size in [("m160", 160), ("p160", 160), ("p70", 70)]:
        model = tr.model(size)
        for r in range(101, 109):
            for s in ["cnn", "xsum", "dialog", "arxiv"]:
                tag = f"{m}_{s}_{r}"
                if not (out / (tag + ".npz")).exists():
                    probe(model, size, tag, s, r)
                print(tag, flush=True)
        del model
