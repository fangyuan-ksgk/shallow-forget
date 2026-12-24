"""Compute ex ante sequence and predictor-state matches without updating weights."""

import sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "report4"))
import transfer as tr
import torch
import torch.nn.functional as F


def prefix(a, b):
    # count A peers excluding self, then incoming B prefixes with and without matching the next token
    out = {}
    for k, v in [("a", a), ("b", b)]:
        matched = a[:, None, :] == v[None, :, :]
        through = matched.cumprod(2).astype(bool)
        left = np.concatenate([np.ones((64, 64, 1), bool), through[:, :, :-1]], axis=2)
        if k == "a":
            through[np.arange(64), np.arange(64)] = False
            left[np.arange(64), np.arange(64)] = False
        before = left.sum(1)
        after = through.sum(1)
        out[k + "_match"] = before
        out[k + "_conflict"] = before - after
        out[k + "_support"] = after
        out[k + "_branch"] = np.log((before + 1) / (after + 1))
        out[k + "_freq"] = matched.sum(1) - int(k == "a")
        # Entropy of peer continuations before seeing the answer token.
        ent = np.zeros_like(before, float)
        for i, j in zip(*np.nonzero(before)):
            counts = np.unique(v[left[i, :, j], j], return_counts=True)[1]
            prob = counts / counts.sum()
            ent[i, j] = -prob @ np.log(prob)
        out[k + "_entropy"] = ent
    return out


@torch.inference_mode()
def context(m, seq):
    h = torch.cat([tr.hidden(m, z) for z in seq.split(8)]).flatten(0, 1)
    prob = torch.cat([m.get_output_embeddings()(z).softmax(-1) for z in h.split(128)])
    return h, prob


@torch.inference_mode()
def influence(h, p, y, g, q, z):
    sim = F.normalize(h, dim=1) @ F.normalize(g, dim=1).T
    weight = (sim / 0.05).softmax(1)
    equals = y[:, None] == z[None, :]
    data = dict(
        soft_match=(weight * equals).sum(1),
        collision=sim.masked_fill(equals, -torch.inf).max(1).values,
        cosine=sim.max(1).values,
    )
    # Descent direction for the output matrix under mean teacher-forced B loss.
    resid = -q
    resid[torch.arange(len(z)), z] += 1
    G = g.T @ resid / len(z)
    variance = []
    fall = []
    for a, r, t in zip(h.split(64), p.split(64), y.split(64)):
        change = a @ G
        center = (r * change).sum(1)
        variance.append(((change - center[:, None]).square() * r).sum(1) / 2)
        fall.append(center - change.gather(1, t[:, None]).flatten())
    data.update(readout_kl=torch.cat(variance), readout_nll=torch.cat(fall))
    return {k: tr.arr(v).reshape(64, 16) for k, v in data.items()}


def main():
    m = tr.model(160)
    man = pd.read_csv(root.parent / "report4/data/manifest.csv")
    res = {}
    for src in ["dialog", "cnn", "xsum", "arxiv"]:
        for seed in tr.seeds:
            stem = f"p160_{src}_{seed}"
            tr.load(m, stem)

            def checked(split):
                raw = tr.cohort(src, seed, split)
                hashes = (
                    man[(man.corpus == src) & (man.seed == seed) & (man.split == split)]
                    .sort_values("item")
                    .tokens_sha256
                )
                assert len(hashes) == 64
                for z, sha in zip(tr.arr(raw), hashes):
                    assert (
                        hashlib.sha256(np.r_[z[:64], z[-16:]].astype("<i4").tobytes()).hexdigest() == sha
                    )
                return raw

            a = checked("A")
            h, p = context(m, a)
            for split, kind in [("B1", "own"), ("B2", "repeat")]:
                b = checked(split)
                g, q = context(m, b)
                metrics = prefix(tr.arr(a[:, -16:]), tr.arr(b[:, -16:]))
                metrics.update(influence(h, p, a[:, -16:].flatten(), g, q, b[:, -16:].flatten()))
                ref = np.load(tr.out / f"{stem}_{kind}.npz")
                np.testing.assert_allclose(metrics["cosine"], ref["cos"], atol=1e-5)
                assert all(np.isfinite(v).all() for v in metrics.values())
                res.update({f"{src}_{seed}_{kind}_{k}": v for k, v in metrics.items()})
            print(stem, flush=True)
    np.savez_compressed(root / "matches.npz", **res)


if __name__ == "__main__":
    main()
