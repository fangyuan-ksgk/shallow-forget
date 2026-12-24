"""Follow-up on the extended model. Separate neighbor search from weights and remove known nuisance directions."""

from extract import torch, F, tr, out, hidden, pairs, variants, np, time


@torch.inference_mode()
def probe(m, src, r):
    tag = f"m160_{src}_{r}"
    tr.load(m, tag)
    seq = [tr.cohort(src, r, name) for name in ["A", "B1", "B2"]]
    H = torch.cat([hidden(m, z) for z in seq], 1)
    targets = torch.stack([z[:, -16:].flatten() for z in seq])
    diff = targets[0][None, :, None] != targets[1:, None, :]
    embeddings = F.normalize(
        m.gpt_neox.embed_in(torch.cat([z[:, -17:-1].flatten() for z in seq])), dim=1
    )
    with np.load(out / (tag + ".npz")) as f:
        ref = dict(f)
    result = {}

    def rank(x):
        return x.argsort(dim=-1, descending=True, stable=True)[:, :, :8]

    def score(sim, ix=None):
        if ix is None:
            ix = rank(sim)
        return (sim.gather(2, ix) * diff.gather(2, ix)).double().mean(-1).float()

    def sim(x):
        return pairs(F.normalize(x, dim=1))

    total = 0
    for i, h in enumerate(H):
        layer = "final" if i == 12 else f"L{i+1:02}"
        raw = sim(h)
        white = sim(dict(variants(h))["whiten"])
        if i < 12:
            total = total + raw
        for name, x in [("raw", raw), ("whiten", white)]:
            tr.check(score(x), ref["scores"][list(ref["names"]).index(layer + "_" + name)], 1e-5)
        result[layer + "_white_retrieve"] = score(raw, rank(white))
        result[layer + "_white_weight"] = score(white, rank(raw))
        pos = h[:1024].reshape(64, 16, -1).mean(0)
        axes = torch.linalg.qr((pos[1:] - pos[0]).T, mode="reduced").Q
        result[layer + "_no_pos_span"] = score(sim(h - (h @ axes) @ axes.T))
        res = h - embeddings * (h * embeddings).sum(1, keepdims=True)
        result[layer + "_no_input"] = score(sim(res))
    result["all_blocks"] = score(total / 12)
    tr.save(
        out / ("extra_" + tag + ".npz"),
        names=np.array(list(result)),
        scores=torch.stack(list(result.values())),
    )


if __name__ == "__main__":
    m = tr.model(160)
    for r in range(101, 109):
        for s in ["cnn", "xsum", "dialog", "arxiv"]:
            if (out / f"extra_m160_{s}_{r}.npz").exists():
                continue
            t = time.time()
            probe(m, s, r)
            print(r, s, round(time.time() - t, 2), flush=True)
