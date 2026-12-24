"""Forward-only layer sweep. No reference text, token IDs or hidden vectors leave the workspace."""

from pathlib import Path
import os, sys, time, io, zipfile
import numpy as np, torch
import torch.nn.functional as F

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "report4"))
import transfer as tr

out = Path(os.environ.get("LAYER_DIR", tr.local / "layers11"))
out.mkdir(exist_ok=True, parents=True)
ref = zipfile.ZipFile(D.parent / "report10/probes.zip")


def get(tag):
    with np.load(io.BytesIO(ref.read(tag + ".npz"))) as z:
        return dict(z)


@torch.inference_mode()
def hidden(model, seq):
    parts = [[] for _ in model.gpt_neox.layers]

    def capture(i):
        def hook(mod, args, ret):
            h = ret[0] if isinstance(ret, tuple) else ret
            parts[i].append(h[:, -16:].contiguous())

        return hook

    handles = [layer.register_forward_hook(capture(i)) for i, layer in enumerate(model.gpt_neox.layers)]
    try:
        last = torch.cat([tr.hidden(model, mb) for mb in seq.split(8)])
    finally:
        for h in handles:
            h.remove()
    layers = [torch.cat(u).flatten(0, 1) for u in parts]
    end = last.flatten(0, 1)
    torch.testing.assert_close(model.gpt_neox.final_layer_norm(layers[-1]), end, rtol=1e-5, atol=1e-5)
    return torch.stack(layers + [end])


def variants(h):
    # Each block has A, B1, B2 in that order. PC basis and all scales are A-only.
    a = h[:1024]
    yield "raw", h
    x = h - a.mean(0)
    yield "center", x
    yield "slot", h - a.view(64, 16, -1).mean(0).repeat(192, 1)
    cov = x[:1024].T @ x[:1024] / 1024
    ridge = 0.1 * cov.diag().mean()
    yield "standard", x / (cov.diag() + ridge).sqrt()
    s, u = torch.linalg.eigh(cov)
    for n in [1, 8]:
        axes = u[:, -n:]
        yield "remove" + str(n), x - ((x @ axes) @ axes.T)
    yield "whiten", (x @ u) / torch.sqrt(s.clamp_min(0) + ridge)


def pairs(x):
    a, b = x.split([1024, 2048])
    return torch.stack([a @ v.T for v in b.split(1024)])


@torch.inference_mode()
def probe(model, m, s, r):
    tag = f"{m}_{s}_{r}"
    tr.load(model, tag)
    seq = [tr.cohort(s, r, name) for name in ["A", "B1", "B2"]]
    H = torch.cat([hidden(model, z) for z in seq], 1)
    target, prev = [
        torch.stack([z[:, start:end].flatten() for z in seq]) for start, end in [(-16, None), (-17, -1)]
    ]
    eq = target[0][None, :, None] == target[1:, None, :]
    sameprev = prev[0][None, :, None] == prev[1:, None, :]
    slots = torch.arange(1024, device="cuda") % 16
    rec = {}
    names = []
    scores = []
    geometry = []
    record = []
    depth = len(H) - 1
    # Shared signed permutation is orthogonal. Compare unrounded dot products.
    raw = F.normalize(H[-1], dim=1)
    sim = pairs(raw)
    rot = raw.flip(1).clone()
    rot[:, ::2] *= -1
    delta = (pairs(rot) - sim).abs().max()
    assert delta < 3e-6
    rec["rotation_max"] = delta

    def add(key, z):
        names.append(key)
        scores.append(z)

    for j, h in enumerate(H):
        layer = "final" if j == depth else f"L{j+1:02}"
        extended = j in [depth // 2 - 1, depth]
        for method, v in variants(h):
            key = layer + "_" + method
            x = F.normalize(v, dim=1)
            sim = pairs(x)
            # Stable ordering under ties, as in Report 10.
            idx = sim.argsort(dim=-1, descending=True, stable=True)[:, :, :32]
            top = sim.gather(-1, idx)
            match = eq.gather(-1, idx)
            t = top[:, :, :8]
            ok = match[:, :, :8]
            id8 = idx[:, :, :8]
            mismatch = t * (~ok)
            add(key, mismatch.double().mean(-1))
            counts = torch.zeros((2, 1024), device="cuda").scatter_add_(
                1, id8.reshape(2, -1), torch.ones((2, 8192), device="cuda")
            )
            geometry.append(
                torch.stack(
                    [
                        sim.mean((1, 2)),
                        sim.square().mean((1, 2)).sqrt(),
                        t.mean((1, 2)),
                        ok.float().mean((1, 2)),
                        (id8 % 16 == slots[None, :, None]).float().mean((1, 2)),
                        sameprev.gather(-1, id8).float().mean((1, 2)),
                        counts.topk(10).values.sum(1) / 8192,
                        (counts == 0).float().mean(1),
                        (t < 0).float().mean((1, 2)),
                    ],
                    1,
                )
            )
            record.append(key)
            if method == "raw" and extended:
                for k in [1, 4, 16, 32]:
                    add(layer + "_k" + str(k), (top[:, :, :k] * (~match[:, :, :k])).double().mean(-1))
                add(layer + "_signed", (mismatch - t * ok).double().mean(-1))
                add(layer + "_similarity", t.double().mean(-1))
                add(layer + "_support", -(t * ok).double().mean(-1))
                rec[layer + "_same"] = ok.sum(2).byte()
                rec[layer + "_prev"] = sameprev.gather(-1, id8).sum(2).byte()
                rec[layer + "_slot"] = (id8 % 16 == slots[None, :, None]).sum(2).byte()
                rec[layer + "_hub"] = (
                    counts.gather(1, id8.reshape(2, -1)).reshape(2, 1024, 8).max(2).values.short()
                )
                rec[layer + "_max"] = top[:, :, 0]
                if layer == "final":
                    for i, branch in enumerate(["own", "repeat"]):
                        ref0 = get(tag + "_" + branch)
                        tr.check(t[i], ref0["cos"], 2e-5)
                        tr.check(ok[i], ref0["same"], 0)
                        tr.check(id8[i], ref0["index"], 0)
            if method == "raw" and j == depth // 2 - 1:
                mid = sim.clone()
            if method == "raw" and layer == "final":
                mix = (sim + mid) * 0.5
                ix = mix.argsort(dim=-1, descending=True, stable=True)[:, :, :8]
                add("concat_mid_final", (mix.gather(2, ix) * (~eq.gather(2, ix))).double().mean(-1))
    rec.update(
        names=np.array(names),
        methods=np.array(record),
        scores=torch.stack(scores).float(),
        geometry=torch.stack(geometry),
    )
    tr.save(out / (tag + ".npz"), **rec)


if __name__ == "__main__":
    for m, size in [("m160", 160), ("p160", 160), ("p70", 70)]:
        model = tr.model(size)
        for seed in range(101, 109):
            for src in ["cnn", "xsum", "dialog", "arxiv"]:
                tag = f"{m}_{src}_{seed}"
                if (out / (tag + ".npz")).exists():
                    continue
                start = time.time()
                probe(model, m, src, seed)
                print(tag, round(time.time() - start, 2), flush=True)
        del model
