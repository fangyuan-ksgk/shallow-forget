"""Frozen-model measurements on every old highlight. No labels enter the scores."""

from common import *
from scipy.cluster.vq import kmeans2
from scipy.special import xlogy
from contextlib import nullcontext
import time, collections


def alt_pairs(y):
    vocab = tok.get_vocab()
    pairs = []
    stats = []
    for i, ix in enumerate(arr(y).flatten()):
        word = tok.convert_ids_to_tokens(int(ix))
        cuts = [
            (vocab[word[:k]], vocab[word[k:]])
            for k in range(1, len(word))
            if word[:k] in vocab and word[k:] in vocab
        ]
        text = tok.decode([int(ix)])
        if not cuts or not text or "�" in text:
            continue
        u, v = cuts[-1]
        if tok.decode([u, v]) != text:
            continue
        pairs.append([i // 16, i % 16, u, v])
        stats.append([len(text), len(cuts)])
    return t(pairs), np.asarray(stats)


@torch.no_grad()
def probe(m, run):
    seed = int(run[1:3])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    restore(m, run)
    a, b, _, _ = unpack(run)
    x, y, _ = a
    u, v, _ = b
    refz = reference(run)
    s = {}
    old = prompt(x)
    new = prompt(u)
    seq = torch.cat([old, y], 1)
    demo = torch.cat([new, v], 1)

    def hidden(ids):
        return m.gpt_neox(ids, use_cache=False).last_hidden_state

    def probs(seq):
        return m.get_output_embeddings()(hidden(seq[:, :-1])[:, -16:]).log_softmax(-1)

    def losses(seq):
        return torch.cat([nll(probs(z), z[:, -16:]) for z in seq.split(8)])

    def shift(seq):
        return torch.cat([kl(p[i : i + 8], probs(seq[i : i + 8])) for i in range(0, 64, 8)])

    p = torch.cat([probs(z) for z in seq.split(8)])
    raw = nll(p, y)
    check(raw, refz["a0_nll"])
    s["prompt"] = abs(losses(torch.cat([t(tok.encode(" cloud")).expand(64, -1), seq], 1)) - raw)
    for tag, ids in [
        ("other", u),
        ("related", x.reshape(2, 32, -1).roll(1, 1).reshape_as(x)),
        ("blank", x[:, :0]),
    ]:
        s[tag] = losses(torch.cat([prompt(ids), y], 1))
    s["icl"] = shift(torch.cat([demo, demo.roll(-1, 0), seq], 1))
    check(s["icl"], np.load(ref / ("check" + run + ".npz"))["icl_true"])
    print(run, "icl verified", flush=True)
    # Attention patterns on aligned source positions, conditional on attending to the old input.
    m.set_attn_implementation("eager")
    att = []
    mass = []
    for i in range(0, 64, 4):

        def weights(z):
            result = m.gpt_neox(z[:, :-1], use_cache=False, output_attentions=True)
            return torch.stack([w[:, :, -16:, :] for w in result.attentions])

        w = weights(seq[i : i + 4])
        e = weights(torch.cat([demo, demo.roll(-1, 0), seq], 1)[i : i + 4])
        h = e[..., -w.shape[-1] :]
        att.append((0.5 * (w - h / h.sum(-1, keepdim=True).clamp_min(1e-20)).abs().sum(-1)).mean((0, 2)))
        mass.append(e[..., : -w.shape[-1]].sum(-1).mean((0, 2)))
    s["attention"] = torch.cat(att)
    s["mass"] = torch.cat(mass)
    m.set_attn_implementation("sdpa")
    # One prediction state per slot, plus the state after the last token for graph edges.
    hs = []
    units = {k: [] for k in (3, 7, 11)}

    def collect(k):
        def hook(mod, args):
            units[k].append(args[0][:, -16:].topk(64, -1).indices)

        return hook

    hooks = [m.gpt_neox.layers[k].mlp.dense_4h_to_h.register_forward_pre_hook(collect(k)) for k in units]
    for z in torch.cat([seq, demo]).split(8):
        hs.append(hidden(z[:, :-1])[:, -16:])
    for hook in hooks:
        hook.remove()
    ha, hb = [F.normalize(w.reshape(-1, 768), dim=1) for w in torch.cat(hs).chunk(2)]
    last = torch.cat([F.normalize(hidden(z)[:, -1], dim=-1) for z in torch.cat([seq, demo]).split(8)])
    sim = ha @ hb.T
    archived = np.load(root.parent / "report2" / "results" / (run + "_before.npz"))
    check(sim, archived["cos"].reshape(1024, 1024), 2e-5)
    sim = torch.tensor(archived["cos"].reshape(1024, 1024), device=D)
    s["link"] = torch.tensor(archived["incoming"], device=D).flatten()[sim.argmax(1)].view(64, 16)
    s["cos"] = sim.max(1).values.view(64, 16)
    s["crowd"] = (ha @ ha.T).fill_diagonal_(-torch.inf).topk(8).values.mean(1).view(64, 16)
    # Exact lookup benchmark and clustering. Unit-length input states, fixed seeds.
    tic = time.perf_counter()
    torch.cuda.synchronize()
    tic = time.perf_counter()
    exact = (ha @ hb.T).reshape(64, 16, -1).amax(2)
    torch.cuda.synchronize()
    s["exact_time"] = time.perf_counter() - tic
    with nullcontext():
        for size in [32, 128]:
            for graph in [False, True]:
                tic = time.perf_counter()
                states = torch.cat([ha, hb]) if graph else ha
                centroids, idx = kmeans2(
                    arr(states), size, iter=12, minit="++", seed=seed, missing="raise"
                )
                centers = F.normalize(torch.tensor(centroids, device=D), dim=1)
                if graph:
                    labels = idx.reshape(128, 16)
                    dest = arr((last @ centers.T).argmax(1))
                    counts = np.zeros((size, size), int)
                    np.add.at(counts, (idx, np.c_[labels[:, 1:], dest].ravel()), 1)
                    freq = counts / counts.sum(1, keepdims=True)
                    for label, z in [
                        ("branch", -xlogy(freq, freq).sum(1)),
                        ("degree", (counts > 0).sum(1)),
                        ("occupancy", counts.sum(1)),
                    ]:
                        s[label + str(size)] = z[labels[:64]]
                    s["edge" + str(size)] = counts
                    s["cluster" + str(size)] = labels
                else:
                    approx = (centers @ hb.T).amax(1)[t(idx)].view(64, 16)
                    torch.cuda.synchronize()
                    setup = time.perf_counter() - tic
                    for k in [2, 8]:
                        tic = time.perf_counter()
                        top = approx.argsort(dim=1, descending=True, stable=True)[:, :k]
                        # For each article recompute through the latest shortlisted position.
                        refined = torch.full_like(approx, -torch.inf)
                        for start in range(0, 64, 8):
                            slots = top[start : start + 8]
                            finish = old.size(1) + int(slots.max())
                            state = hidden(seq[start : start + 8, :finish])
                            take = state[torch.arange(8, device=D)[:, None], slots + old.size(1) - 1]
                            refined[start : start + 8].scatter_(
                                1, slots, (F.normalize(take, dim=-1) @ hb.T).amax(2)
                            )
                        torch.cuda.synchronize()
                        key = f"approx{size}_{k}"
                        s[key] = refined.argmax(1)
                        s[key + "time"] = setup + time.perf_counter() - tic
    # Top-64 overlaps, equal-count random units and best matching units removed.
    for layer, record in units.items():
        units1, units2 = torch.cat(record).reshape(-1, 64).chunk(2)
        mask = torch.zeros((2048, 3072), device=D).scatter_(1, torch.cat([units1, units2]), 1.0)
        overlap = mask[:1024] @ mask[1024:].T
        cnt, best = overlap.max(1)
        s["overlap" + str(layer)] = (cnt / (128 - cnt)).view(64, 16)
        random = overlap[torch.arange(1024), t(rng.permutation(1024))]
        s["random" + str(layer)] = (random / (128 - random)).view(64, 16)
        shared = mask[:1024] * mask[1024 + best]
        control = torch.zeros_like(shared)
        # Random control samples from the same active top 64.
        control.scatter_(
            1,
            units1.gather(1, torch.rand_like(units1.float()).argsort(1)),
            (torch.arange(64, device=D)[None, :] < cnt[:, None]).float(),
        )
        assert torch.equal(shared.sum(1), control.sum(1))
        for label, z in [("abl", shared), ("ctrl", control)]:
            offset = [0]

            def mute(mod, args):
                h = args[0].clone()
                i = offset[0]
                offset[0] += len(h)
                h[:, -16:] *= 1 - z.view(64, 16, -1)[i : i + len(h)]
                return (h,)

            hook = m.gpt_neox.layers[layer].mlp.dense_4h_to_h.register_forward_pre_hook(mute)
            s[label + str(layer)] = losses(seq) - raw
            hook.remove()
    print(run, "geometry and units", flush=True)
    pairs, stats = alt_pairs(y)
    splits = []
    fields = np.full((64, 16, 4), np.nan)
    for z in pairs.split(32):
        r, j, u1, u2 = z.T
        ids = seq[r].clone()
        ii = torch.arange(len(r), device=D)
        pos = old.shape[1] + j
        ids[ii, pos] = u1
        h = hidden(ids)[ii[:, None], torch.stack([pos - 1, pos], 1)]
        cost = nll(m.get_output_embeddings()(h).log_softmax(-1), z[:, 2:]).sum(1)
        splits.append(cost - raw[r, j])
    delta = arr(torch.cat(splits))
    fields[tuple(arr(pairs[:, :2]).T)] = np.c_[
        np.abs(delta) / stats[:, 0], stats, arr(pairs[:, 2]).astype(int)
    ]
    s["split"] = fields
    # Input and weight sensitivity.
    noise = []
    replace = []
    for draw in range(4):
        n = []
        r = []
        for i, z in enumerate(seq.split(8)):
            emb = m.get_input_embeddings()(z[:, :-1])
            e = emb + 0.01 * F.normalize(torch.randn_like(emb), dim=-1) * emb.norm(dim=-1, keepdim=True)
            h = m.gpt_neox(inputs_embeds=e, use_cache=False).last_hidden_state[:, -16:]
            n.append(kl(p[i * 8 : i * 8 + 8], m.get_output_embeddings()(h).log_softmax(-1)))
        noise.append(torch.cat(n))
        # One changed input token at the position directly preceding each prediction.
        q = seq.clone()
        target = q[:, -17:-1]
        bad = t(rng.choice(arr(y).ravel(), target.shape))
        while (bad == target).any():
            mask = bad == target
            bad[mask] = t(rng.choice(arr(y).ravel(), int(mask.sum())))
        reps = []
        for j in range(16):
            q = seq.clone()
            q[:, j - 17] = bad[:, j]
            h = hidden(q[:, : q.size(1) + j - 16])[:, -1]
            reps.append(kl(p[:, j], m.get_output_embeddings()(h).log_softmax(-1)))
        replace.append(torch.stack(reps, 1))
    s["embedding"] = torch.stack(noise)
    s["replacement"] = torch.stack(replace)
    initial = [w.clone() for w in m.parameters()]
    norm = torch.stack([w.square().sum() for w in initial]).sum().sqrt()
    s["norm"] = norm
    for tag, eps in [("small", 0.0001), ("large", 0.001)]:
        draws = []
        for n in range(4):
            for param in m.parameters():
                param.normal_()
            scale = eps * norm / torch.stack([w.square().sum() for w in m.parameters()]).sum().sqrt()
            for w, orig in zip(m.parameters(), initial):
                w.mul_(scale).add_(orig)
            draws.append(shift(seq))
        s[tag] = torch.stack(draws)
    for w, orig in zip(m.parameters(), initial):
        w.copy_(orig)
    del initial
    print(run, "perturbations", flush=True)
    heads = []
    for block in m.gpt_neox.layers:
        for j in range(12):

            def mute_head(mod, args):
                z = args[0].clone()
                z[:, :, 64 * j : 64 * (j + 1)] = 0
                return (z,)

            hook = block.attention.dense.register_forward_pre_hook(mute_head)
            heads.append(losses(seq) - raw)
            hook.remove()
    s["heads"] = torch.stack(heads)
    restore(m, run, "B")
    for tag, ids in [
        ("other", u),
        ("related", x.reshape(2, 32, -1).roll(1, 1).reshape_as(x)),
        ("blank", x[:, :0]),
    ]:
        s[tag + "post"] = losses(torch.cat([prompt(ids), y], 1))
    save(out / f"{run}_probes.npz", s)
    print(run, "probes done", flush=True)


if __name__ == "__main__":
    m = model()
    for run in sys.argv[1:] or runs:
        if not (out / f"{run}_probes.npz").exists():
            probe(m, run)
