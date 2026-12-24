"""Cross all three A sources with all three B sources from matched old weights."""

import os, sys, time, hashlib, csv
from download import root, D

sys.path.insert(0, str(D.parent / "report4"))
import transfer as tr
import torch, numpy as np
import torch.nn.functional as F

names = ["samsum", "billsum", "pubmed"]
sets = dict(np.load(root / "sets.npz"))
folder = root / "scores"
folder.mkdir(exist_ok=True)
for v in csv.DictReader((D / "manifest.csv").open()):
    key = v["source"] + "_" + v["seed"] + "_" + v["split"]
    assert hashlib.sha256(sets[key][int(v["item"])].tobytes()).hexdigest() == v["tokens_sha256"]


def data(s, r, k):
    a = tr.t(sets[f"{s}_{r}_{k}"])
    mark = tr.t(tr.tokenizer.encode("\nSummary:")).expand(len(a), -1)
    return torch.cat([a[:, :64], mark, a[:, 64:]], 1)


@torch.no_grad()
def features(m, z):
    return F.normalize(torch.cat([tr.hidden(m, b) for b in z.split(8)]), dim=-1).flatten(0, 1)


def state(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def error(hit):
    return torch.where(hit.all(1), 16, (~hit).long().argmax(1))


@torch.no_grad()
def success(m, a):
    return torch.cat([tr.logits(m, b).argmax(-1) == b[:, -16:] for b in a.split(8)])


@torch.no_grad()
def decode(m, a, force):
    # First half free, second half given the correct token at its first error.
    x = a.repeat(2, 1)
    hist = m.gpt_neox(x[:, :-16], use_cache=True)
    pred = []
    for j in range(16):
        if j:
            hist = m.gpt_neox(pred[-1][:, None], past_key_values=hist.past_key_values, use_cache=True)
        p = m.get_output_embeddings()(hist.last_hidden_state[:, -1]).argmax(-1)
        p[16:] = torch.where(force == j, a[:, j - 16], p[16:])
        pred.append(p)
    return (torch.stack(pred, 1) == x[:, -16:]).chunk(2)


@torch.no_grad()
def evaluate(m, a, base, t, out):
    lp = tr.logits(m, a).log_softmax(-1)
    ok = lp.argmax(-1) == a[:, -16:]
    j = error(ok)
    free, cue = decode(m, a, j)
    # Resolve numerical ties with a consistent full-shape reference.
    flag = (error(free) != j) | (
        error(cue) != error(ok | (torch.arange(16, device="cuda") == j[:, None]))
    )
    if flag.any():

        def full(force):
            seq = a.clone()
            seq[:, -16:] = 0
            for p in range(16):
                pred = tr.logits(m, seq)[:, p].argmax(1)
                seq[:, p - 16] = torch.where((j == p) & force, a[:, p - 16], pred)
            return seq[:, -16:] == a[:, -16:]

        free, cue = full(False), full(True)
    assert torch.equal(error(free), j) and torch.equal(cue.all(1), (~ok).sum(1) <= 1)
    for key, x in [("ok", ok), ("free", free), ("cue", cue), ("kl", tr.kl(base, lp)), ("flag", flag)]:
        out[key + str(t)] = tr.arr(x)


def repair(m, a, b, r, out):
    anchor = state(m)
    slot = torch.from_numpy(np.where(out["free32"].all(1), 0, (~out["free32"]).argmax(1))).cuda()
    rand = tr.t(np.random.default_rng(900 + r).integers(0, 15, 16))
    rand = rand + (rand >= slot)
    out["random_slot"] = tr.arr(rand)
    out["before_B"] = tr.arr(success(m, b))
    for k, q in [("key", slot), ("random", rand), ("dense", None)]:
        m.load_state_dict(anchor)
        m.zero_grad(set_to_none=True)
        y = a[:, -16:]
        h = tr.hidden(m, a)
        if q is not None:
            rows = torch.arange(16, device="cuda")
            h = h[rows, q]
            y = y[rows, q]
        loss = F.cross_entropy(m.get_output_embeddings()(h.reshape(-1, h.size(-1))), y.flatten())
        loss.backward()
        with torch.no_grad():
            for p in m.parameters():
                p.addcdiv_(p.grad, p.grad.abs().add_(1e-8), value=-3e-6)
            out[k] = tr.arr(tr.greedy(m, a) == a[:, -16:])
            out[k + "_B"] = tr.arr(success(m, b))
    m.zero_grad(set_to_none=True)


def run(m, init, r, s):
    pending = [k for k in names if not (folder / f"{s}_{r}_{k}.npz").exists()]
    if not pending:
        return
    a = data(s, r, "A")
    m.load_state_dict(init)
    start = time.time()
    history = []

    class Done(Exception):
        pass

    def test(t):
        if t % 8 == 0:
            history.append(int(success(m, a).all(1).sum()))
            if history[-1] >= 15:
                raise Done

    try:
        tr.train(m, a, r, 128, 3e-5, test)
    except Done:
        pass
    old = state(m)
    with torch.no_grad():
        base = tr.logits(m, a).log_softmax(-1)
        pre = base.argmax(-1) == a[:, -16:]
        assert torch.equal(pre.all(1), (tr.greedy(m, a) == a[:, -16:]).all(1))
        ha = features(m, a)
    print(r, s, "A", history, "seconds", round(time.time() - start, 1), flush=True)
    for k in pending:
        b = data(k, r, "B")
        m.load_state_dict(old)
        sim = ha @ features(m, b).T
        top, ix = sim.topk(8, dim=1)
        same = a[:, -16:].reshape(-1, 1) == b[:, -16:].flatten()[ix]
        common = (a[:, -16:, None] == b[:, -16:].flatten()).sum(-1)
        out = dict(
            pre=pre,
            history=np.array(history),
            top=top,
            agree=same,
            bcount=common,
            sim=sim.mean(1),
            nll=tr.nll(base, a[:, -16:]),
        )

        def cb(t):
            if t in (1, 8, 32):
                evaluate(m, a, base, t, out)

        tr.train(m, b, r + 10, 32, 2e-5, cb)
        repair(m, a, b, r, out)
        tr.save(folder / f"{s}_{r}_{k}.npz", **out)
        print(r, s, k, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    m = tr.model(160)
    init = state(m)
    for r in range(201, 209):
        for s in names:
            run(m, init, r, s)
