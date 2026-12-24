"""Extend each original B trajectory to >=58/64 exact training summaries."""

from train import *
import io, zipfile

target = 58
work = root / "mastery_v2"
work.mkdir(exist_ok=True)


def corrections(m, a, b, r, ok, out):
    anchor = {k: v.detach().clone() for k, v in m.state_dict().items()}
    slot = error(ok) % 16
    rand = tr.t(np.random.default_rng(900 + r).integers(0, 15, 16))
    rand = rand + (rand >= slot)
    for name, q in [("first", torch.zeros_like(slot)), ("key", slot), ("random", rand), ("dense", None)]:
        m.load_state_dict(anchor)
        m.zero_grad(set_to_none=True)
        y = a[:, -16:]
        h = tr.hidden(m, a)
        if q is not None:
            h = h[torch.arange(16, device="cuda"), q]
            y = y[torch.arange(16, device="cuda"), q]
        loss = F.cross_entropy(m.get_output_embeddings()(h.flatten(0, -2)), y.flatten())
        loss.backward()
        with torch.no_grad():
            for p in m.parameters():
                p.addcdiv_(p.grad, p.grad.abs().add_(1e-8), value=-3e-6)
            m.zero_grad(set_to_none=True)
            out[name] = tr.arr(success(m, a))
            out[name + "_B"] = tr.arr(success(m, b))
    m.load_state_dict(anchor)


@torch.no_grad()
def original_a(m, a):
    return tr.arr(tr.logits(m, a).log_softmax(-1).argmax(-1) == a[:, -16:])


def branch(m, a, b, r, d, path):
    class Reached(Exception):
        pass

    logs = [(0, tr.arr(success(m, b)), original_a(m, a))]

    def check(step):
        if step % 8 != 0:
            return
        hit = tr.arr(success(m, b))
        old = original_a(m, a) if step in (8, 32) else tr.arr(success(m, a))
        if step == 32:
            np.testing.assert_array_equal(old, d["ok32"])
            np.testing.assert_array_equal(hit, d["before_B"])
        logs.append((step, hit, old))
        if step % 64 == 0:
            print(path.stem, "progress", step, int(hit.all(1).sum()), flush=True)
        if hit.all(1).sum() >= target:
            raise Reached

    try:
        tr.train(m, b, r + 10, 1536, 2e-5, check)
    except Reached:
        pass
    steps, bs, aa = zip(*logs)
    assert bs[-1].all(1).sum() >= target, (path, steps[-1], bs[-1].all(1).sum())
    ok = tr.t(aa[-1]).bool()
    out = dict(steps=steps, b_path=np.stack(bs), a_path=np.stack(aa), pre=d["pre"])
    free, cue = decode(m, a, error(ok))
    if not torch.equal(error(free), error(ok)) or not torch.equal(cue.all(1), (~ok).sum(1) <= 1):
        with torch.no_grad():
            seq = a.repeat(2, 1)
            seq[:, -16:] = 0
            for pos in range(16):
                pred = torch.cat([tr.logits(m, h)[:, pos].argmax(1) for h in seq.split(8)])
                pred[16:] = torch.where(error(ok) == pos, a[:, pos - 16], pred[16:])
                seq[:, pos - 16] = pred
            free, cue = (seq[:, -16:] == a[:, -16:].repeat(2, 1)).chunk(2)
    assert torch.equal(error(free), error(ok)) and torch.equal(cue.all(1), (~ok).sum(1) <= 1)
    out.update(free=free, cue=cue)
    corrections(m, a, b, r, ok, out)
    tr.save(path, **out)
    return steps[-1], bs[-1].all(1).sum(), aa[-1].all(1).sum()


def run_one(m, init, s, r, z):
    donors = names if r <= 208 else ["samsum", "pubmed"]
    todo = [b for b in donors if not (work / f"{s}_{r}_{b}.npz").exists()]
    if not todo:
        return
    start = time.time()
    m.load_state_dict(init)
    a = data(s, r, "A")
    with np.load(io.BytesIO(z.read(f"{s}_{r}_{s}.npz"))) as q:
        steps = len(q["history"]) * 8
    tr.train(m, a, r, steps, 3e-5)
    old = state(m)
    print(s, r, "A", steps, round(time.time() - start, 1), flush=True)
    for donor in todo:
        path = work / f"{s}_{r}_{donor}.npz"
        d = dict(np.load(io.BytesIO(z.read(path.name))))
        b = data(donor, r, "B")
        m.load_state_dict(old)
        np.testing.assert_array_equal(original_a(m, a), d["pre"])
        out = branch(m, a, b, r, d, path)
        print(path.stem, *out, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.48)
    model = tr.model(160)
    init = state(model)
    if os.getenv("MASTERY_EAGER") != "1":
        from mastery_runtime import Runtime

        rt = Runtime(model, data("samsum", 201, "A"))
        tr.train = rt.train
        success = rt.success
    with zipfile.ZipFile(D / "outcomes.zip") as z:
        for r in list(map(int, sys.argv[1:])) or range(201, 217):
            for s in (names if r <= 208 else ["samsum"]):
                run_one(model, init, s, r, z)
