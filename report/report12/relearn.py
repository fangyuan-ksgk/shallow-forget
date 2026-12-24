"""Additional GPU experiment on the first complete grid seed. Full-answer A replay."""

from train import *
import io, zipfile

folder = root / "relearn"
folder.mkdir(exist_ok=True)


def one(m, init, s, z):
    r = 201
    a = data(s, r, "A")
    m.load_state_dict(init)
    with np.load(io.BytesIO(z.read(f"{s}_{r}_{s}.npz"))) as f:
        n = len(f["history"]) * 8
    tr.train(m, a, r, n, 3e-5)
    old = state(m)
    for donor in names:
        stem = f"{s}_{r}_{donor}"
        path = folder / (stem + ".npz")
        if path.exists():
            continue
        d = dict(np.load(io.BytesIO(z.read(path.name))))
        b = data(donor, r, "B")
        m.load_state_dict(old)
        assert np.array_equal(tr.arr(success(m, a)), d["pre"])
        tr.train(m, b, r + 10, 32, 2e-5)
        assert np.array_equal(tr.arr(success(m, a)), d["ok32"])
        assert np.array_equal(tr.arr(success(m, b)), d["before_B"])
        anchor = state(m)
        # One FP32 update on the first position for all 16 A examples.
        m.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m.get_output_embeddings()(tr.hidden(m, a)[:, 0]), a[:, -16])
        loss.backward()
        with torch.no_grad():
            for p in m.parameters():
                p.addcdiv_(p.grad, p.grad.abs().add_(1e-8), value=-3e-6)
        m.zero_grad(set_to_none=True)
        out = dict(fixedA=success(m, a), fixedB=success(m, b))
        m.load_state_dict(anchor)
        # Independent run. Check all 16 A records, not only the originally learned ones.
        trace = []

        class Done(Exception):
            pass

        def record(t):
            hit = success(m, a)
            if t == 0 or t % 4 == 0 or hit.all() or hit[d["pre"].all(1).tolist()].all():
                trace.append((t, tr.arr(hit), tr.arr(success(m, b))))
            if hit.all():
                raise Done

        try:
            record(0)
            tr.train(m, a, r + 20, 64, 1e-5, record)
        except Done:
            pass
        out.update(
            steps=np.array([q[0] for q in trace]),
            A=np.stack([q[1] for q in trace]),
            B=np.stack([q[2] for q in trace]),
        )
        tr.save(path, **out)
        print(stem, trace[-1][0], trace[-1][1].all(1).sum(), flush=True)


if __name__ == "__main__":
    m = tr.model(160)
    init = state(m)
    with zipfile.ZipFile(D / "outcomes.zip") as z:
        for s in names:
            one(m, init, s, z)
    with zipfile.ZipFile(D / "relearn.zip", "w", zipfile.ZIP_DEFLATED) as f:
        for s in names:
            for b in names:
                path = folder / f"{s}_201_{b}.npz"
                f.write(path, path.name)
