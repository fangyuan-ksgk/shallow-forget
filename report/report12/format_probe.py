"""Move a shared marker in B responses. Same vocabulary counts, same documents, different ordering."""

from train import *
import zipfile, io

arc = zipfile.ZipFile(D.parent / "report4/data/measurements.zip")
out = root / "format"
out.mkdir(exist_ok=True)


def read(tag):
    with np.load(io.BytesIO(arc.read(tag + ".npz"))) as f:
        return dict(f)


def run_format(m, s, r):
    tag = f"m160_{s}_{r}"
    keys = ["front", "back", "natural"]
    if all((out / (tag + "_" + k + ".npz")).exists() for k in keys):
        return
    a = tr.cohort(s, r, "A")
    old = tr.cohort(s, r, "B1")
    mark = tr.t(tr.tokenizer.encode(":")).view(1, -1).expand(64, -1)
    assert mark.size(1) == 1
    front = torch.cat([old[:, :-16], mark, old[:, -16:-1]], 1)
    back = torch.cat([old[:, :-1], mark], 1)
    assert torch.equal(front.sort(1).values, back.sort(1).values)
    tr.load(m, tag)
    pre = success(m, a)
    assert np.array_equal(tr.arr(pre), read(tag + "_initial")["ok"])
    orig = read(tag + "_own")
    ha = features(m, a)
    for k, z in zip(keys, [front, back, old]):
        target = out / f"{tag}_{k}.npz"
        if target.exists():
            continue
        start = time.time()
        tr.load(m, tag)
        sim = ha @ features(m, z).T
        record = dict(pre=pre, top=sim.max(1).values.view(64, 16))

        @torch.no_grad()
        def cb(t):
            if t not in [8, 32]:
                return
            ok = success(m, a)
            j = error(ok)
            results = [decode(m, aa, jj) for aa, jj in zip(a.split(16), j.split(16))]
            free, cue = [torch.cat(q) for q in zip(*results)]
            flag = (error(free) != j) | (
                error(cue) != error(ok | (torch.arange(16, device="cuda") == j[:, None]))
            )
            if flag.any():

                def consistent(clamp):
                    fixed = []
                    for aa, jj in zip(a.split(8), j.split(8)):
                        seq = aa.clone()
                        seq[:, -16:] = 0
                        for p in range(16):
                            pred = tr.logits(m, seq)[:, p].argmax(1)
                            seq[:, p - 16] = torch.where((jj == p) & clamp, aa[:, p - 16], pred)
                        fixed.append(seq[:, -16:] == aa[:, -16:])
                    return torch.cat(fixed)

                free, cue = consistent(False), consistent(True)
            assert torch.equal(error(free), j) and torch.equal(cue.all(1), (~ok).sum(1) <= 1)
            if k == "natural":
                assert np.array_equal(tr.arr(ok), orig["ok" + str(t)])
            for name, arr in [("ok", ok), ("free", free), ("cue", cue), ("flag", flag)]:
                record[name + str(t)] = tr.arr(arr)

        tr.train(m, z, r + 10, 32, 2e-5, cb)
        tr.save(target, **record)
        print(tag, k, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    m = tr.model(160)
    for r in range(101, 109):
        for s in ["cnn", "xsum", "dialog", "arxiv"]:
            run_format(m, s, r)
