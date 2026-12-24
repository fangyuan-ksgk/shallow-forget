"""Assemble item outcomes from archived transfer runs and new summary branches."""

from pathlib import Path
import os, io, zipfile, sys
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent
root = Path(os.environ.get("DEPTH_DIR", D.parents[2] / "night/depth"))
old = ["cnn", "xsum", "dialog", "arxiv"]
new = ["samsum", "billsum", "pubmed"]


def read(f, k):
    with np.load(io.BytesIO(f.read(k + ".npz"))) as z:
        return dict(z)


def pack():
    files = [root / "scores" / f"{s}_{r}_{b}.npz" for r in range(201, 209) for s in new for b in new]
    files += [
        root / "scores" / f"samsum_{r}_{b}.npz" for r in range(209, 217) for b in ["samsum", "pubmed"]
    ]
    assert len(files) == 88 and all(p.is_file() for p in files)
    with zipfile.ZipFile(D / "outcomes.zip", "w") as arc:
        for p in files:
            arc.writestr(zipfile.ZipInfo(p.name), p.read_bytes())


def first(ok):
    return np.where(ok.all(1), 16, (~ok).argmax(1))


def common(m, s, r, b, t, pre, hit, free, kl, cos):
    n = len(hit)
    assert hit.shape == free.shape == (n, 16) and np.array_equal(first(hit), first(free))
    key = first(hit)
    wrong = (~hit).sum(1)
    assert (wrong <= 16).all() and np.isfinite(kl).all()
    after = hit.copy()
    after[np.arange(n), np.minimum(key, 15)] = True
    post = first(after)
    return dict(
        model=m,
        source=s,
        seed=r,
        donor=b,
        step=t,
        item=np.arange(n),
        learned=pre.all(1),
        near=s == b,
        similarity=cos.mean(1),
        lost=key < 16,
        first=np.where(key < 16, key + 1, 0),
        at1=key == 0,
        before_prefix=key,
        post_prefix=post,
        extra_prefix=np.maximum(post - key - 1, 0),
        free_loss=1 - free.mean(1),
        depth=wrong,
        damage_remaining=np.maximum(wrong - 1, 0),
        one=wrong == 1,
        deep=wrong >= 2,
        rescue=wrong <= 1,
        hit_loss=wrong / 16,
        kl=kl.sum(1),
        kl1=kl[:, 0],
        later_kl=kl[:, 1:].sum(1),
        share1=kl[:, 0] / kl.sum(1),
    )


def archive():
    tables = []
    with zipfile.ZipFile(D.parent / "report4/data/measurements.zip") as f:
        for model in ["p160", "p70"]:
            for s in old:
                for r in range(101, 109):
                    tag = f"{model}_{s}_{r}"
                    a = read(f, tag + "_initial")
                    for b in old:
                        k = tag + "_" + ("own" if b == s else b)
                        z = read(f, k)
                        for t in [8, 32, 80]:
                            v = common(
                                model,
                                s,
                                r,
                                b,
                                t,
                                a["ok"],
                                z[f"ok{t}"],
                                z[f"pred{t}"],
                                z[f"kl{t}"],
                                z["cos"],
                            )
                            if (
                                model == "p160"
                                and t == 32
                                and (b == s or b == old[(old.index(s) + 1) % 4])
                            ):
                                solo = read(f, k + "_32_solo")
                                j = first(solo["base"])
                                q = np.where(j == 16, 0, j)
                                pred = solo["ok"][np.arange(64), q]
                                assert np.array_equal(j, first(z["pred32"]))
                                drop = ~np.eye(16, dtype=bool)[q]
                                others = lambda x: (x & drop).sum(1) / 15
                                v.update(
                                    param_loss=1 - pred.mean(1),
                                    param_exact=pred.all(1),
                                    param_net=others(pred) - others(solo["base"]),
                                    param_base=1 - solo["base"].mean(1),
                                    param_slot=np.where(j < 16, j + 1, 0),
                                )
                            tables.append(pd.DataFrame(v))
    return pd.concat(tables, ignore_index=True)


def fresh(preview=False):
    tables = []
    f = None if preview else zipfile.ZipFile(D / "outcomes.zip")
    for r in range(201, 217):
        donors = new if r <= 208 else ["samsum", "pubmed"]
        for s in (new if r <= 208 else ["samsum"]):
            if preview and not all((root / "scores" / f"{s}_{r}_{b}.npz").exists() for b in donors):
                continue
            for b in donors:
                tag = f"{s}_{r}_{b}"
                z = read(f, tag) if f else dict(np.load(root / "scores" / (tag + ".npz")))
                for t in [1, 8, 32]:
                    free = z[f"free{t}"]
                    cue = z[f"cue{t}"]
                    j = first(free)
                    v = common(
                        "new160" if r <= 208 else "confirm",
                        s,
                        r,
                        b,
                        t,
                        z["pre"],
                        z[f"ok{t}"],
                        free,
                        z[f"kl{t}"],
                        z["top"][:, 0].reshape(16, 16),
                    )
                    assert np.array_equal(v["post_prefix"], first(cue))
                    keep = ~np.eye(16, dtype=bool)[np.minimum(j, 15)]
                    v.update(
                        a_steps=len(z["history"]) * 8,
                        flag=z[f"flag{t}"],
                        forced_loss=1 - cue.mean(1),
                        forced_net=((cue.astype(int) - free.astype(int)) * keep).sum(1) / 15,
                        forced_gain=cue.mean(1) - free.mean(1),
                        target_support=z["agree"].reshape(16, 16, 8).mean((1, 2)),
                        lexical_support=(z["bcount"] > 0).mean(1),
                        conflict=(z["top"] * ~z["agree"]).reshape(16, 16, 8).mean((1, 2)),
                    )
                    if t == 32:
                        pred = z["key"]
                        rand = z["random"]
                        dense = z["dense"]
                        both = keep & ~np.eye(16, dtype=bool)[z["random_slot"]]
                        v.update(
                            param_loss=1 - pred.mean(1),
                            param_exact=pred.all(1),
                            param_net=((pred.astype(int) - free.astype(int)) * keep).sum(1) / 15,
                            param_base=1 - free.mean(1),
                            random_loss=1 - rand.mean(1),
                            random_exact=rand.all(1),
                            dense_loss=1 - dense.mean(1),
                            dense_exact=dense.all(1),
                            key_minus_random=((pred.astype(int) - rand.astype(int)) * both).sum(1) / 14,
                            b_acc=z["before_B"].mean(),
                            b_shift=z["key_B"].mean() - z["before_B"].mean(),
                        )
                    tables.append(pd.DataFrame(v))
    if f:
        f.close()
    return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    if "--pack" in sys.argv:
        pack()
    df = pd.concat([archive(), fresh()], ignore_index=True)
    df.to_csv(
        D / "items.csv.gz", index=False, float_format="%.11g", compression={"method": "gzip", "mtime": 0}
    )
