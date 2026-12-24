from build import *


def pack_style():
    files = [
        root / "format" / f"m160_{s}_{r}_{k}.npz"
        for s in old
        for r in range(101, 109)
        for k in ["front", "back", "natural"]
    ]
    assert all(p.is_file() for p in files)
    with zipfile.ZipFile(D / "format.zip", "w") as f:
        for p in files:
            f.writestr(zipfile.ZipInfo(p.name), p.read_bytes())


def style(preview=False):
    f = None if preview else zipfile.ZipFile(D / "format.zip")
    rows = []
    for s in old:
        for r in range(101, 109):
            tag = f"m160_{s}_{r}_"
            if preview and not (root / "format" / (tag + "natural.npz")).exists():
                continue
            for k in ["front", "back", "natural"]:
                z = read(f, tag + k) if f else dict(np.load(root / "format" / (tag + k + ".npz")))
                for t in [8, 32]:
                    ok = z["ok" + str(t)]
                    free = z["free" + str(t)]
                    cue = z["cue" + str(t)]
                    wrong = (~ok).sum(1)
                    assert (first(ok) == first(free)).all()
                    assert np.array_equal(cue.all(1), wrong <= 1)
                    rows.append(
                        pd.DataFrame(
                            dict(
                                model="style",
                                seed=r,
                                step=t,
                                source=s,
                                donor=k,
                                item=np.arange(64),
                                learned=z["pre"].all(1),
                                lost=wrong > 0,
                                near=k == "back",
                                first=np.where(wrong > 0, first(ok) + 1, 0),
                                at1=~ok[:, 0],
                                similarity=z["top"].mean(1),
                                free_loss=1 - free.mean(1),
                                forced_loss=1 - cue.mean(1),
                                forced_gain=cue.mean(1) - free.mean(1),
                                forced_net=((cue.astype(int) - free.astype(int)).sum(1) - (wrong > 0))
                                / 15,
                                depth=wrong,
                                damage_remaining=np.maximum(0, wrong - 1),
                                one=wrong == 1,
                                deep=wrong >= 2,
                                rescue=wrong <= 1,
                                flag=z["flag" + str(t)],
                            )
                        )
                    )
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    if "--pack" in sys.argv:
        pack_style()
    style().to_csv(
        D / "style_items.csv.gz",
        index=False,
        float_format="%.11g",
        compression={"method": "gzip", "mtime": 0},
    )
