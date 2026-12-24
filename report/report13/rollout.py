"""Verify the last-error identity and score actual free trajectories."""

from analyze import D, old, np, pd, zipfile, weights, bounds, first, read


def main():
    blocks = []
    with zipfile.ZipFile(D.parent / "report4/data/measurements.zip") as raw, zipfile.ZipFile(
        D / "decoded.zip"
    ) as z:
        assert len(z.namelist()) == 64
        for tag in sorted(z.namelist()):
            stem = tag[:-4]
            _, s, r, b = stem.split("_")
            assert b in ["own", old[(old.index(s) + 1) % 4]]
            pre = read(raw, stem.rsplit("_", 1)[0] + "_initial")["ok"].all(1)
            d = read(z, stem)
            post = read(raw, stem)
            ok = post["ok32"]
            assert np.array_equal(d["hit0"], post["pred32"])
            for k in range(16):
                hit = d[f"hit{k}"]
                assert hit.shape == (64, 16 - k)
                assert np.array_equal(first(hit), first(ok[:, k:]))
                assert np.array_equal(hit.all(1), ok[:, k:].all(1))
                data = dict(
                    source=s,
                    seed=int(r),
                    arm="own" if b == "own" else "cross",
                    item=np.arange(64),
                    learned=pre,
                    lost=~ok.all(1),
                    at1=~ok[:, 0],
                    k=k,
                    flag=d[f"flag{k}"],
                    acc=hit.mean(1),
                    exact=hit.all(1),
                    next=hit[:, 0],
                    tf=ok[:, k:].mean(1),
                )
                if k <= 8:
                    data.update(
                        tail=hit[:, -8:].mean(1),
                        tail_exact=hit[:, -8:].all(1),
                        base=d["hit0"][:, -8:].mean(1),
                    )
                if k in [1, 4, 8]:
                    fake = d[f"swap{k}"]
                    eq = d[f"same{k}"]
                    assert np.array_equal(hit[eq], fake[eq])
                    data.update(same=eq.astype(float), swap=fake[:, -8:].mean(1), swap_exact=fake.all(1))
                blocks.append(pd.DataFrame(data))
    a = pd.concat(blocks, ignore_index=True)
    print("direct comparisons", len(a), "shape flags", a.flag.sum())
    a = a[a.learned]
    assert len(a) == 2 * 488 * 16
    results = []
    for (arm, k), v in a.groupby(["arm", "k"]):
        for name, x in [
            ("all", v),
            ("lost", v[v.lost]),
            ("first1", v[v.at1]),
            ("distinct_lost", v[(v.same == 0) & v.lost]),
        ]:
            if not len(x):
                continue
            row = dict(arm=arm, k=k, subset=name, n=len(x))
            for m in [
                "acc",
                "exact",
                "next",
                "tf",
                "tail",
                "tail_exact",
                "base",
                "same",
                "swap",
                "swap_exact",
            ]:
                row[m] = x[m].mean()
            if k <= 8:
                for key, ref in [("gain", "base"), ("control", "swap")]:
                    if x[ref].isna().any():
                        continue
                    g = (x["tail"] - x[ref]).groupby(x.seed).agg(["sum", "size"])
                    c, w = weights(len(g))
                    row[key] = (x["tail"] - x[ref]).mean()
                    row[key + "_lo"], row[key + "_hi"] = bounds(
                        (c @ g["sum"].values) / (c @ g["size"].values), w
                    )
            results.append(row)
    pd.DataFrame(results).to_csv(D / "rollout.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
