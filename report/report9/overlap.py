"""Separate source overlap from prompt identity. The --prepare option needs Report 4 local inputs."""

from analyze import *
from collections import Counter


def token_stats(path):
    z = np.load(path)
    manifest = pd.read_csv(ROOT.parent / "report4/data/manifest.csv")
    sets = {}
    for src, r, part in itertools.product(sources, seeds, ["A", "B1", "B2"]):
        v = z[f"{src}{r}_{part}"]
        h = manifest[
            (manifest.corpus == src) & (manifest.seed == r) & (manifest.split == part)
        ].sort_values("item")
        assert len(h) == 64 and v.shape == (64, 80)
        for row, ref in zip(v, h.tokens_sha256):
            assert hashlib.sha256(row.astype("<i4").tobytes()).hexdigest() == ref
        sets[src, r, part] = v
    for sl in [slice(0, 64), slice(64, 80)]:
        assert len({tuple(row[sl]) for v in sets.values() for row in v}) == len(sets) * 64
    records = []
    for src, r in itertools.product(sources, seeds):
        a = sets[src, r, "A"]
        mask = np.random.default_rng(r + 9001).permutation(64) < 32
        for donor in sources:
            b = sets[donor, r, "B1"]
            docs = [Counter(x) for x in b[:, :64]]
            for i, (old, new) in enumerate(zip(a, b)):
                count = Counter(old[:64])
                common = [(count & x).total() / 64 for x in docs]
                y = old[64:]
                rec = dict(
                    source=src,
                    seed=r,
                    item=i,
                    donor=donor,
                    first_count=int((b[:, 64] == y[0]).sum()),
                    a_first_count=int((a[:, 64] == y[0]).sum()),
                    any_count=int((b[:, 64:] == y[0]).sum()),
                    prompt_overlap=common[i],
                    best_overlap=max(common),
                    same_aligned=int((old[:64] == new[:64]).sum()),
                    first_change=int(np.flatnonzero(y != new[64:])[0] + 1),
                    mix0=int(mask[i]),
                )
                if src == donor:
                    for k, w in [
                        ("conflict", new[64:]),
                        ("keep4", np.r_[y[:4], new[68:]]),
                        ("rotated", b[i - 1, 64:]),
                    ]:
                        rec["diff_" + k] = sum(1 << q for q in np.flatnonzero(y != w).tolist())
                    rec["half_changed"] = int((old[:32] != new[:32]).sum())
                records.append(rec)
    pd.DataFrame(records).to_csv(
        ROOT / "overlap.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


def test():
    overlap = pd.read_csv(ROOT / "overlap.csv.gz")
    assert len(overlap) == 8192 and overlap.same_aligned.max() < 64
    store = []
    with zipfile.ZipFile(ROOT.parent / "report4/data/measurements.zip") as f:
        for (s, r), sub in overlap.groupby(["source", "seed"]):
            tag = f"p160_{s}_{r}"
            a = load(f, tag + "_initial")
            pieces = []
            for d, g in sub.groupby("donor"):
                z = load(f, tag + "_" + ("own" if d == s else d))
                n = g.sort_values("item").copy()
                n["learned"] = a["ok"].all(1)
                n["peak1"] = (z["kl32"].argmax(1) == 0).astype(float)
                n["bad1"] = (~z["ok32"][:, 0]).astype(float)
                n["kl1"] = z["kl32"][:, 0].astype(float)
                pieces.append(n)
            v = pd.concat(pieces)
            same = v[v.donor == s]
            other = v[v.donor != s]
            merged = other.merge(
                same,
                on=["source", "seed", "item", "learned"],
                suffixes=("_other", "_same"),
                validate="many_to_one",
            )
            store.append(merged)
    z = pd.concat(store)
    rows = []
    for label, sel in [("all", z), ("learned", z[z.learned])]:
        for flag, g in [
            ("all", sel),
            ("absent_both", sel[(sel.first_count_other == 0) & (sel.first_count_same == 0)]),
            ("present_same_only", sel[(sel.first_count_other == 0) & (sel.first_count_same > 0)]),
        ]:
            for k in ["peak1", "bad1", "kl1", "prompt_overlap", "best_overlap", "first_count"]:
                diff = g[k + "_other"] - g[k + "_same"]
                den = diff.groupby(g.seed).size().reindex(seeds, fill_value=0)
                means = diff.groupby(g.seed).sum().reindex(seeds, fill_value=0)
                lo, hi = interval(means.values, den.values)
                rows.append(
                    dict(
                        subset=label,
                        condition=flag,
                        pairs=len(g),
                        items=len(g.drop_duplicates(["source", "seed", "item"])),
                        metric=k,
                        same=g[k + "_same"].mean(),
                        cross=g[k + "_other"].mean(),
                        gap=diff.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(ROOT / "support.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        token_stats(Path(os.getenv("NIGHT_DIR", ROOT.parents[2] / "night")) / "sets.npz")
    test()
