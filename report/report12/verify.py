"""Check outcomes independently of the paired analysis. Validate the theoretical one-cue criterion against decoding."""

from build import D, np, pd, zipfile, read, old, new

man = pd.read_csv(D / "manifest.csv")
assert len(man) == 3072 and man.tokens_sha256.is_unique
items = pd.read_csv(D / "items.csv.gz", low_memory=False)
style = pd.read_csv(D / "style_items.csv.gz")
assert len(items) == (32 * 4 * 2 * 64 + 88 * 16) * 3 and len(style) == 96 * 64 * 2
for v in [items, style]:
    keys = ["model", "source", "seed", "item", "donor", "step"]
    assert not v.duplicated(keys).any()
    assert v.groupby(keys[:4]).learned.nunique().eq(1).all()
    assert (v.lost == (v.first > 0)).all() and (v.lost == (v.depth > 0)).all()
    assert (v.rescue == (v.depth <= 1)).all()
    assert (v.deep == (v.damage_remaining > 0)).all()
    assert np.allclose(v.free_loss * 16, np.round(v.free_loss * 16))
    assert (v.loc[~v.lost, "free_loss"] == 0).all()
target = items[items.model.isin(["new160", "confirm"])]


def check(f, df, archive):
    seen = errors = 0
    for name in f.namelist():
        z = read(f, name[:-4])
        s, r, b = name[:-4].removeprefix("m160_").split("_")
        r = int(r)
        h = df[(df.source == s) & (df.seed == r) & (df.donor == b)]
        for step in ([8, 32] if archive == "format" else [1, 8, 32]):
            rows = h[h.step == step].sort_values("item")
            ok = z["ok" + str(step)]
            free = z["free" + str(step)]
            cue = z["cue" + str(step)]
            pre = z["pre"].all(1)
            assert np.array_equal(rows.learned, pre)
            assert np.array_equal(rows.depth, (~ok).sum(1))
            assert np.array_equal(rows.free_loss, (~free).mean(1))
            assert np.array_equal(rows.forced_loss, (~cue).mean(1))
            assert np.array_equal(rows.forced_gain, rows.free_loss - rows.forced_loss)
            for i, (a, b0, c) in enumerate(zip(ok, free, cue)):
                misses = np.flatnonzero(~a)
                if len(misses):
                    k = misses[0]
                    assert b0[:k].all() and not b0[k] and c[: k + 1].all()
                    if len(misses) > 1:
                        assert c[: misses[1]].all() and not c[misses[1]]
                else:
                    assert b0.all() and c.all()
                errors += int(c.all() != (len(misses) <= 1))
                seen += 1
            if step == 32 and archive != "format":
                for k, col in [
                    ("key", "param_loss"),
                    ("random", "random_loss"),
                    ("dense", "dense_loss"),
                ]:
                    assert np.array_equal(rows[col], (~z[k]).mean(1))
                slots = np.where(free.all(1), 0, (~free).argmax(1))
                assert (slots != z["random_slot"]).all()
    assert errors == 0
    return seen


with zipfile.ZipFile(D / "outcomes.zip") as f, zipfile.ZipFile(D / "format.zip") as h:
    assert (
        f.testzip() is None
        and h.testzip() is None
        and len(f.namelist()) == 88
        and len(h.namelist()) == 96
    )
    count = check(f, target, "source") + check(h, style, "format")
    assert count == 16512
# Recompute key contrasts by direct, unexpanded source averages.
c = pd.read_csv(D / "contrasts.csv")
for (m, t), g in items[items.learned].groupby(["model", "step"]):
    if m == "p160":
        assert len(g) == 488 * 4
    s = c[
        (c.model == m)
        & (c.step == t)
        & (c.cohort == "all")
        & (c.source == "all")
        & (c.contrast == "source")
    ].set_index("metric")
    for key, u in [("near", g[g.near]), ("far", g[~g.near])]:
        assert s.n.nunique() == 1 and s.n.iloc[0] == len(g[g.near])
        for metric in ["free_loss", "depth", "lost", "one", "similarity"]:
            assert abs(u[metric].mean() - s.at[metric, key]) < 1e-8
        assert abs(u.one.sum() / u.lost.sum() - s.at["single_given_loss", key]) < 1e-8
        if m in ["new160", "confirm"]:
            assert abs(u.forced_gain.sum() / u.free_loss.sum() - s.at["forced_fraction", key]) < 1e-8
assert np.allclose(c.delta, c.far - c.near, atol=1e-7)
print(
    "Verified 88 corpus branches, 96 marker branches, archive summaries and",
    count,
    "paired greedy/forced sequence evaluations.",
)
