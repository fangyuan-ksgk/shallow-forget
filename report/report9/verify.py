"""Independent checks of branch construction, item alignment, endpoints and comparisons."""

from pathlib import Path
import numpy as np, pandas as pd, io, zipfile, itertools

D = Path(__file__).resolve().parent


def read(f, k):
    with np.load(io.BytesIO(f.read(k + ".npz")), allow_pickle=False) as z:
        return dict(z)


data = pd.read_csv(D / "items.csv.gz", low_memory=False)
design = pd.read_csv(D / "overlap.csv.gz")
idcols = ["model", "source", "seed", "item", "step", "arm"]
assert len(data) == 92160 and not data.duplicated(idcols).any()
g = data[data.step == 32].groupby(["model", "source", "seed", "arm"])
assert g.size().eq(64).all()
audit = pd.read_csv(D / "audit.csv")
assert len(audit) == 416 and audit.max_kl_diff.max() < 1e-4
assert (
    audit.fresh_max.notna().sum() == 32
    and audit.fresh_changed.sum() == 0
    and audit.fresh_max.max() < 1e-4
)
expect = {
    "m160": "replay conflict alias fresh rotated change32 keep4 mix0 mix1".split(),
    "p160": "replay conflict alias foreign".split(),
}
by = data.set_index(["model", "source", "seed", "step", "arm"]).sort_index()
sources = ["cnn", "xsum", "dialog", "arxiv"]
seen = 0
changed = 0
with zipfile.ZipFile(D / "measurements.zip") as f, zipfile.ZipFile(
    D.parent / "report4/data/measurements.zip"
) as old:
    assert len(f.namelist()) == 416 and f.testzip() is None
    for p, s, r in itertools.product(expect, sources, range(101, 109)):
        stem = f"{p}_{s}_{r}"
        mode = "extended" if p == "m160" else "fixed"
        a = read(old, stem + "_initial")
        same = design[(design.source == s) & (design.seed == r) & (design.donor == s)].sort_values(
            "item"
        )
        near = sources[(sources.index(s) + 1) % 4]
        abroad = design[(design.source == s) & (design.seed == r) & (design.donor == near)].sort_values(
            "item"
        )
        reference = read(old, stem + "_own")
        # Same old reference probabilities across every intervention.
        for arm in expect[p]:
            z = read(f, stem + "_" + arm)
            np.testing.assert_allclose(z["before"], a["old"], rtol=0, atol=1e-4)
            assert np.array_equal(z["pre"], a["ok"])
            assert np.array_equal(z["mask"], same.mix0.values.astype(bool))
            mask = z["mask"] if arm == "mix0" else ~z["mask"]
            resp = np.zeros(64)
            if arm in ["conflict", "fresh", "rotated", "keep4"]:
                resp = same["diff_" + ("conflict" if arm == "fresh" else arm)].values
            if arm.startswith("mix"):
                resp = np.where(mask, 0, same.diff_conflict)
            assert np.array_equal(resp, z["diff"].astype(int) @ (2 ** np.arange(16)))
            expected = (
                (64 - abroad.same_aligned.values)
                if arm == "foreign"
                else (64 - same.same_aligned.values)
            )
            if arm in ["replay", "conflict", "keep4"]:
                expected = np.zeros(64)
            if arm == "change32":
                expected = same.half_changed.values
            assert np.array_equal(expected, z["qdiff"])
            if arm == "fresh":
                for t in [1, 8, 32]:
                    np.testing.assert_array_equal(z[f"ok{t}"], reference[f"ok{t}"])
                    np.testing.assert_allclose(z[f"kl{t}"], reference[f"kl{t}"], rtol=0, atol=1e-4)
            for t in (1, 8, 32):
                if arm.startswith("mix"):
                    parts = [by.loc[mode, s, r, t, k].set_index("item") for k in ("exposed", "heldout")]
                    v = pd.concat(
                        [parts[0].loc[np.flatnonzero(mask)], parts[1].loc[np.flatnonzero(~mask)]]
                    ).sort_index()
                else:
                    v = by.loc[mode, s, r, t, arm].sort_values("item")
                k = z[f"kl{t}"].astype(float)
                assert np.isfinite(k).all() and (k >= 0).all()
                assert np.array_equal(v.learned, np.logical_and.reduce(a["ok"], axis=1))
                assert np.array_equal(v.peak, np.argsort(-k, kind="stable", axis=1)[:, 0] + 1)
                np.testing.assert_allclose(v.share1, k[:, 0] / k.sum(1), rtol=1e-7)
                np.testing.assert_allclose(
                    v["drop"],
                    np.exp(-z["before"][:, 0].astype(float))
                    - np.exp(-z[f"loss{t}"][:, 0].astype(float)),
                    atol=2e-8,
                )
                for i, row in enumerate(z[f"ok{t}"]):
                    first = next((j for j, good in enumerate(row, 1) if not good), 0)
                    assert v["first"].iloc[i] == first
                if t == 32:
                    np.testing.assert_allclose(
                        v.q_gain,
                        np.exp(z["cue_after"][0].astype(float))
                        - np.exp(z["cue_before"][0].astype(float)),
                        atol=1e-8,
                    )
                    np.testing.assert_allclose(v.cue_loss, v["drop"] + v.q_gain, atol=1e-8)
                if arm in ["replay", "alias", "foreign", "change32"]:
                    np.testing.assert_array_equal(z[f"ok{t}"], z[f"adopt{t}"])
                seen += len(v)
assert seen == 79872
# Recompute contrasts independently as direct row-mean differences.
summary = pd.read_csv(D / "summary.csv")
contrasts = pd.read_csv(D / "paired.csv")
keys = ["model", "source", "step", "subset"]
s = summary.set_index(keys + ["arm"])
for row in contrasts.itertuples():
    k = tuple(getattr(row, f) for f in keys)
    val = lambda arm: s.at[k + (arm,), row.metric]
    if row.left == "interaction":
        v = val("conflict") - val("replay") - val("fresh") + val("alias")
    else:
        v = val(row.left) - val(row.right)
    assert abs(v - row.mean) < 1e-7
for m in ("fixed", "extended"):
    sub = data[(data.model == m) & data.learned & (data.step == 32)]
    tt = sub.groupby("arm").size()
    assert tt.nunique() == 1
    if m == "fixed":
        assert tt.iloc[0] == 488
    print(m, int(tt.iloc[0]), "pre-B exact answers")
for row in pd.read_csv(D / "positions.csv").query("position==1").itertuples():
    k = ("extended", "all", 32, row.subset, row.arm)
    for metric, col in [("kl1", "kl"), ("share1", "share"), ("peak1", "peaks"), ("bad1", "first")]:
        assert abs(s.at[k, metric] - getattr(row, col)) < 1e-8
print(
    "Verified input edits, 416 training branches, archived controls, first errors, positions, contrasts and 92,160 item-step records."
)
# The fixed controls came from earlier runs. Check every reused endpoint against free generation when available.
with zipfile.ZipFile(D.parent / "report4/data/measurements.zip") as old:
    for idx, src in enumerate(sources):
        for seed in range(101, 109):
            stem = f"p160_{src}_{seed}"
            init = read(old, stem + "_initial")
            for arm, key in [("fresh", "own"), ("crossfresh", sources[(idx + 1) % 4])]:
                z = read(old, stem + "_" + key)
                for step in (1, 8, 32):
                    d = by.loc["fixed", src, seed, step, arm].sort_values("item")
                    assert np.array_equal(d.learned, init["ok"].all(1))
                    assert np.array_equal(d.bad1, ~z[f"ok{step}"][:, 0])
                    assert np.array_equal(d.peak, 1 + z[f"kl{step}"].argmax(1))
                    np.testing.assert_allclose(
                        d.p_after, np.exp(-z[f"nll{step}"][:, 0].astype(float)), rtol=1e-7
                    )
                    if step > 1:
                        free = z[f"pred{step}"]
                        e = np.where(free.all(1), 0, (~free).argmax(1) + 1)
                        np.testing.assert_array_equal(d["first"], e)
a = summary.query("source=='all' & subset=='learned' & step==32").copy()
assert len(a) == 15 and set(a.n) == {488, 1855}
a["arm"] = pd.Categorical(
    a.arm,
    "replay conflict alias fresh rotated change32 keep4 exposed heldout foreign crossfresh".split(),
    ordered=True,
)
a = a.sort_values(["model", "arm"])
a[
    [
        "model",
        "arm",
        "n",
        "kl1",
        "rest",
        "share1",
        "peak1",
        "p_before",
        "p_after",
        "bad1",
        "exact",
        "target_rest",
        "b_right1",
        "b_acc",
        "b_learned",
    ]
].to_csv(D / "main.csv", index=False, float_format="%.9g")
print("All 64 archived controls matched. Compact main table written.")
for row in pd.read_csv(D / "source_contrast.csv").itertuples():
    k = ("fixed", row.source, row.step, row.subset)
    if row.step != 32 and row.source != "all":
        continue

    def statistic(arm):
        return s.at[k + (arm,), row.metric]

    natural = statistic("crossfresh") - statistic("fresh")
    held = statistic("foreign") - statistic("alias")
    assert abs(row.difference - natural + held) < 1e-7
print("Source contrasts agree with treatment means.")
