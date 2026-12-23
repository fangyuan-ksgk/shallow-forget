"""Full-coverage checks and per-observation records, independent of GPU execution."""

from measure import *
import os
from scipy.stats import rankdata


def identity(run, r, z):
    work = Path(os.getenv("NEWS_DIR", root.parents[2] / "experiments" / "news"))
    pool = json.loads((work / "pool.json").read_text())
    known = json.loads((ref / "article_ids.json").read_text())
    rng = np.random.default_rng(int(run[1:3]))
    parts = []
    for split, count in [("train", 32), ("validation", 16)]:
        data = []
        for g, group in enumerate(pool[split]):
            assert [i[0] for i in group] == [i[0] for i in known[split][g]]
            data.extend(group[i] for i in rng.choice(len(group), count, replace=False))
        assert len({i[0] for i in data}) == 4 * count
        halves = [data[: 2 * count], data[2 * count :]]
        parts.extend(halves[::-1] if run[-1] == "1" else halves)
    a, b, v, w = parts
    assert len(set(i[0] for part in parts for i in part)) == 192
    for key, base in [("target", a), ("Btarget", b)]:
        assert all(len(row[1]) == 64 and len(row[2]) == 16 for row in base)
        np.testing.assert_array_equal(r[key], [row[2] for row in base])
    assert np.all(r["kl"] >= -1e-6) and np.isfinite(r["kl"]).all()
    np.testing.assert_array_equal(r["kl"].argmax(1), z["a80_kl"].argmax(1))
    np.testing.assert_allclose(r["kl"], z["a80_kl"], rtol=0, atol=1e-4)
    return a, b, v


def early():
    records = []
    rapid = []
    audit = []
    for run in runs:
        r = raw(run, "replay")
        z = np.load(ref / f"{run}.npz")
        a, b, v = identity(run, r, z)
        matrix = np.load(root.parent / "report2" / "results" / f"{run}_before.npz")["cos"]
        peak = r["peak"]
        p0 = np.exp(z["a0_nll"].astype(float))
        p1 = np.exp(z["a1_nll"].astype(float))
        q0 = np.exp(z["b0_nll"].astype(float))
        q1 = np.exp(z["b1_nll"].astype(float))
        bp = r["batch"]
        assert len(set(bp)) == 16
        for i, (aid, x, y) in enumerate(a):
            j = (p1[i] - p0[i]).argmax()
            records.append(
                [
                    run,
                    i,
                    aid,
                    j + 1,
                    y[j],
                    p0[i, j],
                    p1[i, j],
                    p1[i, j] - p0[i, j],
                    p1[i, j] <= p0[i, j],
                    peak[i] + 1,
                    abs(j - peak[i]),
                ]
            )
        matches = matrix[np.arange(64), peak][:, bp, :].max(0)
        q = q0[bp]
        delta = q - q1[bp]
        w = delta.argmax(1)
        for k, row in enumerate(bp):
            j = w[k]
            d = np.abs(np.log(q) - np.log(q[k, j]))
            d[np.arange(16), w] = np.inf
            l, m = np.unravel_index(d.argmin(), d.shape)
            rapid.append(
                [
                    run,
                    row,
                    b[row][0],
                    j + 1,
                    b[row][2][j],
                    q[k, j],
                    delta[k, j],
                    rankdata(-q[k])[j],
                    matches[k, j],
                    bp[l],
                    m + 1,
                    matches[l, m],
                    d[l, m],
                ]
            )
        identical = sum(i[1] == j[1] for i in a for j in b)
        audit.append(
            [
                run,
                len(a),
                len(b),
                len(v),
                len(set(i[0] for i in a)),
                r["target"].size,
                len(peak),
                identical,
                np.max(abs(z["a80_kl"] - r["kl"].clip(min=0))),
            ]
        )
    pd.DataFrame(
        audit,
        columns="run A B validation_A unique_A token_count keys identical_prompts max_KL_error".split(),
    ).to_csv(out / "audit.csv", index=False)
    pd.DataFrame(
        records,
        columns="run item article position token_id before_ppl after_ppl increase no_positive true_peak distance".split(),
    ).to_csv(out / "one_step.csv", index=False)
    pd.DataFrame(
        rapid,
        columns="run item article position token_id initial_ppl drop initial_rank max_cosine control_item control_slot control_cosine logppl_distance".split(),
    ).to_csv(out / "rapid.csv", index=False)


def verify(run, sc, y):
    r = raw(run, "replay")
    z = np.load(ref / f"{run}.npz")
    a, b, v = identity(run, r, z)
    p = raw(run, "probes")
    e = raw(run, "edits")
    archived = dict(np.load(root.parent / "report2" / "results" / f"{run}_before.npz"))
    icl = np.load(ref / f"check{run}.npz")["icl_true"]
    if "20" in sc:
        rep = raw(run, "solo")
        joint = raw(run, "joint")
        rep["base"] = raw(run, "check")["matched_base"]
    assert p["heads"].shape == (144, 64, 16) and e["A"].shape == (2, 64, 13, 16)
    for i in range(64):
        assert int(max(range(16), key=lambda j: z["a80_kl"][i, j])) == y[i]
        for j in range(16):
            vals = archived["cos"][i, j].ravel()
            assert (
                sc["2"][i, j] == max(vals)
                and sc["1"][i, j] == archived["incoming"].ravel()[vals.argmax()]
            )
            assert sc["17"][i, j] == max(p["heads"][:, i, j])
            assert np.isclose(sc["16"][i, j], icl[i, j], atol=1e-4)
            if 3 <= j <= 12:
                local = np.mean(
                    [
                        np.exp(float(e["A"][h, i, j, t])) - np.exp(float(z["a0_nll"][i, t]))
                        for h in range(2)
                        for t in range(j + 1, j + 4)
                    ]
                )
                assert np.isclose(local, sc["7"][i, j])
        if "20" in sc:
            assert np.array_equal(
                (rep["base"] == r["target"]).all(1), (joint["BaseA"] == r["target"]).all(1)
            )
            for j in range(16):
                gain = sum(
                    int(rep["pred"][i, j, k] == r["target"][i, k])
                    - int(rep["base"][i, k] == r["target"][i, k])
                    for k in range(16)
                    if k != j
                )
                assert abs(sc["20"][i, j] - gain / 15) < 1e-12
    return [row[0] for row in a]


if __name__ == "__main__":
    early()
