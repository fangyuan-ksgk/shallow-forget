"""Reconcile the adaptive and cross-domain tables against their original arrays."""

from verify import *


def check():
    z = ZipFile(root / "data" / "measurements.zip")
    files = set(z.namelist())
    results = pd.read_csv(root / "replay.csv")
    evidence = []
    audits = []
    for x in files:
        if not x.endswith(".npz"):
            continue
        bits = x[:-4].split("_")
        tag, c, s, b = bits[:4]
        model = {"p160": "160M", "m160": "160M + A", "p70": "70M"}[tag]
        info = dict(model=model, seed=int(s), corpus=c, branch="own" if b == "own" else "cycle")
        if len(bits) == 4 and b in domains:
            g = read(z, x[:-4])
            err = abs(g["audit32"] - g["kl32"]).max()
            assert err < 1e-4 and np.array_equal(g["kl32"].argmax(1), g["audit32"].argmax(1))
            audits.append(
                dict(model=model, seed=s, corpus=c, incoming=b, max_error=err, verified_labels=64)
            )
        if not x.endswith("_joint.npz"):
            continue
        dose = bits[4]
        key = "_".join(bits[:3])
        j = read(z, x[:-4])
        a = read(z, key + "_initial")
        stage = read(z, key + "_" + b)
        assert np.array_equal(j["base_a"], stage["pred" + dose])
        assert np.array_equal(j["peak_idx"], stage["kl" + dose].argmax(1))
        assert np.array_equal(j["post_idx"], stage["nll" + dose].argmax(1))
        assert np.array_equal(j["error_idx"], np.argmin(stage["ok" + dose], 1))
        if b != "own":
            assert b == domains[(domains.index(c) + 1) % 4]
        for order in j["schedule"]:
            assert np.array_equal(np.sort(order.ravel()), np.arange(64))
        extra = x.replace("joint", "equal")
        if extra in files:
            q = read(z, extra[:-4])
            assert np.array_equal(q["schedule"], j["schedule"])
            for no in range(3):
                draw = np.random.default_rng(int(s) + 12001 + no * 2222).integers(16, size=(4, 4))
                assert np.array_equal(q[f"equal{no}_draw"], draw)
            for k in ("peak", "post", "error"):
                plan = q[f"adaptive_{k}_plan"]
                assert (
                    plan.shape == (4, 64)
                    and plan.min() >= 0
                    and plan.max() < 16
                    and np.array_equal(plan[0], j[k + "_idx"])
                )
                for split in "abv":
                    assert np.array_equal(j[k + "1_" + split], q["adaptive_" + k + "1_" + split])
            j.update(q)
        extra = x.replace("joint", "ranked")
        if extra in files:
            q = read(z, extra[:-4])
            assert np.array_equal(q["schedule"], j["schedule"])
            for k, h in [("rank1", "icl"), ("rank2", "cloud")]:
                if np.array_equal(q[k + "_idx"], j[h + "_idx"]):
                    for p in (1, 4):
                        for split in "abv":
                            assert np.array_equal(q[f"{k}{p}_{split}"], j[f"{h}{p}_{split}"])
            j.update(q)
        lost = a["ok"].all(1) & ~j["base_a"].all(1)
        for name, array in j.items():
            if not name.endswith(("1_a", "4_a")):
                continue
            rule = name[:-3]
            passes = int(name[-3])
            if rule.startswith("rand"):
                rule = "random"
            if rule.startswith("equal"):
                rule = "equal"
            record = dict(
                **info,
                dose=int(dose),
                passes=passes,
                rule=rule,
                recovered=float((array.all(1) & lost).sum()) / 64,
                lost=lost.mean(),
            )
            for split in "abv":
                p = j[name[:-1] + split]
                base = j["base_" + split]
                record[split + "_token"] = p.mean() - base.mean()
                record[split + "_exact"] = p.all(1).mean() - base.all(1).mean()
            evidence.append(record)
    df = pd.DataFrame(evidence)
    cols = ["model", "dose", "branch", "passes", "rule"]
    fields = ["a_token", "b_token", "v_token", "a_exact", "b_exact", "v_exact", "recovered", "lost"]
    runs = df.groupby(cols + ["seed", "corpus"])[fields].mean().reset_index()
    groups = runs.groupby(cols)
    complete = groups.mean(numeric_only=True).loc[groups.size() == 32].sort_index()
    published = results[results.domain == "all"].set_index(cols).sort_index()
    assert published.index.equals(complete.index)
    for field in fields:
        np.testing.assert_allclose(
            complete[field] * (2048 if field in ("recovered", "lost") else 1),
            published[field],
            rtol=1e-8,
            atol=1e-10,
        )
    if audits:
        pd.DataFrame(audits).sort_values(["model", "corpus", "seed", "incoming"]).to_csv(
            root / "cross_audit.csv", index=False
        )
    print(
        "Verified",
        len(complete),
        "pooled joint rows,",
        64 * len(audits),
        "additional cross-source KL peaks.",
    )


if __name__ == "__main__":
    check()
