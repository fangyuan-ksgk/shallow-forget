from audit import *
from scipy.stats import spearmanr
import sys


def summarize(x, y, lower=False):
    x = np.asarray(x, dtype=float)
    rows = np.arange(len(y))
    mask = np.isfinite(x)
    key = y[:, None] == np.arange(16)
    eligible = mask[rows, y]
    winners = np.where(mask, -x if lower else x, -np.inf).argmax(1)
    return dict(
        n=int(eligible.sum()),
        other_n=int((mask & ~key).sum()),
        keys=x[key & mask].mean(),
        others=x[~key & mask].mean(),
        hits=int(((winners == y) & eligible).sum()),
        rate=(winners[eligible] == y[eligible]).mean(),
        mae=np.abs(winners[eligible] - y[eligible]).mean(),
    )


def aggregate(solo=True):
    early()
    frames = []
    summaries = []
    pred = []
    approximations = []
    checks = []
    for run in runs:
        sc, aux, y = compute(run, solo)
        ids = verify(run, sc, y)
        r = raw(run, "replay")
        p = raw(run, "probes")
        n = 64 * 16
        frame = pd.DataFrame(
            dict(
                run=run,
                item=np.repeat(np.arange(64), 16),
                article=np.repeat(ids, 16),
                position=np.tile(np.arange(1, 17), 64),
                token_id=r["target"].ravel(),
                KL=r["kl"].clip(min=0).ravel(),
                key=(y[:, None] == np.arange(16)).ravel(),
            )
        )
        frame = pd.concat(
            [frame, pd.DataFrame({k: x.ravel() for k, x in {**sc, **aux}.items()})], axis=1
        )
        frames.append(frame)
        for k, x in sc.items():
            result = summarize(x, y, k in low)
            checks.append(dict(run=run, idea=k, **result))
        for size in [32, 128]:
            for shortlist in [2, 8]:
                tag = f"approx{size}_{shortlist}"
                ix = p[tag]
                diff = np.abs(ix - y)
                approximations.append(
                    [
                        run,
                        size,
                        shortlist,
                        (ix == sc["2"].argmax(1)).mean(),
                        (diff == 0).mean(),
                        diff.mean(),
                        p[tag + "time"].item(),
                        p["exact_time"].item(),
                        size * 768 * 4 + 1024,
                    ]
                )
    table = pd.concat(frames, ignore_index=True)
    assert len(table) == 6144 and not table.duplicated(["run", "article", "position"]).any()
    table.to_csv(out / "tokens.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(
        approximations,
        columns="run clusters shortlist agree hit distance seconds exact_seconds index_bytes".split(),
    ).to_csv(out / "approximation.csv", index=False)
    full = pd.read_csv(out / "tokens.csv.gz", dtype={"article": str})
    assert full.key.sum() == 384 and (full.groupby(["run", "article"]).size() == 16).all()
    y = full.KL.to_numpy().reshape(-1, 16).argmax(1)
    assert np.array_equal(full.key.values.reshape(-1, 16).argmax(1), y)
    for k in [*sc, *aux]:
        x = full[k].to_numpy().reshape(-1, 16)
        result = summarize(x, y, k in low)
        if k in sc:
            a = full.loc[full.key, k].dropna()
            b = full.loc[~full.key, k].dropna()
            assert np.isclose(a.mean(), result["keys"]) and np.isclose(b.mean(), result["others"])
            # Independent per-highlight verification, retaining the original label.
            winners = []
            for i, label in enumerate(y):
                if not np.isfinite(x[i, label]):
                    continue
                opts = [j for j in range(16) if np.isfinite(x[i, j])]
                guess = (min if k in low else max)(opts, key=lambda j: x[i, j])
                winners.append(guess == label)
            assert np.isclose(np.mean(winners), result["rate"])
        summaries.append(dict(idea=k, **result))
        if k in ["12", "initial_entropy"]:
            summaries.append(dict(idea=k + "low", **summarize(x, y, True)))
    for records, file in [(checks, "by_run"), (summaries, "summary")]:
        df = pd.DataFrame(records)
        df.loc[df.idea.isin(na), ["hits", "rate", "mae"]] = np.nan
        df.to_csv(out / (file + ".csv"), index=False)
        if file == "summary":
            print(df.head(23).to_string(index=False))
    supports(full, y)


def matched(frame, k, groups):
    # Standardize non-key means to the key population in each matched stratum.
    a = frame.dropna(subset=[k]).groupby(groups + ["key"])[k].agg(["mean", "size"]).unstack()
    z = a.dropna()
    return [
        int(z["size"][True].sum()),
        *(np.average(z["mean"][b], weights=z["size"][True]) for b in [True, False]),
    ]


def supports(f, y):
    f = f.copy()
    extra = pd.DataFrame({"run": f.run, "position": f.position, "key": f.key})
    paths = [raw(r, "probes") for r in runs]
    for tag in ["32", "128"]:
        f["occ" + tag] = np.floor(np.log2(np.concatenate([p["occupancy" + tag].ravel() for p in paths])))
    alts = np.concatenate([p["split"].reshape(-1, 4) for p in paths])
    f["characters"] = alts[:, 1]
    f["cuts"] = alts[:, 2]
    f["frequency"] = np.floor(np.log2(f.groupby(["run", "token_id"]).position.transform("size")))
    matched_rows = []
    for k in [
        "4",
        "7",
        "8",
        "9",
        "10",
        "18",
        "key_edit",
        "query_edit",
        "A2",
        "A3",
        "B2",
        "B3",
        "Agap",
        "Bgap",
    ]:
        matched_rows.append([k, *matched(f, k, ["run", "position"])])
    for k, group in [
        ("14", ["position", "occ128"]),
        ("branch32", ["position", "occ32"]),
        ("19", ["characters", "cuts", "frequency"]),
    ]:
        matched_rows.append([k, *matched(f, k, group)])
    pd.DataFrame(matched_rows, columns=["idea", "matched_keys", "key", "nonkey"]).to_csv(
        out / "matched.csv", index=False
    )
    rows = []
    for k in ["logPPL", "initial_entropy", "rehearsal", "stepLoss"]:
        for label, col in [("observed", "5A"), ("restricted", "restricted_time")]:
            a = f.dropna(subset=[col])
            rows.append(
                [k, label, len(a), spearmanr(a[k], a[col] if col == "5A" else -a[col]).statistic]
            )
    pd.DataFrame(rows, columns=["metric", "timing", "n", "rho"]).to_csv(out / "failure.csv", index=False)
    rows = []
    for name in f:
        if not name.startswith("recall_"):
            continue
        k = name[7:]
        z = f.dropna(subset=[name]).copy()
        if k.startswith("skip"):
            z = z[z.position - int(k[4:]) != np.repeat(y + 1, 16)[z.index]]
        for group, df in [
            ("all", z),
            ("small", z[z["prob_" + k].abs() < 0.05]),
            ("large", z[z["prob_" + k].abs() >= 0.05]),
        ]:
            for key, g in df.groupby("key"):
                rows.append([k, group, key, len(g), g[name].mean(), g["prob_" + k].mean()])
    pd.DataFrame(rows, columns="edit effect key n recall_drop probability_drop".split()).to_csv(
        out / "variants.csv", index=False
    )
    rows = []
    for k in [c for c in f if c.startswith("recall_skip")]:
        dist = int(k[11:])
        z = f[f.position - dist != np.repeat(y + 1, 16)]
        rows.append([dist, *matched(z, k, ["run", "position"])])
    pd.DataFrame(rows, columns="distance matched_keys key nonkey".split()).to_csv(
        out / "skip_matched.csv", index=False
    )


def joint_results():
    records = []
    for run in runs:
        z = raw(run, "joint")
        assert sorted(z["schedule"].ravel()) == list(range(64))
        for name in [
            "Base",
            "Key",
            "Random101",
            "Random102",
            "Random103",
            "Full",
            "Rank1",
            "Rank2",
            "Rank3",
            "Rank4",
        ]:
            pair = {}
            for subset in ["A", "V"]:
                pred = z[name + subset]
                truth = z[subset]
                base = z["Base" + subset]
                assert pred.shape == truth.shape
                pair[subset + "exact"] = (pred == truth).all(1).mean() * 100
                pair[subset + "gain"] = pair[subset + "exact"] - (base == truth).all(1).mean() * 100
            if name.startswith("Random"):
                mask = np.ones((64, 16), bool)
                mask[np.arange(64), z["Keyidx"]] = False
                mask[np.arange(64), z[name + "idx"]] = False
                assert (mask.sum(1) == 14).all()
                for strategy in ("Key", name):
                    gain = (z[strategy + "A"] == z["A"]).astype(float) - (z["BaseA"] == z["A"]).astype(
                        float
                    )
                    pair["Key14" if strategy == "Key" else "Random14"] = gain[mask].mean() * 100
            records.append(dict(run=run, strategy=name, **pair))
    pd.DataFrame(records).to_csv(out / "repair.csv", index=False)


if __name__ == "__main__":
    aggregate("--pre" not in sys.argv)
    if "--pre" not in sys.argv:
        joint_results()
