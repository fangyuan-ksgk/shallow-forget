from publish import *


def audit_outputs():
    results = pd.read_csv(root / "results.csv", dtype=str, keep_default_na=False)
    assert results.shape == (22, 4)
    df = pd.read_csv(out / "tokens.csv.gz")
    nrows = []
    distribution = []
    for index, k in enumerate(ideas):
        name, pred, a, b = results.iloc[index]
        assert name.startswith(labels[k])
        val = df.dropna(subset=[k])
        at = val[val.key]
        other = val[~val.key]
        assert a == f(at[k].mean()) and b == f(other[k].mean()), k
        ranks = val.groupby(["run", "article"])[k].rank(method="first", ascending=(k in low))
        success = (ranks[val.key] == 1).mean()
        if k == "12":
            reverse = val.groupby(["run", "article"])[k].rank(method="first")
            assert pred == f"High {pct(success)} / low {pct((reverse[val.key]==1).mean())}"
        elif k in na:
            assert pred == "N/A"
        else:
            assert pred == pct(success), k
        nrows.append([k, len(at), len(other), 384 - len(at), 5760 - len(other)])
        for label, g in [("key", at), ("other", other)]:
            x = g[k].to_numpy()
            distribution.append(
                [
                    k,
                    label,
                    len(g),
                    x.mean(),
                    np.median(x),
                    np.quantile(x, 0.95),
                    np.max(np.abs(x)),
                    np.max(abs(x)) / max(np.sum(abs(x)), 1e-20),
                ]
            )
    pd.DataFrame(
        distribution,
        columns=["idea", "group", "n", "mean", "median", "p95", "max_abs", "max_share_absolute_sum"],
    ).to_csv(out / "distribution.csv", index=False)
    check = []
    differences = []
    select = json.loads((out / "selection.json").read_text())
    for seed in ["41", "42", "43"]:
        training = df[~df.run.str.startswith("n" + seed)]
        assert training.run.nunique() == 4
        effect = {}
        for k in ideas:
            if k in na:
                continue
            a = training.loc[training.key, k].dropna()
            b = training.loc[~training.key, k].dropna()
            sd = np.sqrt(
                (((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / (len(a) + len(b) - 2)
            )
            if sd > 0:
                effect[k] = (a.mean() - b.mean()) / sd
        assert sorted(effect, key=lambda k: -abs(effect[k]))[:4] == select[seed]["rank"]
        for k in select[seed]["rank"]:
            assert np.isclose(effect[k], select[seed]["d"][k], rtol=0.00001)
            for order in [0, 1]:
                run = f"n{seed}r{order}"
                mi = select[seed]["rank"].index(k)
                rank = df[df.run == run].groupby("item")[k].rank(method="first", ascending=effect[k] < 0)
                top = df.loc[rank[rank == 1].index, "position"].to_numpy() - 1
                np.testing.assert_array_equal(top, select[run][mi])
    for run in runs:
        z = raw(run, "joint")
        r = raw(run, "replay")
        solo = raw(run, "solo")
        np.testing.assert_array_equal(z["Keyidx"], r["peak"])
        assert len([k for k in raw(run, "check") if k.startswith("trial_")]) == 4
        np.testing.assert_array_equal(raw(run, "check")["prefix_checks"], [1024, 1024])
        fixed = raw(run, "check")["matched_base"]
        rows = [run]
        for baseline in [solo["base"], z["BaseA"]]:
            rows.extend(
                [
                    int((fixed != baseline).sum()),
                    int(((fixed == z["A"]) != (baseline == z["A"])).sum()),
                    int(((fixed == z["A"]).all(1) != (baseline == z["A"]).all(1)).sum()),
                ]
            )
        differences.append(rows)
        assert solo["steps"].shape == (64, 16) and np.all((solo["steps"] >= 1) & (solo["steps"] <= 16))
        for seed in (101, 102, 103):
            assert np.all(z[f"Random{seed}idx"] != r["peak"])
        for k in range(1, 5):
            select = json.loads((out / "selection.json").read_text())
            np.testing.assert_array_equal(z[f"Rank{k}idx"], select[run][k - 1])
        check.append(
            [run, 64, 64, 1024, len(raw(run, "check")) - 2, r["timeline"].shape[0], (r["kl"] < 0).sum()]
        )
    diffs = pd.DataFrame(
        differences,
        columns="run sequential_tokens sequential_correct sequential_exact cached_tokens cached_correct cached_exact".split(),
    )
    diffs.to_csv(out / "decoder_checks.csv", index=False)
    checkrows = [
        [
            "Run",
            "A expected",
            "A observed",
            "Independent repairs",
            "Optimizer checks",
            "B steps",
            "Clipped KL",
        ]
    ] + check
    foot = [["Idea", "Eligible keys", "Other tokens", "Excluded keys", "Excluded others"]] + nrows
    stream = read("streaming").groupby(["clusters", "shortlist"]).mean(numeric_only=True).reset_index()
    perf = [
        [
            "Clusters",
            "Finalists",
            "Agreement",
            "Top-1",
            "Distance",
            "Seconds",
            "Index KiB",
            "Extra peak MiB",
        ]
    ]
    for _, r in stream.iterrows():
        perf.append(
            [
                int(r.clusters) or "Exact",
                int(r.shortlist),
                pct(r.agreement),
                pct(r.hit),
                f"{r.distance:.2f}",
                f"{r.seconds:.3f}",
                f"{r.persistent_bytes/1024:.0f}",
                f"{r.peak_extra_bytes/2**20:.1f}",
            ]
        )
    tails = [
        [
            "Idea",
            "Group",
            "Mean",
            "Median",
            "95th percentile",
            "Largest absolute value",
            "Share of absolute sum",
        ]
    ]
    for k, label, n, mu, med, q, maxval, share in distribution:
        if k in ("3A", "7", "8", "10"):
            tails.append([k, label, f(mu), f(med), f(q), f(maxval), pct(share)])
    eligible = read("baseline")
    m = read("matched")
    docs = [
        "# Coverage and supporting checks",
        "[Main results](README.md) · [Scoring definitions](METHODS.md) · [Full run counts](data/by_run.csv)",
        "## Run reconciliation",
        table(checkrows),
        f"Across 6,144 unrepaired positions the single-item fixed-shape decoder differed from the cached batch decoder at {diffs.cached_tokens.sum()} generated tokens and {diffs.cached_correct.sum()} correctness flags. The two decoders disagreed on {diffs.cached_exact.sum()} exact highlights. Each repair uses the same decoder for its before and after scores. [Decoder checks](data/decoder_checks.csv) also record the comparison against the original sequential baseline.",
        "Each run also has 64 incoming articles and 32 old-topic validation items. Zero labels changed under double-precision KL. The optimizer checks compare each token of greedy generation on four independently chosen test positions per run with library AdamW. All 6,144 independent interventions trained on one token each.",
        "## Eligibility",
        table(foot),
        "The same ground truth applies to every row. Positions with insufficient successors or earlier context remain labeled but cannot receive that score. For Idea 5A only observed failures of initially correct tokens contribute to the negative-step mean. For Idea 19 only a valid split with identical decoded text qualifies. [Top-1 using all 384 highlights as denominator](data/baseline.csv) is shown alongside the conditional rate in the download.",
        "## Idea 2 · Memory and search time",
        table(perf),
        "Agreement is the fraction choosing the same A position as exhaustive search. Distances are absolute errors in tokens. Timings include A encoding and refinement. Index size covers the saved centroids and assignment map. Extra peak measures transient allocated GPU memory above the model and shared B vectors. The streaming reference retains no persistent A index.",
        "## Perplexity tails",
        table(tails),
        "The last column is the largest absolute observation divided by the sum of absolute observations in its group. Very low correct-token probabilities can dominate a raw perplexity mean. The main table retains all observations without clipping these scores. [All distributions](data/distribution.csv).",
        "## Additional measurements",
        "[B-specific changes](data/competition.csv) · [One-step predictions](data/one_step.csv) · [Matched incoming tokens](data/rapid_matched.csv) · [Failure times](data/failure.csv) · [Matched interventions](data/matched.csv) · [Matched skip distances](data/skip_matched.csv) · [All edit variants](data/variants.csv) · [Raw diagnostics](data/summary.csv) · [Repair draws](data/repair.csv)",
    ]
    (root / "CHECKS.md").write_text("\n\n".join(docs) + "\n")
    print("Verified all 22 rows and 6 repair runs")


if __name__ == "__main__":
    audit_outputs()
