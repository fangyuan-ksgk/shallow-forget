"""Exact M-token recovery and matched intervention contrasts. No score fitting."""

from pack import D, ideas, read, np, pd, zipfile
from collections import defaultdict

methods = ideas.copy()
methods.insert(methods.index("12B"), "12low")
methods += ["12B_L11", "NLL", "fixed1", "fixed4", "fixed8", "error", "peak", "oracle"]


def kind(k):
    if k in ["4", "5A", "8", "18", "20"]:
        return "diagnostic"
    if k in ["3A", "11"]:
        return "step1"
    if k in ["error", "peak", "oracle"]:
        return "oracle"
    if k.startswith("fixed"):
        return "fixed"
    return "pre"


def first(ok):
    return np.where(ok.all(1), 16, (~ok).argmax(1))


def load():
    flags = checks = changed = 0
    blocks = []
    with zipfile.ZipFile(D / "inputs.zip") as z, zipfile.ZipFile(D / "greedy.zip") as raw:
        assert len(raw.namelist()) == 38
        for name in z.namelist():
            tag = name[:-4]
            a = read(z, tag)
            if tag.startswith("n"):
                mode, s, r, b = "class", "cnn", int(tag[1:3]), "topics"
            else:
                mode, s, r, b = tag.split("_")
                r = int(r)
            ix = np.flatnonzero(a["pre"].all(1) & ~a["after"].all(1))
            if name in raw.namelist():
                h = read(raw, tag)
                assert np.array_equal(h["ok"], a["after"])
                for k in range(16):
                    assert np.array_equal(first(h[f"hit{k}"]), first(h["ok"][:, k:]))
                    checks += 64
                    flags += int(h[f"flag{k}"].sum())
                if "free" in a:
                    changed += int((a["free"] != h["hit0"]).sum())
                a.update(h)
            if not len(ix):
                continue
            blocks.append((tag, mode, s, r, b, ix, {k: v[ix] for k, v in a.items()}))
    print(
        "Greedy verification",
        checks,
        "comparisons,",
        flags,
        "shape flags,",
        changed,
        "archived free token discrepancies",
    )
    return blocks


def evaluate(bl, m, policy, store, tests):
    tag, mode, s, r, b, ix, a = bl
    n = len(ix)
    L = 16 - m
    ok = a["after"]
    j = first(ok) + 1
    ar = np.arange(n)

    def windows(v):
        return np.lib.stride_tricks.sliding_window_view(v, m, axis=1)[:, 1:]

    exact = windows(ok).all(2)
    kl = windows(a["kl"]).mean(2)
    metrics = dict(exact=exact, kl=kl, sole=(~ok[:, :L]) & exact)
    if "hit0" in a:
        hit = np.stack([a[f"hit{k}"][:, :m] for k in range(1, L + 1)], 1)
        earlier = np.stack([a[f"hit{k}"][:, 1 : 1 + m] for k in range(L)], 1)
        base = windows(a["hit0"])
        assert np.array_equal(exact, hit.all(2))
        metrics.update(
            acc=hit.mean(2),
            minus=earlier.all(2),
            free=base.all(2),
            new=exact & ~earlier.all(2),
            hurt=~exact & earlier.all(2),
            net=exact.astype(float) - earlier.all(2),
            over_free=exact.astype(float) - base.all(2),
        )
    a.update(
        fixed1=np.broadcast_to(-np.arange(16), (n, 16)),
        fixed4=np.broadcast_to(-abs(np.arange(16) - 3), (n, 16)),
        fixed8=np.broadcast_to(-abs(np.arange(16) - 7), (n, 16)),
        error=-abs(np.arange(16)[None, :] - j[:, None] + 1),
        peak=a["kl"],
        oracle=np.pad(exact.astype(float), ((0, 0), (0, m)), constant_values=-1),
    )
    for key in methods:
        if key not in a:
            continue
        score = a[key].astype(float)
        if policy == "eligible":
            score = score[:, :L]
        score = np.where(np.isfinite(score), score, -np.inf)
        top = score.argmax(1)
        take = (top < L) & np.isfinite(score.max(1))
        rows = ar[take]
        q = top[take]
        if not len(rows):
            continue
        if (
            policy == "eligible"
            and m == 4
            and key in methods[: methods.index("fixed1")]
            and mode in ["class", "m160"]
        ):
            tests[(mode, b, key)].append((exact[rows], q, metrics.get("net", np.empty((n, 0)))[rows]))
        result = dict(
            study=mode,
            source=s,
            seed=r,
            arm=b,
            run=tag,
            item=ix[rows],
            M=m,
            policy=policy,
            idea=key,
            stage=kind(key),
            k=q + 1,
            first=j[rows],
            first_hit=j[rows] == q + 1,
            passed=j[rows] <= q + 1,
            tied=(score[rows] == score[rows].max(1, keepdims=True)).sum(1) > 1,
        )
        for label, v in metrics.items():
            result[label] = v[rows, q].astype(float)
            if label in ("exact", "net", "sole"):
                result["null_" + label] = v[rows].mean(0)[q]
        # Random position on the same item among all candidates with finite scores.
        valid = np.isfinite(score[rows, :L])
        result["random"] = (valid * exact[rows]).sum(1) / valid.sum(1)
        store[(mode, m, policy)].append(pd.DataFrame(result))


def permute(tests):
    rng = np.random.default_rng(14013)
    rows = []
    B = 9999
    for (mode, b, key), pieces in tests.items():
        metrics = ["exact", "net"] if pieces[0][2].size else ["exact"]
        draws = np.zeros((len(metrics), B))
        true = np.zeros(len(metrics))
        for x, q, v in pieces:
            i = np.arange(len(q))
            shuf = q[rng.permuted(np.broadcast_to(i, (B, len(i))), axis=1)]
            for h, t in enumerate([x, v][: len(metrics)]):
                true[h] += t[i, q].sum()
                draws[h] += t[i, shuf].sum(1)
        for metric, t, s in zip(metrics, true, draws):
            rows.append(
                dict(
                    study=mode,
                    arm=b,
                    idea=key,
                    stage=kind(key),
                    metric=metric,
                    p=(1 + (s >= t).sum()) / (B + 1),
                )
            )
    a = pd.DataFrame(rows)

    def holm(p):
        u = p.sort_values()
        return (u * np.arange(len(u), 0, -1)).cummax().clip(upper=1).reindex(p.index)

    a["holm"] = a.groupby(["study", "arm", "metric"]).p.transform(holm)
    a.to_csv(D / "permutation.csv", index=False, float_format="%.8g")


def main():
    blocks = load()
    store = defaultdict(list)
    tests = defaultdict(list)
    totals = defaultdict(int)
    for bl in blocks:
        tag, mode, s, r, b, ix, a = bl
        totals[(mode, b)] += len(ix)
        for m in [1, 2, 4, 8, 12]:
            for policy in ["eligible", "original"]:
                if policy == "original" and m == 12:
                    continue
                evaluate(bl, m, policy, store, tests)
    print(dict(totals))
    rows = []
    detail = []
    byrun = []
    for _, parts in store.items():
        data = pd.concat(parts, ignore_index=True)
        for (study, arm, m, policy, k), g in data.groupby(
            ["study", "arm", "M", "policy", "idea"], sort=False
        ):
            r = dict(
                study=study,
                arm=arm,
                M=m,
                policy=policy,
                idea=k,
                stage=kind(k),
                total=totals[(study, arm)],
                n=len(g),
                success=int(g.exact.sum()),
            )
            for f in [
                "k",
                "first_hit",
                "passed",
                "tied",
                "exact",
                "null_exact",
                "random",
                "sole",
                "null_sole",
                "kl",
                "acc",
                "free",
                "minus",
                "new",
                "hurt",
                "net",
                "null_net",
                "over_free",
            ]:
                if f in g:
                    r[f] = g[f].mean()
            r["lift"] = r["exact"] - r["null_exact"]
            if "net" in r:
                r["net_lift"] = r["net"] - r["null_net"]
            r["post_failure_n"] = int(g.passed.sum())
            r["post_failure_exact"] = g.loc[g.passed, "exact"].mean()
            if policy == "eligible" and m == 4:
                detail.append(g)
                for name, d in g.groupby("run"):
                    byrun.append(
                        dict(
                            study=study,
                            arm=arm,
                            run=name,
                            seed=d.seed.iloc[0],
                            idea=k,
                            n=len(d),
                            exact=d.exact.mean(),
                            lift=(d.exact - d.null_exact).mean(),
                            net=d.net.mean() if "net" in d else np.nan,
                        )
                    )
            rows.append(r)
    z = pd.DataFrame(rows)
    z["order"] = z.idea.map({k: i for i, k in enumerate(methods)})
    z = z.sort_values(["study", "arm", "policy", "M", "order"]).drop(columns="order")
    z.to_csv(D / "scores.csv", index=False, float_format="%.9g")
    pd.DataFrame(byrun).to_csv(D / "runs.csv", index=False, float_format="%.9g")
    pd.concat(detail, ignore_index=True).to_csv(
        D / "choices.csv.gz", index=False, float_format="%.8g", compression=dict(method="gzip", mtime=0)
    )
    permute(tests)


if __name__ == "__main__":
    main()
