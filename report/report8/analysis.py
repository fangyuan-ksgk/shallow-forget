"""Re-label the archived 16-position scores, never assigning a key to a correct answer."""

import csv, sys, io, zipfile, hashlib
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent
R = D.parent
sys.path.insert(0, str(R / "report3"))
import measure as news

ids = news.ideas
na = news.na
labels = list(csv.reader((R / "report6/results.csv").open()))
header = labels[0]
names = dict(zip(ids, [z[0] for z in labels[1:]], strict=True))
sources = ["cnn", "xsum", "dialog", "arxiv"]
models = ["160M", "70M", "160M + A"]


def first(ok):
    assert ok.dtype == bool
    return np.where(ok.all(1), 16, (~ok).argmax(1))


def gain(pred, base):
    delta = pred.astype(int) - base[:, None, :].astype(int)
    return (delta.sum(2) - delta.diagonal(axis1=1, axis2=2)) / 15


def pack(key, src, block, pre, after, kl, feat, base, rep, endpoint=None):
    assert pre.shape == after.shape == base.shape == kl.shape == (64, 16)
    assert rep.shape == (64, 16, 16)
    a = first(pre)
    f = first(base if endpoint is None else endpoint)
    p = kl.argmax(1)
    assert np.array_equal(first(after), f)
    assert np.allclose(gain(rep, base), feat["20"])
    meta = pd.DataFrame(
        dict(
            model=key,
            source=src,
            run=block,
            item=range(64),
            before=a,
            err=f,
            repair_err=first(base),
            peak=p,
            strict=(a == 16) & (f < 16),
            shorter=f < a,
            failed=f < 16,
        )
    )
    assert all(v.shape == (64, 16) and not np.isinf(v).any() for v in feat.values())
    return meta, feat, base, rep


def join(blocks):
    return (
        pd.concat([z[0] for z in blocks], ignore_index=True),
        {k: np.vstack([z[1][k] for z in blocks]) for k in blocks[0][1]},
        np.vstack([z[2] for z in blocks]),
        np.vstack([z[3] for z in blocks]),
    )


def original():
    tab = pd.read_csv(R / "report3/data/tokens.csv.gz").sort_values(["run", "item", "position"])
    assert len(tab) == 6144 and not tab.duplicated(["run", "article", "position"]).any()
    out = []
    for run in news.runs:
        g = tab[tab.run == run]
        assert g.article.nunique() == 64 and g.groupby("item").article.nunique().eq(1).all()
        assert np.array_equal(g.position.values, np.tile(np.arange(1, 17), 64))
        r = news.raw(run, "replay")
        j = news.raw(run, "joint")
        z = np.load(news.ref / f"{run}.npz")
        target = r["target"]
        assert np.array_equal(target, j["A"]) and np.array_equal(target.ravel(), g.token_id.values)
        base = news.raw(run, "check")["matched_base"] == target
        assert np.array_equal(base, j["BaseA"] == target)
        rep = news.raw(run, "solo")["pred"] == target[:, None, :]
        sc, aux, p = news.compute(run)
        assert np.array_equal(p, g.key.values.reshape(64, 16).argmax(1))
        for k in ids:
            old = g[k].values.reshape(64, 16)
            np.testing.assert_allclose(sc[k], old, rtol=2e-6, atol=1e-8, equal_nan=True)
            sc[k] = old
        sc.update(old=aux["old"], entropy=aux["initial_entropy"], shuffled=aux["icl_shuffled"])
        out.append(pack("class", "cnn", run, z["a0_ok"], z["a80_ok"], r["kl"], sc, base, rep))
    return join(out)


def external():
    arc = R / "report4/data/measurements.zip"
    assert (
        hashlib.sha256(arc.read_bytes()).hexdigest()
        == "3715dbe7cb3235485b157afdaf0a1d9434b2fa485719bd1286883243314d107c"
    )
    with zipfile.ZipFile(arc) as f:

        def load(s):
            with np.load(io.BytesIO(f.read(s + ".npz"))) as obj:
                return dict(obj)

        for m, tag in zip(models, ["p160", "p70", "m160"]):
            out = []
            for src in sources:
                for seed in range(101, 109):
                    root = f"{tag}_{src}_{seed}"
                    a = load(root + "_initial")
                    b = load(root + "_own")
                    solo = load(root + "_own_32_solo")
                    base = solo["base"]
                    pred = solo["ok"]
                    assert set(np.flatnonzero(first(base) != first(b["pred32"]))) <= set(
                        solo.get("baseline_checks", np.empty((0, 5)))[:, 0].astype(int)
                    )
                    assert np.array_equal(first(a["ok"]), first(a["pred"]))
                    n = a["old"].astype(float)
                    falling = np.full_like(n, np.nan)
                    falling[:, :13] = (
                        np.diff(np.lib.stride_tricks.sliding_window_view(n, 4, axis=1), axis=2) < 0
                    ).sum(2)
                    sc = {
                        "1": b["link"],
                        "2": b["cos"],
                        "3A": np.exp(b["nll1"].astype(float)) - np.exp(n),
                        "3B": a["cloud"],
                        "6": falling,
                        "11": b["entropy1"] - a["H"],
                        "12": a["crowd"],
                        "16": b["icl"],
                        "20": gain(pred, base),
                        "old": n,
                        "entropy": a["H"],
                        "shuffled": b["permuted"],
                    }
                    out.append(
                        pack(
                            m,
                            src,
                            src + str(seed),
                            a["ok"],
                            b["ok32"],
                            b["kl32"],
                            sc,
                            base,
                            pred,
                            b["pred32"],
                        )
                    )
            yield join(out)


def write(name, rows):
    with (D / name).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header] + rows)


def fmt(v):
    return f"{v:.5g}"


def calc(meta, features, cohort, src="all", target="err"):
    m = meta.model.iloc[0]
    y = meta[target].to_numpy()
    j = np.arange(len(y))
    include = np.ones(len(y), bool) if cohort == "legacy" else meta[cohort].to_numpy().copy()
    if src != "all":
        include &= meta.source.eq(src).to_numpy()
    if cohort == "later":
        assert (y[include] > 0).all()
    assert (y[include] < 16).all()
    key = y[:, None] == np.arange(16)
    blocks = meta.run.to_numpy()
    common = dict(model=m, source=src, cohort=cohort, target=target, total=int(include.sum()))
    rows = []
    details = []
    for k in ids + ["first", "old", "entropy", "shuffled"]:
        if k not in features:
            if k in ids:
                rows.append([names[k], "N/A" if k in na else "Pending", "Pending", "Pending"])
            continue
        x = features[k].astype(float)
        valid = np.isfinite(x)
        eligible = include & valid[j, y.clip(max=15)]
        a = x[include[:, None] & key & valid]
        b = x[include[:, None] & ~key & valid]
        assert len(a) == eligible.sum()
        stats = dict(
            **common,
            idea=k,
            n=len(a),
            non_n=len(b),
            key_mean=a.mean() if len(a) else np.nan,
            non_mean=b.mean() if len(b) else np.nan,
        )
        picks = []
        for side in (["high", "low"] if k == "12" else ["low" if k == "9" else "high"]):
            rec = dict(**stats, direction=side if k not in na else "diagnostic")
            if k not in na and len(a):
                winner = np.where(valid, -x if side == "low" else x, -np.inf).argmax(1)
                hit = winner == y
                perm = 0
                for r in np.unique(blocks[eligible]):
                    z = eligible & (blocks == r)
                    perm += (
                        np.bincount(y[z], minlength=16) @ np.bincount(winner[z], minlength=16) / z.sum()
                    )
                correct = int(hit[eligible].sum())
                rate = correct / len(a)
                rec.update(
                    hits=correct,
                    top1=rate,
                    all_rate=correct / include.sum(),
                    first_baseline=(y[eligible] == 0).mean(),
                    position_ref=perm / len(a),
                    select_one=(winner[eligible] == 0).mean(),
                    mae=np.abs(winner[eligible] - y[eligible]).mean(),
                )
                picks.append(f"{rate:.2%}")
            details.append(rec)
        if k in ids:
            pred = (
                ("N/A" if k in na else "No eligible key")
                if not picks
                else (picks[0] if k != "12" else "High " + picks[0] + " / low " + picks[1])
            )
            rows.append(
                [
                    names[k],
                    pred,
                    fmt(stats["key_mean"]) if len(a) else "No eligible key",
                    fmt(stats["non_mean"]) if len(b) else "No eligible token",
                ]
            )
    assert [row[0] for row in rows] == list(names.values())
    return rows, details


def repair(meta, feat, base, pred):
    f = meta.err.values
    p = meta.peak.values
    j = np.arange(len(f))
    gain15 = feat["20"]
    paths = []
    for cohort in ["strict", "failed", "shorter", "later"]:
        for src in (["all"] if meta.model.iloc[0] == "class" else ["all"] + sources):
            use = meta[cohort].values.copy()
            if src != "all":
                use &= meta.source.eq(src).values
            if not use.any():
                continue
            u = j[use]
            e = f[use]
            peak = p[use]
            best = gain15[use].max(1)
            ties = gain15[use] == best[:, None]
            exact = pred[use].all(2)
            for rule, pos in [("peak", peak), ("first", np.zeros_like(e)), ("random_nonkey", None)]:
                keyok = pred[u, e]
                if pos is None:
                    idx, other = np.where(np.arange(16) != e[:, None])
                else:
                    idx, other = np.arange(len(u)), pos
                diff = keyok[idx].astype(int) - pred[u[idx], other].astype(int)
                diff[np.arange(len(idx)), e[idx]] = 0
                diff[np.arange(len(idx)), other] = 0
                pair = diff.sum(1) / 14
                paths.append(
                    dict(
                        model=meta.model.iloc[0],
                        source=src,
                        cohort=cohort,
                        against=rule,
                        n=len(u),
                        first_before_peak=int((e < peak).sum()),
                        same_as_peak=int((e == peak).sum()),
                        first_after_peak=int((e > peak).sum()),
                        first_at_one=int((e == 0).sum()),
                        key_gain15=gain15[u, e].mean(),
                        alternative_gain15=gain15[u[idx], other].mean(),
                        paired_gain14=pair.mean(),
                        exact_key=keyok.all(1).mean(),
                        exact_alternative=exact[idx, other].mean(),
                        best_match=(ties[np.arange(len(u)), e] / ties.sum(1)).mean(),
                        no_positive=int((best <= 0).sum()),
                    )
                )
    return paths


def build():
    tables = {}
    coverage = []
    labels = []
    checks = []
    repairs = []
    raw_news = []
    for meta, feat, base, pred in [original(), *external()]:
        m = meta.model.iloc[0]
        orig = m == "class"
        meta["later"] = meta.strict & meta.err.gt(0)
        feat["first"] = np.tile(-np.arange(16), (len(meta), 1))
        assert len(meta) == (384 if orig else 2048)
        assert not meta.duplicated(["run", "item"]).any()
        if orig:
            assert [meta[k].sum() for k in ["strict", "failed", "shorter", "later"]] == [
                125,
                379,
                229,
                59,
            ]
        if m == "160M":
            assert meta.strict.sum() == 475
        for r, g in meta.groupby("run"):
            checks.append(
                dict(
                    model=m,
                    run=r,
                    n=len(g),
                    exact_A=(g.before == 16).sum(),
                    exact_B=(g.err == 16).sum(),
                    retained=((g.before == 16) & (g.err == 16)).sum(),
                    strict=g.strict.sum(),
                    failed=g.failed.sum(),
                    shorter=g.shorter.sum(),
                    first_at_one=(g.strict & g.err.eq(0)).sum(),
                    peak_later=(g.strict & g.peak.gt(g.err)).sum(),
                )
            )
        for cohort, target in [
            ("strict", "err"),
            ("failed", "err"),
            ("shorter", "err"),
            ("later", "err"),
            ("strict", "peak"),
            ("legacy", "peak"),
        ]:
            for src in (
                ["all"] + sources
                if not orig and cohort in ["strict", "failed"] and target == "err"
                else ["all"]
            ):
                rows, detail = calc(meta, feat, cohort, src, target)
                tables[m, src, cohort, target] = rows
                coverage += detail
                if orig and cohort == "legacy":
                    assert rows == labels6(), rows
        repairs.extend(repair(meta, feat, base, pred))
        if orig:
            for k in ids:
                v = feat[k]
                valid = np.isfinite(v)
                raw_news.append(
                    pd.DataFrame(
                        dict(
                            run=meta.run,
                            item=meta["item"],
                            idea=k,
                            score_at_first=v[np.arange(len(meta)), meta.err.clip(upper=15)],
                            eligible=valid[np.arange(len(meta)), meta.err.clip(upper=15)] & meta.failed,
                            choice=(
                                0
                                if k in na
                                else np.where(valid, -v if k == "9" else v, -np.inf).argmax(1) + 1
                            ),
                        )
                    )
                )
            for f, c, t in [
                ("results", "strict", "err"),
                ("all_errors", "failed", "err"),
                ("shorter", "shorter", "err"),
                ("later", "later", "err"),
                ("matched_peak", "strict", "peak"),
            ]:
                write(f + ".csv", tables[m, "all", c, t])
        for col in ["before", "err", "repair_err", "peak"]:
            meta[col] = (meta[col] + 1) % 17
        labels.append(meta)
    raw = pd.concat(raw_news, ignore_index=True)
    truth = pd.concat(labels, ignore_index=True)
    raw = raw.merge(
        truth[truth.model == "class"][["run", "item", "err"]], on=["run", "item"], validate="many_to_one"
    )
    raw.loc[raw.err == 0, "score_at_first"] = np.nan
    raw.to_csv(D / "choices.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    for fn, df in [
        ("coverage", pd.DataFrame(coverage)),
        ("keys", truth),
        ("runs", pd.DataFrame(checks)),
        ("repair", pd.DataFrame(repairs)),
    ]:
        df.to_csv(D / (fn + ".csv"), index=False, float_format="%.12g")
    write("transfer.csv", tables["160M", "all", "strict", "err"])
    import json

    (D / "tables.json").write_text(
        json.dumps({"|".join(k): v for k, v in tables.items()}, ensure_ascii=False, indent=1) + "\n"
    )


def labels6():
    return list(csv.reader((R / "report6/results.csv").open()))[1:]


if __name__ == "__main__":
    build()
