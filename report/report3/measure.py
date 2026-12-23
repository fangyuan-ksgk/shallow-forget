"""Rebuild every token score before selecting repair arms, using no held-out labels for ranking."""

from pathlib import Path
import numpy as np, pandas as pd, json

root = Path(__file__).resolve().parent
ref = root.parent / "report1" / "experiments" / "news"
out = root / "data"
runs = [f"n{s}r{r}" for s in [41, 42, 43] for r in [0, 1]]
schema = json.loads((root / "structure.json").read_text())
ideas = [v.split(",")[0].split()[-1] for v in schema["rows"]]
assert len(ideas) == len(set(ideas)) == 22
labels = dict(zip(ideas, schema["rows"]))
na = {"4", "5A", "8", "18", "20"}
prior = {"3B", "5B", "6", "7", "9", "10", "12", "13", "17", "19"}
low = {"9"}


def raw(run, tag):
    with np.load(out / f"{run}_{tag}.npz") as z:
        return dict(z)


def pad(x, start=0):
    a = np.full((64, 16), np.nan)
    a[:, start : start + x.shape[1]] = x
    return a


def eligible_avg(x):
    return np.nansum(x, 0) / np.maximum(1, np.isfinite(x).sum(0))


def compute(run, solo=True):
    z = np.load(ref / f"{run}.npz")
    r = raw(run, "replay")
    p = raw(run, "probes")
    e = raw(run, "edits")
    y = r["kl"].argmax(1)
    assert np.array_equal(y, r["peak"])
    sc = {}
    aux = {}
    n = z["a0_nll"].astype(float)
    h = z["a0_entropy"].astype(float)
    sc["1"] = p["link"]
    sc["2"] = p["cos"]
    sc["3A"] = np.exp(z["a1_nll"].astype(float)) - np.exp(n)
    sc["3B"] = p["prompt"]
    sc["4"] = pad(e["intact"][:, :, 1] - e["local"][:, :, 1])
    ok = z["a0_ok"]
    timeline = r["timeline"]
    assert timeline.shape == (80, 64, 16)
    for step in [1, 8, 32, 80]:
        np.testing.assert_array_equal(timeline[step - 1], z[f"a{step}_ok"])
    failed = ~timeline.all(0)
    sc["5A"] = np.where(ok & failed, -(1 + (~timeline).argmax(0)), np.nan)
    aux["censored"] = np.where(ok, ~failed, np.nan)
    aux["restricted_time"] = np.where(ok, np.where(failed, -sc["5A"], 80), np.nan)
    sc["5B"] = p["other"]
    windows = np.lib.stride_tricks.sliding_window_view(n, 4, axis=1)
    sc["6"] = pad((np.diff(windows, axis=2) < 0).sum(2))
    aux["fall3"] = np.where(np.isfinite(sc["6"]), sc["6"] == 3, np.nan)
    aux["log_gap"] = pad(windows[:, :, 0] - windows[:, :, 1:].mean(2))
    for stage, idx in [("A", "7"), ("B", "8")]:
        base = np.exp(z["a" + ("0" if stage == "A" else "80") + "_nll"].astype(float))
        delta = np.exp(e[stage].astype(float)).mean(0) - base[:, None, :]
        for d in [0, 2, 3]:
            a = pad(np.stack([delta[:, i - d, i + 1 : i + 4].mean(1) for i in range(3, 13)], 1), 3)
            aux[stage + str(d)] = a
        sc[idx] = aux[stage + "0"]
        aux[stage + "gap"] = sc[idx] - (aux[stage + "2"] + aux[stage + "3"]) / 2
    for k in e:
        if k in ["A", "B", "entity_eligible", "replacements", "intact", "local"]:
            continue
        drops = e["intact"] - e[k]
        if k == "entity":
            drops[~e["entity_eligible"]] = np.nan
        aux["recall_" + k] = pad(drops[:, :, 1])
        aux["prob_" + k] = pad(drops[:, :, 0])
    sc["9"] = pad(eligible_avg(np.stack([aux[f"recall_skip{j}"] for j in range(1, 15)]))[:, 1:15], 1)
    sc["10"] = aux["Agap"]
    sc["11"] = z["a1_entropy"] - h
    sc["12"] = p["crowd"]
    sc["13"] = p["large"].mean(0)
    sc["14"] = p["branch128"]
    sc["15"] = p["overlap11"]
    sc["16"] = p["icl"]
    sc["17"] = p["heads"].max(0)
    aux["key_edit"] = pad(e["intact"][:, :, 2] - e["local"][:, :, 2])
    aux["query_edit"] = pad(e["intact"][:, :, 2] - e["query"][:, :, 2])
    sc["18"] = aux["key_edit"] - aux["query_edit"]
    sc["19"] = p["split"][:, :, 0]
    if solo:
        control = raw(run, "budget")["paired"].mean(axis=0)
        aux["equal_replace"], aux["equal_noise"], aux["mean_norm"] = control
        rep = raw(run, "solo")
        rep["base"] = raw(run, "check")["matched_base"]
        target = r["target"]
        assert rep["pred"].shape == (64, 16, 16)
        diff = (rep["pred"] == target[:, None, :]).astype(int) - (rep["base"] == target)[
            :, None, :
        ].astype(int)
        sc["20"] = (diff.sum(2) - diff.diagonal(axis1=1, axis2=2)) / 15
    aux.update(
        old=n,
        initial_entropy=h,
        stepKL=z["a1_kl"],
        rehearsal=n - r["rehearsal"],
        stepLoss=z["a1_nll"] - n,
        logPPL=n,
        post=z["a80_nll"],
        randomhead=p["heads"].mean(0),
        headshare=np.maximum(0, sc["17"]) / np.maximum(1e-10, np.maximum(0, p["heads"]).sum(0)),
    )
    for k, hh in [("pre", h), ("post", z["a80_entropy"])]:
        aux[k + "Hdrop"] = pad(-np.diff(hh))
        aux[k + "Hrise"] = pad(np.diff(hh), 1)
    for k in [
        "otherpost",
        "related",
        "relatedpost",
        "blank",
        "blankpost",
        "branch32",
        "degree32",
        "degree128",
        "attention",
        "mass",
    ]:
        aux[k] = p[k]
    for level in ["large", "small", "embedding", "replacement"]:
        aux[level] = p[level].mean(0)
        if level in ["small", "large"]:
            aux[level + "best"] = p[level][p[level].mean((1, 2)).argmax()]
    for layer in [3, 7, 11]:
        for k in ["abl", "ctrl", "overlap", "random"]:
            aux[k + str(layer)] = p[k + str(layer)]
    aux["icl_shuffled"] = np.load(ref / f"check{run}.npz")["icl_shuffled"]
    assert list(sc) == (ideas if solo else ideas[:-1])
    assert all(a.shape == (64, 16) and not np.isinf(a).any() for a in [*sc.values(), *aux.values()])
    return sc, aux, y


def select():
    allruns = [compute(run, False) for run in runs]
    selections = {}
    for seed in ["41", "42", "43"]:
        ix = [i for i, run in enumerate(runs) if run[1:3] != seed]
        key = np.concatenate([allruns[i][2] for i in ix])[:, None] == np.arange(16)
        scores = {}
        for k in ideas[:-1]:
            if k in na:
                continue
            x = np.concatenate([allruns[i][0][k] for i in ix])
            valid = np.isfinite(x)
            a = x[key & valid]
            b = x[~key & valid]
            sd = np.sqrt(
                ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
            )
            if sd > 0:
                scores[k] = float((a.mean() - b.mean()) / sd)
        top = sorted(scores, key=lambda k: -abs(scores[k]))[:4]
        selections[seed] = {"rank": top, "d": scores}
        for run in runs:
            if run[1:3] != seed:
                continue
            sc = allruns[runs.index(run)][0]
            assert all(np.isfinite(sc[k]).any(1).all() for k in top)
            selections[run] = [np.nanargmax(np.sign(scores[k]) * sc[k], axis=1).tolist() for k in top]
    (out / "selection.json").write_text(json.dumps(selections, indent=1) + "\n")


if __name__ == "__main__":
    select()
