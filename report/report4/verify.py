"""Audit the shared numerical evidence independently of the table code."""

from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib, json
import numpy as np, pandas as pd

root = Path(__file__).resolve().parent
domains = ["cnn", "xsum", "dialog", "arxiv"]
seeds = list(range(101, 109))


def read(z, f):
    with np.load(BytesIO(z.read(f + ".npz")), allow_pickle=False) as h:
        return dict(h)


def verify():
    archive = root / "data" / "measurements.zip"
    z = ZipFile(archive)
    assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
    files = set(z.namelist())
    man = pd.read_csv(root / "data" / "manifest.csv", dtype={"source_id": str})
    assert (
        len(man) == 7168
        and man.tokens_sha256.nunique() == 7168
        and not man.duplicated(["corpus", "source_id"]).any()
    )
    summary = pd.read_csv(root / "ordered.csv", keep_default_na=False)
    coverage = pd.read_csv(root / "coverage.csv")
    ledger = []
    verification = []
    deviations = []
    replay = []
    same_shape = []
    for model, label in [("p160", "160M"), ("p70", "70M"), ("m160", "160M + A")]:
        stored = []
        for c in domains:
            for s in seeds:
                tag = f"{model}_{c}_{s}"
                detail = dict(model=label, corpus=c, seed=s)
                if tag + "_initial.npz" not in files:
                    continue
                a = read(z, tag + "_initial")
                assert a["pred"].dtype == np.bool_
                subj = man[(man.seed == s) & (man.corpus == c)]
                assert subj.groupby("split").size().to_dict() == {"A": 64, "B1": 64, "B2": 64, "V": 32}
                row = dict(
                    **detail, initial=int(a["ok"].all(1).sum()), initialized=int(a["changed"].sum())
                )
                if model == "m160":
                    h = read(z, tag + "_history")["history"]
                    assert (
                        h[-1, 1] == row["initial"]
                        and (h[:-1, 1] < 58).all()
                        and (h[-1, 0] == 400 or h[-1, 1] >= 58)
                    )
                    assert np.array_equal(h[:, 0], np.arange(0, h[-1, 0] + 1, 16))
                    row.update(extra=h[-1, 0], reached=h[-1, 1] >= 58)
                if tag + "_own.npz" not in files:
                    continue
                b = read(z, tag + "_own")
                assert np.array_equal(a["ok"].all(1), a["pred"].all(1))
                for dose in (8, 32, 80):
                    p = b[f"pred{dose}"]
                    ok = b[f"ok{dose}"]
                    assert p.shape == (64, 16) and p.dtype == np.bool_
                    assert np.array_equal(ok.all(1), p.all(1)) and np.array_equal(
                        np.argmin(ok, 1), np.argmin(p, 1)
                    )
                    row[f"aligned{dose}"] = int(b[f"changed{dose}"].sum())
                peak = b["kl32"].argmax(1)
                if tag + "_clamp.npz" in files:
                    alt = read(z, tag + "_clamp")
                    for k in [i for i in alt if i.startswith("kl")]:
                        assert (abs(alt[k] - b[k]) < 0.0001).all() and np.array_equal(
                            alt[k].argmax(1), b[k].argmax(1)
                        )
                        verification.append(
                            dict(
                                **detail,
                                dose=int(k[2:]),
                                positions=1024,
                                peaks=64,
                                max_error=np.max(abs(alt[k] - b[k])),
                            )
                        )
                    assert np.array_equal(
                        alt["clamp"].all(2), b["ok32"].sum(1, keepdims=True) - b["ok32"] == 15
                    )
                    assert np.all(np.diagonal(alt["clamp"], axis1=1, axis2=2))
                    assert np.array_equal(alt["base"], b["pred32"])
                # Recompute each idea directly from raw arrays, separately for every key.
                scores = {
                    "1": b["incoming0"].ravel()[b["best"]],
                    "2": b["cos"],
                    "3A": np.exp(b["nll1"].astype(float)) - np.exp(a["old"].astype(float)),
                    "3B": a["cloud"],
                    "11": b["entropy1"] - a["H"],
                    "12": a["crowd"],
                    "16": b["icl"],
                }
                assert np.array_equal(scores["1"], b["link"])
                if tag + "_own_32_solo.npz" in files:
                    single = read(z, tag + "_own_32_solo")
                    y = single["ok"]
                    base = single["base"]
                    # Sum successes outside the nominated column for every intervention.
                    score = np.empty((64, 16))
                    for i in range(64):
                        for j in range(16):
                            keep = [k for k in range(16) if k != j]
                            score[i, j] = (int(y[i, j, keep].sum()) - int(base[i, keep].sum())) / 15
                    scores["20"] = score
                for num, t in scores.items():
                    for i in range(64):
                        j = int(peak[i])
                        stored.append(
                            dict(
                                corpus=c,
                                idea=num,
                                key=float(t[i, j]),
                                other=float(np.delete(t[i], j).astype(float).mean()),
                                high=(j == int(np.argmax(t[i]))),
                                low=(j == int(np.argmin(t[i]))),
                            )
                        )
                for f in sorted(k for k in files if k.startswith(tag + "_") and k.endswith("_solo.npz")):
                    q = read(z, f[:-4])
                    assert q["ok"].shape == (64, 16, 16) and q["ok"].dtype == np.bool_
                    assert tuple(q["checked"]) == (0, 7, 15)
                    assert q["steps"].min() >= 1 and q["steps"].max() <= 16
                    for d in q.get("baseline_checks", []):
                        same_shape.append([f] + list(d))
                    for d in q.get("differences", []):
                        deviations.append([f] + list(d))
                for dose in (8, 32, 80):
                    name = tag + f"_own_{dose}_joint"
                    if name + ".npz" not in files:
                        continue
                    j = read(z, name)
                    for lab, source in [("a", "pred"), ("b", "bpred"), ("v", "v")]:
                        assert np.array_equal(j["base_" + lab], b[source + str(dose)])
                    k = b[f"kl{dose}"].argmax(1)
                    assert np.array_equal(j["peak_idx"], k)
                    assert np.array_equal(j["error_idx"], np.argmin(b[f"pred{dose}"], 1))
                    for i in range(3):
                        r = np.random.default_rng(781 * i + s).integers(15, size=64)
                        assert np.array_equal(j[f"rand{i}_idx"], r + (r >= k))
                    ranked = name.replace("joint", "ranked")
                    if ranked + ".npz" in files:
                        r = read(z, ranked)
                        assert np.array_equal(j["schedule"], r["schedule"])
                        choices = (
                            pd.read_csv(root / "data" / "selection.csv")
                            .query("held_out==@s")
                            .sort_values("rank")
                            .head(4)
                        )
                        for num, sign, rank in zip(choices.idea, choices.direction, choices["rank"]):
                            assert np.array_equal(
                                (scores[str(num)] * sign).argmax(1), r[f"rank{rank}_idx"]
                            )
                        j.update(r)
                    for passes in (1, 4):
                        for strategy in [
                            "peak",
                            "error",
                            "full",
                            "rand0",
                            "rand1",
                            "rand2",
                            "rank1",
                            "rank2",
                            "rank3",
                            "rank4",
                        ]:
                            key = f"{strategy}{passes}_a"
                            if key in j:
                                replay.append(
                                    dict(
                                        **detail,
                                        dose=dose,
                                        rule=strategy,
                                        passes=passes,
                                        value=(j[key].all(1).sum() - j["base_a"].all(1).sum()) / 64,
                                    )
                                )
                ledger.append(row)
        if not stored:
            continue
        raw = pd.DataFrame(stored)
        for r in summary.loc[summary.model == label].itertuples():
            num = r.idea.split("Idea ")[1].split(",")[0]
            g = raw[raw.idea == num]
            if r.domain != "all":
                g = g[g.corpus == r.domain]
            assert len(g) == (2048 if r.domain == "all" else 512)
            np.testing.assert_allclose(
                [g.key.mean(), g.other.mean()], [r.key, r.nonkey], rtol=2e-5, atol=1e-8
            )
            score = "N/A" if num == "20" else f"{g.high.mean():.2%}"
            if num == "12":
                score = "High " + score + f" / low {g.low.mean():.2%}"
            assert score == r.top1, (score, r)
    if replay and (root / "joint_effects.csv").stat().st_size > 10:
        results = pd.read_csv(root / "joint_effects.csv")
        for key, g in pd.DataFrame(replay).groupby(["model", "dose", "rule", "passes"]):
            if len(g) != 32:
                continue
            m, d, r, p = key
            x = results.query('model==@m and dose==@d and rule==@r and passes==@p and metric=="a_exact"')
            assert len(x) == 1 and abs(x.estimate.iloc[0] - g.value.mean()) < 1e-9
    for fn, df in [
        ("ledger", pd.DataFrame(ledger)),
        ("kl_audit", pd.DataFrame(verification)),
        (
            "differences",
            pd.DataFrame(
                deviations,
                columns=["file", "item", "slot", "mode", "index", "margin", "changed_correctness"],
            ),
        ),
    ]:
        df.to_csv(root / (fn + ".csv"), index=False)
    pd.DataFrame(
        same_shape, columns=["file", "item", "slot", "margin", "single_exact", "batch_exact"]
    ).to_csv(root / "baseline_checks.csv", index=False)
    print("Archive", hashlib.sha256(archive.read_bytes()).hexdigest(), len(files), "arrays containers")
    print(
        "Verified",
        len(ledger),
        "A runs and",
        len(verification) * 64,
        "KL labels;",
        len(summary),
        "score rows;",
        len(deviations),
        "numerical differences",
    )


if __name__ == "__main__":
    verify()
