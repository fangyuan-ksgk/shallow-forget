"""Recompute all tables from complete blocks, with counts and paired controls."""

from evidence import *
from frozen import predict
import hashlib, json, itertools, os
import zipfile, sys
from io import BytesIO

local = Path(os.getenv("NIGHT_DIR", home.parent.parent.parent / "night")).resolve()
D = home / "data"
tables = home / "tables"
tables.mkdir(exist_ok=True)
archive = "--archive" in sys.argv or (
    not (local / "sets.npz").exists() and (D / "measurements.zip").exists()
)
if archive:
    D = zipfile.Path(D / "measurements.zip")
corpora = ["cnn", "xsum", "dialog", "arxiv"]
seeds = range(101, 109)


def get(path):
    with np.load(
        BytesIO(path.read_bytes()) if isinstance(path, zipfile.Path) else path, allow_pickle=False
    ) as f:
        return dict(f)


def firstloss(n):
    n = n.astype(float)
    return -np.expm1(-n) * np.exp(n - n.cumsum(1))


def check_manifest():
    m = pd.read_csv(home / "data" / "manifest.csv", dtype={"source_id": str})
    assert len(m) == 7168 and m.tokens_sha256.is_unique
    assert not m.duplicated(["corpus", "source_id"]).any()
    assert not m.duplicated(["corpus", "seed", "split", "item"]).any()
    for (c, s, k), g in m.groupby(["corpus", "seed", "split"]):
        assert set(g.item) == set(range(32 if k == "V" else 64))
    assert len(m.groupby(["corpus", "seed", "split"])) == 128
    if archive:
        return {f"{c}{s}_A": np.ones((64, 80), bool) for c, s in itertools.product(corpora, seeds)}
    sets = get(local / "sets.npz")
    x = set()
    y = set()
    for (c, s, k), g in m.groupby(["corpus", "seed", "split"]):
        data = sets[f"{c}{s}_{k}"]
        assert data.shape == (32 if k == "V" else 64, 80)
        for i, row in enumerate(g.itertuples()):
            assert (
                row.item == i
                and hashlib.sha256(data[i].astype("<i4").tobytes()).hexdigest() == row.tokens_sha256
            )
            x.add(tuple(data[i, :64]))
            y.add(tuple(data[i, 64:]))
    assert len(x) == len(y) == len(m)
    return sets


def features(a, b):
    s = {
        "old": a["old"],
        "old_error": np.eye(16)[(~a["ok"]).argmax(1)],
        "first_slot": np.broadcast_to(-np.arange(16), (64, 16)),
        "entropy": a["H"],
        "cloud": a["cloud"],
        "multi": a["multi"],
        "hazard_A": firstloss(a["old"]),
        "crowd": a["crowd"],
        "sparse": -a["crowd"],
        "cos": b["cos"],
        "link": b["link"],
        "icl": b["icl"],
        "shuffled": b["permuted"],
        "subtract": b["delta"],
        "avg": b["avg"],
        "ppl_jump": np.exp(b["nll1"].astype(float)) - np.exp(a["old"].astype(float)),
        "entropy_jump": b["entropy1"] - a["H"],
        "one_KL": b["kl1"],
    }
    if "icl_nll" in b:
        s["hazard_B"] = firstloss(b["icl_nll"])
        s["hazard_swap"] = firstloss(b["permuted_nll"])
    s.update(predict(s))
    return s


def detail(a, b, truth, step):
    y = b["kl" + str(step)].argmax(1)
    correct = b["pred" + str(step)] == truth
    assert np.array_equal(correct.all(1), b["ok" + str(step)].all(1))
    assert np.array_equal((a["pred"] == truth).all(1), a["ok"].all(1))
    assert (b["kl" + str(step)] >= 0).all() and (b["kl" + str(step)].sum(1) > 0).all()
    # First generated error and earliest incorrect teacher-forced prediction must agree.
    err = (~correct).argmax(1)
    assert np.array_equal(err, (~b["ok" + str(step)]).argmax(1))
    pre = a["ok"].all(1)
    lost = ~correct.all(1)
    fail = pre & lost
    return y, err, pre, lost, fail, correct


def position_ref(pred, y):
    return np.bincount(pred, minlength=16) @ np.bincount(y, minlength=16) / len(y) ** 2


def identified(y, x):
    winners = x.argmax(1)
    hit = winners == y
    mask = np.arange(16) == y[:, None]
    return dict(
        hits=hit.sum(),
        rate=hit.mean(),
        shuffle=position_ref(winners, y),
        mae=abs(winners - y).mean(),
        key=x[mask].mean(),
        other=x[~mask].mean(),
        first=(winners == 0).mean(),
    )


def safe(x):
    return np.mean(x) if len(x) else np.nan


def write(tab, name):
    p = tables / (name + ".csv")
    pd.DataFrame(tab).to_csv(p, index=False)


def compare(y0, y1, x0, x1):
    assert len(y0) == len(y1) == 64
    w0 = x0.argmax(1)
    w1 = x1.argmax(1)
    m = (w0 == y0) * 0.5 + (w1 == y1) * 0.5
    crossed = (w0 == y1) * 0.5 + (w1 == y0) * 0.5
    moved = y0 != y1
    return dict(
        matched=m.mean(),
        crossed=crossed.mean(),
        gain=(m - crossed).mean(),
        moved=moved.sum(),
        pred_changed=(w0 != w1).mean(),
        both=((w0 == y0) & (w1 == y1) & moved).sum(),
        when_moved=safe((m - crossed)[moved]),
    )


def analysis():
    data = check_manifest()
    loc = []
    moves = []
    ret = []
    repair = []
    joint = []
    checks = []
    stat = []
    bias = []
    for size, s, c in itertools.product([160, 70, 1160], seeds, corpora):
        tag = f"p{size}_{c}_{s}" if size != 1160 else f"m160_{c}_{s}"
        initial = D / f"{tag}_initial.npz"
        if not initial.exists():
            continue
        a = get(initial)
        truth = data[f"{c}{s}_A"][:, 64:]
        d = dict(model=size, seed=s, corpus=c)
        assert len(a["old"]) == 64
        if "changed" not in a:
            continue
        keys = {}
        scores = {}
        for branch in ["own", "repeat"] + [z for z in corpora if z != c]:
            p = D / f"{tag}_{branch}.npz"
            if not p.exists():
                continue
            b = get(p)
            if "changed32" not in b:
                continue
            for k, x in b.items():
                assert np.all(np.isfinite(x)) and len(x) == (32 if k in ["v8", "v32", "v80"] else 64), (
                    p,
                    k,
                )
            sc = features(a, b)
            scores[branch] = sc
            for step in [8, 32, 80]:
                y, err, pre, lost, fail, correct = detail(a, b, truth, step)
                cond = dict(
                    **d, branch=branch, incoming=c if branch in ("own", "repeat") else branch, dose=step
                )
                keys[(branch, step)] = y
                K = b[f"kl{step}"]
                ret.append(
                    dict(
                        **cond,
                        initial=pre.sum(),
                        retained=(pre & ~lost).sum(),
                        lost=fail.sum(),
                        exact=(~lost).sum(),
                        token=correct.mean(),
                        Btoken=b[f"B{step}"].mean(),
                        teacher0=a["ok"].mean(),
                        teacher=b[f"ok{step}"].mean(),
                        free0=(a["pred"] == truth).mean(),
                        Bfree=(
                            b[f"bpred{step}"].mean()
                            if archive and branch == "own"
                            else (
                                (b[f"bpred{step}"] == data[f"{c}{s}_B1"][:, 64:]).mean()
                                if branch == "own"
                                else np.nan
                            )
                        ),
                        original_NLL=a["old"].mean(),
                        end_NLL=b[f"nll{step}"].mean(),
                        first_hit=safe((err == y)[lost]),
                        first_lost=safe((err == y)[fail]),
                        KL_share=(K.max(1) / K.sum(1)).mean(),
                        first=(y == 0).mean(),
                        peak_before=safe((y < err)[lost]),
                        peak_after=safe((y > err)[lost]),
                        n=64,
                    )
                )
                for k, x in sc.items():
                    w = x.argmax(1)
                    loc.append(
                        dict(
                            **cond,
                            rule=k,
                            **identified(y, x),
                            first_error_hits=((w == err) & lost).sum(),
                            first_error_n=lost.sum(),
                            first_error=safe((w == err)[lost]),
                            lost_hits=((w == y) & fail).sum(),
                            lost_n=fail.sum(),
                            lost_rate=safe((w == y)[fail]),
                        )
                    )
                for method in ["solo", "clamp"]:
                    dest = (
                        D / f"{tag}_{branch}_{step}_solo.npz"
                        if method == "solo"
                        else D / f"{tag}_clamp.npz"
                    )
                    if method == "clamp" and (branch != "own" or step != 32):
                        continue
                    if not dest.exists():
                        continue
                    z = get(dest)
                    base = z["base"]
                    after = z["ok"] if method == "solo" else z["clamp"]
                    assert after.shape == (64, 16, 16)
                    if not np.array_equal(base.all(1), correct.all(1)):
                        changed = np.where(base.all(1) != correct.all(1))[0]
                        assert method == "solo" and set(changed) <= set(
                            z["baseline_checks"][:, 0].astype(int)
                        )
                    assert method == "solo" or np.array_equal(base, correct)
                    assert base.dtype == after.dtype == np.bool_
                    positions = {k: v.argmax(1) for k, v in sc.items()}
                    positions.update(
                        peak=y,
                        error=err,
                        error_shape=(~base).argmax(1),
                        post=b["nll" + str(step)].argmax(1),
                    )
                    paired_peak = paired(after, base, y)
                    vs_first = paired(after, base, y, err)["gap"]
                    same = y == err
                    # Standardize each article's gain over each intervention position within run.
                    ownpct = after.astype(float) - base[:, None, :].astype(float)
                    gains = (ownpct.sum(2) - np.diagonal(ownpct, axis1=1, axis2=2)) / 15
                    obs = gains[np.arange(64), y]
                    posother = (gains[:, y].sum(0) - obs) / 63
                    # A within-item comparison with the same position histogram in expectation.
                    bias.append(
                        dict(
                            **cond,
                            method=method,
                            observed=obs.mean(),
                            permuted=posother.mean(),
                            position_gap=(obs - posother).mean(),
                            agree_failed=(same & lost).sum(),
                            disagree_failed=(~same & lost).sum(),
                            difference_failed=safe(vs_first[lost]),
                            difference_disagree=safe(vs_first[~same & lost]),
                            unchanged_ties=paired_peak["best"].mean(),
                            **{"p" + str(j + 1): np.sum(y == j) for j in range(16)},
                        )
                    )
                    for label, slot in positions.items():
                        metric = paired(after, base, slot)
                        head2head = paired(after, base, slot, y)["gap"]
                        for subset, mask in [
                            ("all", np.ones(64, bool)),
                            ("failed", lost),
                            ("mastered_lost", fail),
                            ("mastered", pre),
                        ]:
                            repair.append(
                                dict(
                                    **cond,
                                    method=method,
                                    rule=label,
                                    subset=subset,
                                    n=int(mask.sum()),
                                    **{k: safe(v[mask]) for k, v in metric.items()},
                                    vs_peak=safe(head2head[mask]),
                                    exact_gain=safe((metric["exact"].astype(float) - base.all(1))[mask]),
                                    predict_peak=safe((slot == y)[mask]),
                                )
                            )
                    checks.append(
                        dict(
                            **cond,
                            method=method,
                            interventions=after.shape[0] * after.shape[1],
                            decoder_correctness_mismatches=(base != correct).sum(),
                            exact_mismatches=(base.all(1) != correct.all(1)).sum(),
                            paired_gap=paired_peak["gap"].mean(),
                        )
                    )
                path = D / f"{tag}_{branch}_{step}_joint.npz"
                if path.exists():
                    z = get(path)
                    assert np.array_equal(z["base_a"], correct)
                    assert all(
                        np.array_equal(np.sort(batch.ravel()), np.arange(64)) for batch in z["schedule"]
                    )
                    assert np.array_equal(z["peak_idx"], y)
                    selection = D / f"{tag}_{branch}_{step}_ranked.npz"
                    ranks = []
                    if selection.exists():
                        r = get(selection)
                        for k in r.keys() & z.keys():
                            assert np.array_equal(r[k], z[k])
                        z.update(r)
                        ranks = ["rank1", "rank2", "rank3", "rank4"]
                    extra = D / f"{tag}_{branch}_{step}_equal.npz"
                    other = []
                    if extra.exists():
                        r = get(extra)
                        assert np.array_equal(z["schedule"], r["schedule"])
                        for label in ("peak", "post", "error"):
                            for group in "abv":
                                assert np.array_equal(
                                    r[f"adaptive_{label}1_{group}"], z[f"{label}1_{group}"]
                                )
                            assert np.array_equal(r[f"adaptive_{label}_plan"][0], z[label + "_idx"])
                        assert all(len(set(row)) == 4 for row in r["diverse_plan"])
                        z.update(r)
                        other = [
                            "equal0",
                            "equal1",
                            "equal2",
                            "adaptive_peak",
                            "adaptive_post",
                            "adaptive_error",
                            "diverse",
                        ]
                    for passes, label in itertools.product(
                        [1, 4],
                        ranks
                        + other
                        + [
                            "peak",
                            "error",
                            "post",
                            "old",
                            "cloud",
                            "icl",
                            "hazard",
                            "position",
                            "full",
                            "rand0",
                            "rand1",
                            "rand2",
                            "first_slot",
                            "hazard_A",
                            "error_position",
                            "aonly_gain",
                        ],
                    ):
                        if f"{label}{passes}_a" not in z:
                            assert label in [
                                "old",
                                "cloud",
                                "icl",
                                "hazard",
                                "position",
                                "first_slot",
                                "hazard_A",
                                "error_position",
                                "aonly_gain",
                            ] and (branch != "own" or step != 32)
                            continue
                        if label != "full" and label not in other:
                            slot = z[label + "_idx"]
                            if label.startswith("rand"):
                                assert (slot != y).all()
                        row = dict(**cond, passes=passes, rule=label)
                        for group in "abv":
                            before = z["base_" + group]
                            after = z[f"{label}{passes}_{group}"]
                            row[group + "_exact"] = (after.all(1).astype(float) - before.all(1)).mean()
                            row[group + "_token"] = (after.astype(float) - before).mean()
                        if label != "full" and label not in other:
                            row["other15"] = np.mean(
                                (z[f"{label}{passes}_a"].astype(float) - correct)[
                                    np.arange(16) != slot[:, None]
                                ]
                            )
                            row["paired_others"] = (
                                np.where(
                                    (np.arange(16) != slot[:, None]) & (np.arange(16) != y[:, None]),
                                    z[f"{label}{passes}_a"].astype(float) - z[f"peak{passes}_a"],
                                    0,
                                ).sum(1)
                                / (14 + (slot == y))
                            ).mean()
                        success = z[f"{label}{passes}_a"].all(1)
                        row.update(
                            known_lost=fail.sum(),
                            restored=(success & fail).sum(),
                            new_exact=(success & ~pre & lost).sum(),
                            cost=(~success & ~lost).sum(),
                        )
                        assert row["restored"] + row["new_exact"] - row["cost"] == 64 * row["a_exact"]
                        joint.append(row)
            stat.append(
                dict(
                    **d,
                    branch=branch,
                    processed=64,
                    slots=1024,
                    realigned=int(sum(b["changed" + str(dose)].sum() for dose in (8, 32, 80))),
                )
            )
        if "own" in scores:
            for other in [k for k in scores if k != "own"]:
                for step in (8, 32, 80):
                    for label in sorted(scores["own"].keys() & scores[other].keys()):
                        moves.append(
                            dict(
                                **d,
                                other=other,
                                dose=step,
                                rule=label,
                                **compare(
                                    keys["own", step],
                                    keys[other, step],
                                    scores["own"][label],
                                    scores[other][label],
                                ),
                            )
                        )
    for name, x in dict(
        localization=loc,
        specificity=moves,
        retention=ret,
        repair=repair,
        joint=joint,
        checks=checks,
        blocks=stat,
        position=bias,
    ).items():
        if x:
            write(x, name)
    print("branches", len(stat), "repair panels", len(checks), "joint rows", len(joint))


if __name__ == "__main__":
    analysis()
