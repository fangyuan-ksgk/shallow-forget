"""Independent alignment to Report 10, denominators and selected holdout checks."""

from measure import *

r = pd.read_csv(D / "scores.csv")
orig = D.parent / "report10"
for model in modes:
    base = r.query("model==@model & split=='all' & method=='final_raw'").iloc[0]
    for file, k, col, sub in [
        ("matched", "risk", "auc", "all"),
        ("matched", "first", "auc", "first"),
        ("matched", "later", "auc", "later"),
        ("localization", "top1", "top1", "all"),
        ("localization", "null", "null", "all"),
        ("paired_B", "paired_B", "accuracy", "all"),
    ]:
        q = (
            pd.read_csv(orig / (file + ".csv"))
            .query("model==@model & metric=='conflict8' & source=='all' & branch=='all' & subset==@sub")
            .iloc[0]
        )
        assert abs(q[col] - base[k]) < 1e-8, (model, k, q[col], base[k])
    audit = pd.read_csv(D / "audit.csv")
    assert audit.max_rotation.max() < 3e-6
    # Independent pair computation from score vectors.
    records = []
    with zipfile.ZipFile(D.parent / "report10/probes.zip") as bank, zipfile.ZipFile(
        D / (model + ".zip")
    ) as arc:
        for name in arc.namelist():
            tag = name[:-4]
            z = load(arc, tag)
            mid = "L03_raw" if model == "p70" else "L06_raw"
            for i, arm in enumerate(["own", "repeat"]):
                h = load(bank, tag + "_" + arm)
                ok = h["after"]
                strict = h["pre"].all(1)
                for method in [mid, "final_whiten", "L05_raw" if model == "p70" else "L11_raw"]:
                    val = z["scores"][list(z["names"]).index(method), i].reshape(64, 16)
                    total = win = 0
                    active = strict.copy()
                    for t in range(16):
                        pos = val[active & ~ok[:, t], t]
                        neg = np.sort(val[active & ok[:, t], t])
                        total += len(pos) * len(neg)
                        win += 0.5 * sum(
                            np.searchsorted(neg, pos, side=k).sum() for k in ["left", "right"]
                        )
                        active &= ok[:, t]
                    records.append([int(tag[-3:]), method, win, total])
    a = pd.DataFrame(records, columns=["seed", "method", "win", "n"])
    for subset, g in [("dev", a[a.seed <= 104]), ("test", a[a.seed > 104]), ("all", a)]:
        for method, w in g.groupby("method"):
            val = r.query("model==@model & split==@subset & method==@method").risk.iloc[0]
            assert abs(w.win.sum() / w.n.sum() - val) < 1e-8
print(
    "Baseline matched all Report 10 risk, location and paired B endpoints. Independent layer comparisons passed."
)
