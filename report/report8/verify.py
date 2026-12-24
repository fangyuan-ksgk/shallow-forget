"""Replay first divergence and audit every CNN/DM table independently of the metric builder."""

from pathlib import Path
import numpy as np, pandas as pd, csv, json

D = Path(__file__).resolve().parent
R = D.parent
T = json.loads((D / "tables.json").read_text())
S = R / "report3/data"
tokens = pd.read_csv(S / "tokens.csv.gz").sort_values(["run", "item", "position"])
keys = pd.read_csv(D / "keys.csv")
class_keys = keys.query("model=='class'").sort_values(["run", "item"])
assert len(keys) == 384 + 6144 and not keys.duplicated(["model", "run", "item"]).any()
assert len(keys[keys.err != keys.repair_err]) == 1 and not keys[keys.err != keys.repair_err].failed.any()
profiles = pd.read_csv(D / "coverage.csv")


def first(ok):
    return next((i for i, v in enumerate(ok, 1) if not v), 0)


check = []
for run, g in class_keys.groupby("run"):
    d = np.load(S / (run + "_joint.npz"))
    old = np.load(R / "report1/experiments/news" / (run + ".npz"))
    s = np.load(S / (run + "_solo.npz"))
    for r in g.itertuples():
        i = r.item
        truth = d["A"][i]
        greedy = d["BaseA"][i]
        error = first(greedy == truth)
        before = first(old["a0_ok"][i])
        assert error == r.err and before == r.before and r.strict == (not before and bool(error))
        assert r.shorter == ((error or 17) < (before or 17))
        assert r.peak == np.argmax(old["a80_kl"][i]) + 1
        if r.strict:
            assert (truth[: error - 1] == greedy[: error - 1]).all() and truth[error - 1] != greedy[
                error - 1
            ]
            active = s["pred"][i] == truth
            u = error - 1
            v = r.peak - 1
            diff = active[u].astype(int) - active[v].astype(int)
            pair = np.delete(diff, [u, v]).sum() / 14 if u != v else 0
            check.append([pair, active[u].all(), active[v].all(), int(u == v)])
audit = np.array(check)
assert audit.shape == (125, 4) and audit[:, 1:].sum(0).tolist() == [10, 11, 47]
assert np.isclose(audit[:, 0].mean(), 11.542857142857 / 100)
schema = json.loads((R / "report3/structure.json").read_text())["rows"]
ids = [i.split(",")[0].split()[-1] for i in schema]
for code, rows in T.items():
    assert len(rows) == 22 and [z[0].split(",")[0].split()[-1] for z in rows] == ids
    m, src, group, target = code.split("|")
    if m != "class":
        continue
    selected = np.ones(384, bool) if group == "legacy" else class_keys[group].values
    pos = class_keys[target].values[selected]
    assert (pos > 0).all()
    for k, row in zip(ids, rows):
        x = tokens[k].values.reshape(-1, 16)[selected]
        top = []
        other = []
        wins = []
        low = []
        for vec, y in zip(x, pos):
            available = [j for j, v in enumerate(vec, 1) if np.isfinite(v)]
            other.extend(vec[j - 1] for j in available if j != y)
            if y not in available:
                continue
            top.append(vec[y - 1])
            wins.append((min if k == "9" else max)(available, key=lambda i: vec[i - 1]) == y)
            low.append(min(available, key=lambda i: vec[i - 1]) == y)
        score = f"{np.mean(wins):.2%}"
        if k == "12":
            score = f"High {score} / low {np.mean(low):.2%}"
        if k in ["4", "5A", "8", "18", "20"]:
            score = "N/A"
        assert row[1:] == [score, f"{np.mean(top):.5g}", f"{np.mean(other):.5g}"], (code, k, row)
        record = profiles[
            (profiles.model == m)
            & (profiles.source == src)
            & (profiles.cohort == group)
            & (profiles.target == target)
            & (profiles.idea == k)
        ].iloc[0]
        assert (record.n, record.non_n) == (len(top), len(other))
for name, task in [
    ("results", "strict|err"),
    ("shorter", "shorter|err"),
    ("all_errors", "failed|err"),
    ("matched_peak", "strict|peak"),
    ("later", "later|err"),
]:
    assert list(csv.reader((D / (name + ".csv")).open()))[1:] == T["class|all|" + task]
prev = pd.read_csv(R / "report5/peaks.csv.gz").query("branch=='own' & step==32").copy()
prev["run"] = prev.source + prev.seed.astype(str)
prev["model"] = prev.model.replace({"160M+A": "160M + A"})
full = keys.merge(prev, on=["model", "source", "run", "item"], validate="one_to_one")
assert (
    len(full) == 6144
    and (full.err == full.first_error).all()
    and (full.strict == full.lost).all()
    and (full.peak_x == full.peak_y).all()
)
print(
    "PASS: 384 CNN/DM pairs, six 22-row score tables, matched repair contrasts and 6,144 supplementary labels."
)
# Independent rank-sum cross-checks for scores produced before the incoming updates.
from scipy.stats import rankdata


def matched_auc(x, score, label, groups):
    wins = pairs = 0
    for _, z in x.groupby(groups):
        n1 = int(z[label].sum())
        n0 = len(z) - n1
        ranks = rankdata(z[score].values)
        wins += ranks[z[label].values].sum() - n1 * (n1 + 1) / 2
        pairs += n1 * n0
    return wins / pairs


props = pd.read_csv(D / "predictors.csv.gz")
p = props.query("model=='160M' & strict")
assert len(p) == 475 and p["first"].sum() == 229
assert np.isclose(matched_auc(p, "nll", "first", "run"), 0.6817391304347826)
f = pd.read_csv(D / "dialog.csv.gz")
q = pd.read_csv(D / "match_metrics.csv").query("source=='dialog' & slot==5 & target=='peak'")
for branch, x in f.groupby("branch"):
    assert len(x) == 512
    z = x.assign(hot=x.peak.eq(5))
    for method in ["fit_counts_AB", "fit_A", "fit_joint", "a_branch", "b_branch"]:
        row = q.query("branch==@branch & metric==@method").iloc[0]
        assert np.isclose(matched_auc(z, method + "_5", "hot", "run"), row.auc)
        assert (z[method + "_guess"] == z.peak).sum() == row.hits
a, b = [f[f.branch == k].sort_values(["seed", "item"]).reset_index(drop=True) for k in ["own", "repeat"]]
assert a[["seed", "item"]].equals(b[["seed", "item"]])
assert np.allclose(a.fit_A_5, b.fit_A_5)
kk = a.peak.eq(5) != b.peak.eq(5)
assert kk.sum() == 76 and ((a.fit_joint_5[kk] > b.fit_joint_5[kk]) == a.peak[kk].eq(5)).sum() == 38
print("PASS: matched AUROC, both incoming branches, 76 discordant outcomes and all labels checked.")
