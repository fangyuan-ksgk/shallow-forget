"""Score prefix matching without outcome access, then evaluate B1/B2 on the same old answers."""

from analysis import D, R, sources
import numpy as np, pandas as pd, zipfile, io
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize
from screen import pairs, interval


def model(X, Y, test):
    # A within-sequence conditional logit, with one common coefficient vector for all slots.
    mu = X.mean((0, 1))
    sigma = X.std((0, 1)).clip(min=1e-7)
    X = (X - mu) / sigma

    def fg(w):
        logit = X @ w
        loss = logsumexp(logit, axis=1) - (logit * Y).sum(1)
        grad = ((softmax(logit, axis=1) - Y)[:, :, None] * X).sum(1).mean(0)
        return loss.mean() + 0.025 * (w @ w), grad + 0.05 * w

    fit = minimize(fg, np.zeros(len(mu)), jac=True, method="L-BFGS-B")
    assert fit.success
    return softmax(((test - mu) / sigma) @ fit.x, axis=1)


def arrays(src, arc, saved, flags):
    def load(n):
        with np.load(io.BytesIO(arc.read(n + ".npz"))) as z:
            return dict(z)

    out = []
    X = {}

    def add(k, v):
        X.setdefault(k, []).append(v.astype(float))

    for branch in ["own", "repeat"]:
        for seed in range(101, 109):
            stem = f"p160_{src}_{seed}"
            a = load(stem + "_initial")
            b = load(stem + "_" + branch)
            pre = a["ok"].all(1)
            right = b["pred32"]
            out.append(
                pd.DataFrame(
                    dict(
                        source=src,
                        run=src + str(seed),
                        seed=seed,
                        branch=branch,
                        item=range(64),
                        mastered=pre,
                        lost=pre & ~right.all(1),
                        peak=b["kl32"].argmax(1) + 1,
                        err=np.where(right.all(1), 0, (~right).argmax(1) + 1),
                    )
                )
            )
            for k in ["old", "H", "cloud", "crowd"]:
                add(k, a[k])
            for k in ["icl", "icl_nll", "permuted", "permuted_nll", "cos", "link"]:
                add(k, b[k])
            for k in [
                "a_match",
                "a_conflict",
                "a_branch",
                "a_entropy",
                "a_freq",
                "b_match",
                "b_conflict",
                "b_branch",
                "b_entropy",
                "b_support",
                "b_freq",
                "soft_match",
                "collision",
                "readout_kl",
                "readout_nll",
            ]:
                add(k, saved[f"{src}_{seed}_{branch}_{k}"])
    f = pd.concat(out, ignore_index=True).merge(
        flags, on=["source", "seed", "item"], how="left", validate="many_to_one"
    )
    X = {k: np.vstack(v) for k, v in X.items()}
    assert len(f) == 1024 and f.speaker_tag.notna().all()
    assert np.array_equal(X["a_freq"][:, 0] + 1, f.first_token_count)
    X["novelty"] = -X["soft_match"]
    X["freq_gap"] = np.log1p(X["a_freq"]) - np.log1p(X["b_freq"])
    X["tag"] = np.zeros_like(X["old"])
    X["tag"][:, 4] = f.speaker_tag
    X["first_unique"] = np.eye(16)[f.unique_at - 1]
    X["slot5"] = np.broadcast_to(np.eye(16)[4], (len(f), 16))
    X["slot1"] = np.broadcast_to(np.eye(16)[0], (len(f), 16))
    return f, X


def train(f, X):
    base = ["a_match", "a_branch", "a_entropy", "a_freq", "first_unique"]
    context = base + ["old", "H", "cloud", "crowd"]
    token = ["b_match", "b_conflict", "b_support", "b_entropy", "b_branch", "b_freq"]
    joint = token + [
        "novelty",
        "collision",
        "cos",
        "link",
        "readout_kl",
        "readout_nll",
        "icl",
        "icl_nll",
    ]
    groups = {
        "fit_counts_A": base,
        "fit_counts_AB": base + token,
        "fit_A": context,
        "fit_A_countsB": context + token,
        "fit_joint": context + joint,
    }
    groups.update({"lost_A": context, "lost_joint": context + joint})
    for name, cols in groups.items():
        F = np.stack([np.arcsinh(X[c]) for c in cols], axis=-1)
        train_first = name.startswith("lost_")
        Y = np.eye(16)[f.err - 1 if train_first else f.peak - 1]
        yhat = np.zeros_like(Y)
        for seed in range(101, 109):
            test = f.seed.values == seed
            use = (~test) & f.branch.eq("own").values
            assert use.sum() == 448 and test.sum() == 128
            if train_first:
                use &= f.lost.values
            assert not np.intersect1d(f.seed.values[use], f.seed.values[test]).size
            yhat[test] = model(F[use], Y[use], F[test])
        X[name] = yhat


def run():
    flags = pd.read_csv(R / "report5/prefix_flags.csv")
    rows = []
    pair_rows = []
    all_preds = []
    curves = []
    with zipfile.ZipFile(R / "report4/data/measurements.zip") as arc, np.load(
        D / "matches.npz"
    ) as saved:
        for src in sources:
            f, X = arrays(src, arc, saved, flags)
            if src == "dialog":
                train(f, X)
            m = f.iloc[:512]
            assert m[["item", "seed"]].equals(f.iloc[512:][["item", "seed"]].reset_index(drop=True))
            for target in ["peak", "err"]:
                for slot in ([5, 1] if src == "dialog" else [1]):
                    y = f[target].values
                    pos = y == slot
                    sel = np.ones(len(f), bool) if target == "peak" else f.lost.values
                    u = sel[:512] & sel[512:] & (pos[:512] != pos[512:])
                    for branch in ["own", "repeat"]:
                        chosen = sel & f.branch.eq(branch).values
                        if not chosen.any():
                            continue
                        g = f[chosen].copy()
                        g["first"] = pos[chosen]
                        for name, V in X.items():
                            g[name] = V[chosen, slot - 1]
                        q = pairs(g, list(X))
                        for name, V in X.items():
                            val = V[chosen, slot - 1]
                            guess = np.argmax(V, 1) + 1
                            alternate = np.roll(guess, 512)
                            hits = int((guess[chosen] == y[chosen]).sum())
                            high = val >= np.quantile(val, 0.75)
                            auc = q[name].sum() / q.pairs.sum() if len(q) else np.nan
                            rows.append(
                                dict(
                                    source=src,
                                    target=target,
                                    slot=slot,
                                    branch=branch,
                                    metric=name,
                                    n=len(g),
                                    positives=g["first"].sum(),
                                    auc=auc,
                                    pairs=q.pairs.sum() if len(q) else 0,
                                    runs=len(q),
                                    hits=hits,
                                    top1=hits / len(g),
                                    swap=(alternate[chosen] == y[chosen]).mean(),
                                    high_n=high.sum(),
                                    high_pos=g["first"].values[high].sum(),
                                )
                            )
                    for name, V in X.items():
                        margin = (V[:512, slot - 1] - V[512:, slot - 1]) * np.where(pos[:512], 1, -1)
                        score = (margin > 0) + 0.5 * (margin == 0)
                        bn = np.array([np.sum(u & (m.seed.values == s)) for s in range(101, 109)])
                        wins = np.array([score[u & (m.seed.values == s)].sum() for s in range(101, 109)])
                        value, l, h = (
                            interval(wins, bn)
                            if (bn > 0).sum() >= 5
                            else (score[u].mean() if u.any() else np.nan, np.nan, np.nan)
                        )
                        pair_rows.append(
                            dict(
                                source=src,
                                target=target,
                                slot=slot,
                                metric=name,
                                n=u.sum(),
                                wins=(margin[u] > 0).sum(),
                                ties=(margin[u] == 0).sum(),
                                accuracy=value,
                                lo=l,
                                hi=h,
                            )
                        )
            if src == "dialog":
                for branch in ["own", "repeat"]:
                    sel = f.branch.eq(branch).values
                    for i in range(16):
                        curves.append(
                            dict(
                                branch=branch,
                                position=i + 1,
                                observed=(f.peak.values[sel] == i + 1).mean(),
                                **{k: v[sel, i].mean() for k, v in X.items() if k.startswith("fit_")},
                                a_branch=X["a_branch"][sel, i].mean(),
                                b_branch=X["b_branch"][sel, i].mean(),
                            )
                        )
                for name, V in X.items():
                    f[name + "_5"] = V[:, 4]
                    f[name + "_guess"] = V.argmax(1) + 1
                all_preds.append(f)
    pd.DataFrame(curves).to_csv(D / "curves.csv", index=False, float_format="%.10g")
    pd.DataFrame(rows).to_csv(D / "match_metrics.csv", index=False, float_format="%.10g")
    pd.DataFrame(pair_rows).to_csv(D / "which_b.csv", index=False, float_format="%.10g")
    pd.concat(all_preds).to_csv(
        D / "dialog.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
        float_format="%.10g",
    )


if __name__ == "__main__":
    run()
