"""Exploratory transfer rankers fitted exclusively to Report 3."""

from pathlib import Path
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata
from scipy.optimize import minimize
import json, numpy as np, pandas as pd

here = Path(__file__).resolve().parent
weights = here / "data" / "frozen.json"
fields = ["old", "entropy", "cloud", "crowd", "link", "cos", "icl", "hazard_A", "position"]


def design(sc):
    shape = sc["old"].shape
    seq = np.broadcast_to(np.arange(16), shape)
    nn = sc["old"].astype(float)
    err = (-np.expm1(-nn)) * np.exp(nn - nn.cumsum(1))
    scores = {**sc, "position": seq, "hazard_A": err}
    return np.stack([(rankdata(scores[k], axis=1) - 8.5) / 4.61 for k in fields], axis=2)


def fit():
    src = here.parent / "report3" / "data"
    df = pd.read_csv(src / "tokens.csv.gz")

    def col(k):
        return df[k].values.reshape(-1, 16)

    x = design(
        {k: col(c) for k, c in zip(fields, ["old", "initial_entropy", "3B", "12", "1", "2", "16"])}
    )
    base = []
    for run, a in df.groupby("run", sort=False):
        assert len(a) == 1024
        base.append(
            np.load(src / (run + "_check.npz"))["matched_base"]
            == np.load(src / (run + "_replay.npz"))["target"]
        )
    base = np.concatenate(base)
    wrong = ~base.all(1)
    best = col("20") == col("20").max(1, keepdims=True)
    outputs = {}
    for key, labels, keep in [
        ("peak", col("key").astype(float), np.ones(len(x), bool)),
        ("first", np.eye(16)[(~base).argmax(1)], wrong),
        ("gain", best / best.sum(1, keepdims=True), np.ones(len(x), bool)),
    ]:
        for mode in ["all", "aonly"]:
            use = np.array([mode == "all" or field not in ["link", "cos", "icl"] for field in fields])
            a = x[keep][:, :, use]
            target = labels[keep]
            reg = 0.05

            def obj(w):
                score = a @ w
                loss = (logsumexp(score, axis=1) - (score * target).sum(1)).mean() + reg / 2 * (w @ w)
                grad = ((softmax(score, axis=1) - target)[:, :, None] * a).sum(1).mean(0) + reg * w
                return loss, grad

            opt = minimize(
                obj, np.zeros(use.sum()), jac=True, method="L-BFGS-B", options=dict(ftol=1e-12)
            )
            assert opt.success
            v = np.zeros(len(use))
            v[use] = opt.x
            outputs[mode + "_" + key] = v.tolist()
    record = {"fields": fields, "coef": outputs, "ridge": reg, "source": "Report 3 only"}
    weights.write_text(json.dumps(record, indent=2) + "\n")
    return record


def predict(sc):
    coeff = json.loads(weights.read_text())["coef"]
    x = design(sc)
    return {label: x @ np.array(w) for label, w in coeff.items()}


if __name__ == "__main__":
    print(fit())
