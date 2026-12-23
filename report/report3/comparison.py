"""Additional stratified diagnostics, including fixed-A comparisons from Report 2."""

from measure import *


def compare():
    # Baseline variation under matched single-article updates, same checkpoint and A.
    p = pd.read_csv(root.parent / "report2" / "examples.csv").query("kind=='pair' and step==8")
    assert len(p) == 6144 and not p.duplicated(["checkpoint", "branch", "item"]).any()
    rows = []
    for rule in ["link", "cosine", "old"]:
        g = p.pivot(index=["checkpoint", "item"], columns="branch", values=rule).values
        y = p.pivot(index=["checkpoint", "item"], columns="branch", values="peak").values
        i, j = np.triu_indices(16, 1)
        moves = y[:, i] != y[:, j]
        both = (g[:, i] == y[:, i]) & (g[:, j] == y[:, j])
        rows.append(
            [
                rule,
                moves.size,
                moves.sum(),
                (g[:, i] != g[:, j]).mean(),
                both[moves].sum(),
                both[moves].mean(),
            ]
        )
    pd.DataFrame(
        rows, columns="rule comparisons moved prediction_change both_hits rate_given_move".split()
    ).to_csv(out / "competition.csv", index=False)
    # All-score and position-preserving references, including boundary exclusions.
    df = pd.read_csv(out / "tokens.csv.gz")
    stats = []
    for k in ideas:
        if k in na:
            continue
        g = df[k].values.reshape(6, 64, 16)
        labels = df.key.values.reshape(6, 64, 16).argmax(2)
        present = np.take_along_axis(np.isfinite(g), labels[:, :, None], axis=2).squeeze(-1)
        best = np.where(np.isfinite(g), g * (-1 if k in low else 1), -np.inf).argmax(2)
        hit = (best == labels) & present
        shuffled = 0.0
        for i in range(6):
            ii = present[i]
            shuffled += (
                np.bincount(best[i, ii], minlength=16) @ np.bincount(labels[i, ii], minlength=16)
            ) / ii.sum()
        stats.append(
            [
                k,
                present.sum(),
                hit.sum(),
                hit.mean(),
                hit.sum() / present.sum(),
                shuffled / present.sum(),
                (best[present] == 0).mean(),
            ]
        )
    pd.DataFrame(
        stats, columns="idea eligible hits all_rate eligible_rate shuffled first_selected".split()
    ).to_csv(out / "baseline.csv", index=False)
    # Frequency and matching sensitivity at the original shared point of comparison.
    r = pd.read_csv(out / "rapid.csv")
    vals = []
    for tol in [0.1, 0.25, 0.5, np.inf]:
        a = r[r.logppl_distance <= tol]
        vals.append(
            [
                tol,
                len(a),
                a.max_cosine.mean(),
                a.control_cosine.mean(),
                (a.max_cosine - a.control_cosine).mean(),
            ]
        )
    pd.DataFrame(vals, columns="max_logppl_gap n max_cosine control_cosine difference".split()).to_csv(
        out / "rapid_matched.csv", index=False
    )


if __name__ == "__main__":
    compare()
