"""Paired estimands. Rows are old examples, columns are candidate target positions."""

from pathlib import Path
import numpy as np, pandas as pd

home = Path(__file__).resolve().parent


def paired(correct, base, slot, control=None):
    # For each comparison exclude both intervention targets. The unrepaired baseline cancels.
    n, L = base.shape
    assert correct.shape == (n, L, L)
    delta = correct.astype(float) - base[:, None, :].astype(float)
    i = np.arange(n)
    j = np.arange(L)
    total = delta.sum(2) - np.diagonal(delta, axis1=1, axis2=2)
    pick = delta[i, slot]
    oracle = (total[i, slot][:, None] - pick) / (L - 2)
    other = (total - np.take_along_axis(delta, slot[:, None, None], axis=2)[:, :, 0]) / (L - 2)

    def summarize(x):
        if control is None:
            return np.where(j != slot[:, None], x, 0).sum(1) / (L - 1)
        return np.where(control == slot, 0, x[i, control])

    credit = total == total.max(1, keepdims=True)
    return dict(
        focal=summarize(oracle),
        other=summarize(other),
        gap=summarize(oracle - other),
        own15=total[i, slot] / (L - 1),
        other15=(total.sum(1) - total[i, slot]) / (L - 1) ** 2,
        best=credit[i, slot] / credit.sum(1),
        positive=(total.max(1) > 0),
        exact=correct[i, slot].all(1),
    )


def original():
    ref = home.parent / "report3" / "data"
    frame = pd.read_csv(ref / "tokens.csv.gz")
    records = []
    for r, z in frame.groupby("run"):

        def file(tag):
            return np.load(ref / (r + "_" + tag + ".npz"))

        q = file("solo")
        y = file("replay")["target"]
        base = file("check")["matched_base"] == y
        w = q["pred"] == y[:, None, :]
        k = file("replay")["peak"]
        first = np.argmax(~base, axis=1)
        pre = z.old.to_numpy().reshape(-1, 16)
        post = z.post.to_numpy().reshape(-1, 16)
        metrics = dict(
            peak=k,
            first=first,
            surprise=pre.argmax(1),
            after=post.argmax(1),
            prompt=z["3B"].to_numpy().reshape(-1, 16).argmax(1),
            icl=z["16"].to_numpy().reshape(-1, 16).argmax(1),
        )
        master = np.load(home.parent / "report1" / "experiments" / "news" / (r + ".npz"))["a0_ok"].all(1)
        for label, slot in metrics.items():
            d = paired(w, base, slot)
            d.update(
                run=r,
                strategy=label,
                item=np.arange(len(k)),
                position=slot + 1,
                key=k + 1,
                failed=~base.all(1),
                mastered=master,
                versus_key=paired(w, base, slot, k)["gap"],
            )
            records.append(pd.DataFrame(d))
    a = pd.concat(records)
    a.to_csv(home / "data" / "discovery.csv", index=False)
    print(a.groupby("strategy")[["focal", "other", "gap", "best", "versus_key"]].mean())
    print(
        a[a.failed & a.mastered]
        .groupby("strategy")[["focal", "other", "gap", "best", "versus_key"]]
        .mean()
    )


if __name__ == "__main__":
    original()
