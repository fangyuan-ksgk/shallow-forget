"""Recompute the requested table and its position breakdown from the original CNN/DM records."""

from pathlib import Path
import csv, re
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
R = D.parent


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.reader(f))


def write(name, rows):
    with (D / name).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def idof(row):
    return re.match(r"MUST — Idea ([0-9]+[AB]?),", row[0])[1]


hdr, *original = read(R / "report3/results.csv")
ids = "1 2 3A 3B 4 5A 5B 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20".split()
assert [idof(row) for row in original] == ids
na = {"4", "5A", "8", "18", "20"}
data = pd.read_csv(R / "report3/data/tokens.csv.gz").sort_values(["run", "item", "position"])
assert len(data) == 6144 and not data.duplicated(["run", "article", "position"]).any()
assert data.groupby("run").article.nunique().to_dict() == {
    f"n{i}r{j}": 64 for i in [41, 42, 43] for j in range(2)
}
assert (data.groupby(["run", "item"]).article.nunique() == 1).all()
assert (data.position.to_numpy().reshape(-1, 16) == np.arange(1, 17)).all()
kl = data.KL.to_numpy().reshape(-1, 16)
assert np.isfinite(kl).all() and kl.min() >= 0
key = kl.argmax(1)
mask = key[:, None] == np.arange(16)
assert np.array_equal(mask.ravel(), data.key)
run = data.run.to_numpy().reshape(-1, 16)[:, 0]
checks = pd.read_csv(R / "report3/data/summary.csv").set_index("idea")
support = [
    [
        "subset",
        "idea",
        "eligible_keys",
        "eligible_nonkeys",
        "key_mean",
        "nonkey_mean",
        "hits",
        "top1",
        "low_hits_for_12",
        "low_top1_for_12",
        "predicted_first",
        "matched_position_reference",
    ]
]


def calculate(label, select):
    rows = []
    for ref in original:
        k = idof(ref)
        scores = data[k].to_numpy().reshape(-1, 16)
        valid = np.isfinite(scores)
        eligible = select & valid[np.arange(len(key)), key]
        a = scores[select[:, None] & mask & valid]
        b = scores[select[:, None] & ~mask & valid]
        assert len(a) == eligible.sum() and len(a) > 0 and len(b) > 0
        hits = rate = lh = lr = first = shuf = ""
        prediction = "N/A"
        if k not in na:
            y = np.where(valid, -scores if k == "9" else scores, -np.inf).argmax(1)
            hits = int(((y == key) & eligible).sum())
            rate = hits / len(a)
            prediction = f"{rate:.2%}"
            first = int(((y == 0) & eligible).sum())
            shuf = 0.0
            for r in np.unique(run):
                z = eligible & (run == r)
                if z.any():
                    shuf += (y[z, None] == key[z][None, :]).sum() / z.sum() / len(a)
            if k == "12":
                low = np.where(valid, scores, np.inf).argmin(1)
                lh = int(((low == key) & eligible).sum())
                lr = lh / len(a)
                prediction = f"High {rate:.2%} / low {lr:.2%}"
        if label == "all":
            q = checks.loc[k]
            assert (len(a), len(b)) == (q.n, q.other_n)
            assert np.allclose([a.mean(), b.mean()], [q["keys"], q.others], rtol=1e-10, atol=1e-12)
            if k not in na:
                assert q.hits == hits
        support.append([label, k, len(a), len(b), a.mean(), b.mean(), hits, rate, lh, lr, first, shuf])
        row = [ref[0], prediction, f"{a.mean():.5g}", f"{b.mean():.5g}"]
        if label == "all":
            assert row == ref, (row, ref)
        rows.append(row)
    return rows


main = calculate("all", key >= 0)
other = calculate("key_2_to_16", key > 0)
assert (key == 0).sum() == 54
write("results.csv", [hdr] + main)
write("later.csv", [hdr] + other)
write("coverage.csv", support)
extra = read(R / "report4/ordered.csv")[1:]


def external(m, d):
    values = {idof(row[2:]): row[3:] for row in extra if row[:2] == [m, d]}
    assert set(values) == set("1 2 3A 3B 11 12 16 20".split())
    return [
        [row[0]] + values.get(k, ["N/A" if k in na else "Pending", "Pending", "Pending"])
        for k, row in zip(ids, main)
    ]


write("transfer.csv", [hdr] + external("160M", "all"))
