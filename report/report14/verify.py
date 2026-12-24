"""Independent per-item top selection, greedy exactness and aggregation."""

from pack import D, read, np, pd, zipfile
from analyze import methods


def check():
    scores = pd.read_csv(D / "scores.csv")
    summary = scores.query('M==4 and policy=="eligible"')
    with zipfile.ZipFile(D / "inputs.zip") as z, zipfile.ZipFile(D / "greedy.zip") as h:
        for stem, mode in [("n", "class"), ("m160", "m160")]:
            result = {k: [] for k in methods}
            for f in h.namelist():
                if not f.startswith(stem):
                    continue
                tag = f[:-4]
                a = read(z, tag)
                b = read(h, tag)
                for i in range(64):
                    if not a["pre"][i].all() or a["after"][i].all():
                        continue
                    for key in methods:
                        if key not in a:
                            continue
                        valid = [j for j in range(1, 13) if np.isfinite(a[key][i, j - 1])]
                        if not valid:
                            continue
                        j = max(valid, key=lambda t: a[key][i, t - 1])
                        hit = b[f"hit{j}"][i, :4].all()
                        prev = b[f"hit{j-1}"][i, 1:5].all()
                        assert hit == all(a["after"][i, j : j + 4])
                        result[key].append([j, hit, prev])
            for key, values in result.items():
                if not values:
                    continue
                row = summary[
                    (summary.study == mode) & (summary.idea == key) & (summary.arm != "repeat")
                ].iloc[0]
                assert row.n == len(values)
                np.testing.assert_allclose([row.k, row.exact, row.minus], np.mean(values, 0), atol=1e-7)
    assert len(summary[summary.study == "class"]) == 31
    print("All available M=4 scores and greedy controls verified on class and extended own.")


if __name__ == "__main__":
    check()
