"""Independent checks of stopping rules, denominators, and reported paired stages."""

from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from collections import defaultdict
import numpy as np
import pandas as pd
from mastery_tables import Data, variants, rows
import re, pymupdf

D = Path(__file__).resolve().parent


def read(f, name):
    with np.load(BytesIO(f.read(name))) as a:
        return dict(a)


def first(hit):
    return np.where(hit.all(1), 16, (~hit).argmax(1))


def run():
    merged = defaultdict(list)
    pre = {}
    stopped = {}
    arms = pd.read_csv(D / "mastery_branches.csv")
    assert len(arms) == 88
    full = pd.read_csv(D / "before_after.csv")
    with ZipFile(D / "mastery.zip") as now, ZipFile(D / "outcomes.zip") as old:
        assert now.testzip() is None and len(now.namelist()) == 88
        for name in now.namelist():
            s, r, d = name[:-4].split("_")
            study = "grid" if int(r) <= 208 else "follow"
            arm = "own" if s == d else "cross"
            new = read(now, name)
            base = read(old, name)
            a, b = new["a_path"], new["b_path"]
            assert np.array_equal(a[0], base["pre"])
            assert np.array_equal(a[4], base["ok32"]) and np.array_equal(b[4], base["before_B"])
            assert np.array_equal(a[0], pre.setdefault((s, r), a[0]))
            passed = np.count_nonzero(np.logical_and.reduce(b, axis=-1), axis=1) >= 58
            assert np.where(passed)[0].tolist() == [len(b) - 1] and (len(b) - 1) * 8 == new["steps"][-1]
            stopped[(s, int(r), d)] = int(new["steps"][-1])
            for group, subset in [("all", np.ones(16, bool)), ("learned", a[0].all(1))]:

                def store(endpoint, method, x, y):
                    merged[(study, arm, group, endpoint, method)].append(
                        [len(x[subset]), int(np.sum(x[subset])), len(y), int(np.sum(np.all(y, axis=1)))]
                    )

                store("pre", "none", a[0].all(1), b[0])
                for j, end, source, suf in [(4, "step32", base, "32"), (-1, "mastery", new, "")]:
                    pos = first(a[j])
                    assert np.array_equal(pos, first(source["free" + suf]))
                    repaired = a[j].copy()
                    bad = pos < 16
                    repaired[np.where(bad)[0], pos[bad]] = True
                    assert np.array_equal(first(repaired), first(source["cue" + suf]))
                    store(end, "none", source["free" + suf].all(1), b[j])
                    store(end, "slot1", a[j][:, 1:].all(1), b[j])
                    store(end, "error", repaired.all(1), b[j])
                    store(end, "every", np.ones(16, bool), b[j])
                    for meth in ["key", "random", "dense"] + (["first"] if j == -1 else []):
                        store(end, meth, source[meth].all(1), source[meth + "_B"])
    assert len(merged) == len(full)
    for v in arms.itertuples():
        assert v.steps == stopped[(v.source, v.seed, v.donor)]
    for v in full.itertuples():
        assert tuple(np.sum(merged[v.study, v.arm, v.cohort, v.endpoint, v.method], axis=0)) == (
            v.n_A,
            v.A_count,
            v.n_B,
            v.B_count,
        )
        assert abs(v.A_count / v.n_A - v.acc_A) < 1e-8 and abs(v.B_count / v.n_B - v.acc_B) < 1e-8
    expected = [(384, 1536), (768, 3072)]
    dat = Data()
    for i, arm in enumerate(["own", "cross"]):
        z = full.query("study=='grid' and arm==@arm and cohort=='all'")
        assert set(zip(z.n_A, z.n_B)) == {expected[i]}
    md = (D / "README.md").read_text()
    pdf = pymupdf.open(D / "Shallow-Forget-Depth.pdf")
    for page, (defs, cohort) in enumerate(
        [
            (rows, "all"),
            (variants("mastery"), "all"),
            (variants("step32"), "all"),
            (variants("step32"), "learned"),
        ]
    ):
        assert dat.render(defs, cohort) in md
        values = [v for r in dat.table(defs, cohort) for v in r[1:]]
        if page == 3:
            page = 4
        printed = re.findall(r"\d+\.\d\d%", pdf[page].get_text())
        assert printed[: len(values)] == values, (page, printed, values)
    assert dat.render(rows, study="follow") in md
    exported = pd.read_csv(D / "accuracy_tables.csv")
    expected = []
    for defs in [rows, variants("mastery"), variants("step32")]:
        for endpoint, method, name in defs:
            expected.append(dat.metrics(endpoint, method))
    np.testing.assert_allclose(exported.iloc[:, 2:].values, expected, atol=1e-9, rtol=0)
    # Ensure that the concentration reported on the source page also holds in the masks.
    assert arms.query("study=='grid' and source=='billsum' and donor=='billsum'").A_end.sum() == 15
    assert arms.query("study=='grid'").A_end.sum() == 15
    assert len(pdf) == 14
    print(
        "Verified",
        len(stopped),
        "first crossings,",
        len(merged),
        "cohort/method rows and four PDF tables.",
    )


if __name__ == "__main__":
    run()
