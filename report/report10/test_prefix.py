"""Exercise exact counts, duplicate prefixes, self exclusion and optional archived DialogSum etc."""

from pathlib import Path
import os, sys
import numpy as np
from prefix_fast import prefix

D = Path(__file__).resolve().parent


def slow(a, b):
    out = {}
    for name, bank in [("a", a), ("b", b)]:
        for kind in ["match", "support", "conflict", "freq", "branch", "entropy"]:
            out[name + "_" + kind] = np.zeros(a.shape)
        for i, row in enumerate(a):
            v = np.delete(bank, i, axis=0) if name == "a" else bank
            for j, token in enumerate(row):
                nxt = v[np.all(v[:, :j] == row[:j], axis=1), j]
                m = len(nxt)
                s = int(sum(nxt == token))
                freq = int(sum(v[:, j] == token))
                q = np.unique(nxt, return_counts=True)[1] / m if m else np.array([])
                for k, val in [
                    ("match", m),
                    ("support", s),
                    ("conflict", m - s),
                    ("freq", freq),
                    ("branch", np.log((m + 1) / (s + 1))),
                    ("entropy", -q @ np.log(q)),
                ]:
                    out[name + "_" + k][i, j] = val
    return out


def test():
    rng = np.random.default_rng(81)
    for n, m, vocab in [(1, 0, 1), (1, 15, 5), (12, 3, 1), (9, 27, 3), (24, 37, 15), (12, 20, 50000)]:
        a, b = (rng.integers(vocab, size=(size, 16)) for size in [n, m])
        a[:, :4] = b[:, :4] = 7
        ref = slow(a, b)
        for full in [True, False]:
            got = prefix(a, b, full=full)
            assert len(got) == (12 if full else 2)
            for k, x in got.items():
                np.testing.assert_allclose(x, ref[k], rtol=0, atol=1e-12)
    print("Small independent reference passed, including duplicated rows and empty B.")


def archive():
    sets = dict(np.load(Path(os.environ.get("NIGHT_DIR", D.parents[2] / "night")) / "sets.npz"))
    checks = {}
    with np.load(D.parent / "report8/matches.npz") as saved:
        for src in ["cnn", "dialog", "xsum", "arxiv"]:
            for seed in range(101, 109):
                for branch, split in [("own", "B1"), ("repeat", "B2")]:
                    f = lambda k: sets[f"{src}{seed}_{k}"][:, -16:]
                    got = prefix(f("A"), f(split))
                    for key, x in got.items():
                        tag = f"{src}_{seed}_{branch}_{key}"
                        if tag not in saved.files:
                            continue
                        y = saved[tag]
                        np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)
                        checks.setdefault(key, []).append(float(abs(x - y).max()))
    assert len(checks) >= 11 and all(len(v) == 64 for v in checks.values())
    with open(D / "prefix_check.csv", "w") as f:
        print("score,blocks,values,max_abs_error", file=f)
        for k, v in checks.items():
            print(k, len(v), len(v) * 64 * 16, max(v), sep=",", file=f)
    print("Verified archived arrays", len(checks) * 64, "max error", max(map(max, checks.values())))


if __name__ == "__main__":
    test()
    if "--archive" in sys.argv:
        archive()
