"""Check the matched outcome metric explicitly, including when two rules agree."""

import numpy as np
from evidence import paired, home


def test():
    g = np.random.default_rng(138)
    for case in range(4):
        y = g.integers(0, 2, (64, 16)).astype(bool)
        q = g.integers(0, 2, (64, 16, 16)).astype(bool)
        ix = g.integers(0, 16, 64)
        jx = g.integers(0, 16, 64)
        v = paired(q, y, ix)
        direct = paired(q, y, ix, jx)
        for i, k in enumerate(ix):
            contrasts = []
            for j in range(16):
                if k == j:
                    if jx[i] == j:
                        assert direct["gap"][i] == 0
                    continue
                others = [m for m in range(16) if m not in (k, j)]
                gain = q[i, k, others].mean() - q[i, j, others].mean()
                contrasts.append(gain)
                if jx[i] == j:
                    assert abs(gain - direct["gap"][i]) < 1e-12
            assert abs(np.mean(contrasts) - v["gap"][i]) < 1e-12
    print("Pairwise exclusion and tie tests passed.")


if __name__ == "__main__":
    test()
