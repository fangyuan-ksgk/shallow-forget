"""Secondary test with fixed and refreshed choices in matched cross-domain or dose trials."""

from budget import *

if __name__ == "__main__":
    size = int(sys.argv[1])
    m = model(size)
    dose = int(sys.argv[2])
    for s in list(map(int, sys.argv[4:])) or seeds:
        for i, c in enumerate(corpora):
            branch = corpora[(i + 1) % 4] if sys.argv[3] == "cross" else "own"
            trial(m, size, c, s, dose, branch=branch, basic=True)
            match(m, c, s, size, dose, branch)
            gc.collect()
