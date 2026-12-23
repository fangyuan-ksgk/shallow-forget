"""Launch the four selected joint repair arms after all primary transfers finish."""

from joint4 import *
from rank import rank

if __name__ == "__main__":
    rules = rank()
    dest = out / "selection.csv"
    if dest.exists():
        import pandas as pd

        pd.testing.assert_frame_equal(rules.reset_index(drop=True), pd.read_csv(dest), check_exact=False)
    else:
        rules.to_csv(dest, index=False)
    assert sys.argv[1] == "160"
    m = model(160)
    for s in list(map(int, sys.argv[2:])) or seeds:
        for c in corpora:
            trial(m, 160, c, s, 32, ranked=True)
            gc.collect()
