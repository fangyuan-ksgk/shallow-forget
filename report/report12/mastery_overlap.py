"""Identify near matches on the same positions in B and A without exporting token IDs."""

import numpy as np
import pandas as pd
from mastery import cache, D, read, zipfile


def pack_overlap():
    sets = np.load(cache.parent / "sets.npz")
    out = []
    with zipfile.ZipFile(D / "outcomes.zip") as z:
        for file in sorted(z.namelist()):
            s, r, d = file[:-4].split("_")
            a = sets[f"{s}_{r}_A"]
            b = sets[f"{d}_{r}_B"]
            sim = a[:, None, :] == b[None, :, :]
            prompts = sim[:, :, :64].sum(2)
            answers = sim[:, :, 64:].sum(2)
            assert prompts.max() < 64 and answers.max() < 16
            for j in range(64):
                i = answers[:, j].argmax()
                out.append(
                    dict(
                        source=s,
                        seed=int(r),
                        donor=d,
                        B_item=j,
                        A_item=i,
                        aligned_target=answers[i, j],
                        aligned_prompt=prompts[i, j],
                    )
                )
    pd.DataFrame(out).to_csv(
        D / "overlap_input.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )


def success_rows():
    inputs = pd.read_csv(D / "overlap_input.csv.gz")
    assert len(inputs) == 88 * 64 and inputs.aligned_target.max() < 16
    rows = []
    with zipfile.ZipFile(D / "mastery.zip") as f:
        for file in sorted(f.namelist()):
            s, r, d = file[:-4].split("_")
            z = read(f, file)
            m = inputs[(inputs.source == s) & (inputs.seed == int(r)) & (inputs.donor == d)].sort_values(
                "B_item"
            )
            assert m.B_item.tolist() == list(range(64))
            rows.append(m[z["b_path"][0].all(1)])
    pd.concat(rows).to_csv(D / "initial_B_hits.csv", index=False)


if __name__ == "__main__":
    import sys

    if "--pack" in sys.argv:
        pack_overlap()
    else:
        success_rows()
