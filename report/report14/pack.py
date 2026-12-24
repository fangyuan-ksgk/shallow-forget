"""Extract numerical inputs from the upstream releases, omitting text and token IDs."""

from pathlib import Path
import io, zipfile
import pandas as pd, numpy as np

D = Path(__file__).resolve().parent
R = D.parent
ideas = "1 2 3A 3B 4 5A 5B 6 7 8 9 10 11 12 12B 13 14 15 16 17 18 19 20".split()


def read(z, stem):
    with np.load(io.BytesIO(z.read(stem + ".npz"))) as a:
        return dict(a)


def main():
    tab = pd.read_csv(R / "report3/data/tokens.csv.gz").sort_values(["run", "item", "position"])
    ch = pd.read_csv(R / "report8/coverage.csv").query(
        "model=='class' and source=='all' and cohort=='strict' and target=='err'"
    )

    def write(stem, p, y, sc, free=None):
        assert p["pre"].shape == (64, 16)
        anchor = (p["cos"].astype(float) * (~p["same"])).mean(1).reshape(64, 16)
        sc["12B"] = anchor
        sc["NLL"] = p["nll"]
        sc["12low"] = -sc["12"]
        sc["9"] = -sc["9"] if "9" in sc else None
        if sc["9"] is None:
            del sc["9"]
        if stem.startswith("n"):
            ix = p["pre"].all(1) & ~p["after"].all(1)
            j = (~p["after"]).argmax(1)
            for a in ch.itertuples():
                if a.direction == "diagnostic" or a.idea not in ideas:
                    continue
                k = "12low" if a.idea == "12" and a.direction == "low" else a.idea
                v = sc[k]
                avail = ix & np.isfinite(v[np.arange(64), j])
                pred = np.where(np.isfinite(v), v, -np.inf).argmax(1)
                checks.setdefault(k, []).append([avail.sum(), (avail & (pred == j)).sum()])
            checks.setdefault("12B", []).append([ix.sum(), ((anchor.argmax(1) == j) & ix).sum()])
        out = dict(pre=p["pre"], after=p["after"], kl=y, **sc)
        if free is not None:
            out["free"] = free
        buf = io.BytesIO()
        np.savez(buf, **out)
        dest.writestr(stem + ".npz", buf.getvalue())

    checks = {}
    with zipfile.ZipFile(D / "inputs.zip", "w", zipfile.ZIP_DEFLATED) as dest, zipfile.ZipFile(
        R / "report10/probes.zip"
    ) as z, zipfile.ZipFile(R / "report4/data/measurements.zip") as data, zipfile.ZipFile(
        R / "report11/m160.zip"
    ) as ext:
        for stem, v in tab.groupby("run"):
            p = read(z, "class_" + stem)
            sc = {k: v[k].to_numpy().reshape(64, 16) for k in ideas if k != "12B"}
            write(stem, p, v.KL.to_numpy().reshape(64, 16), sc)
        for a in ch.itertuples():
            if a.direction != "diagnostic" and a.idea in ideas:
                k = "12low" if a.idea == "12" and a.direction == "low" else a.idea
                assert tuple(np.sum(checks[k], 0)) == (a.n, a.hits), k
        assert tuple(np.sum(checks["12B"], 0)) == (125, 54)
        for mode in ["m160", "p160", "p70"]:
            for s in ["cnn", "xsum", "dialog", "arxiv"]:
                for seed in range(101, 109):
                    root = f"{mode}_{s}_{seed}"
                    initial = read(data, root + "_initial")
                    n = initial["old"].astype(float)
                    fall = np.full_like(n, np.nan)
                    fall[:, :13] = (
                        np.diff(np.lib.stride_tricks.sliding_window_view(n, 4, axis=1), axis=2) < 0
                    ).sum(2)
                    for b in ["own", "repeat"]:
                        stem = root + "_" + b
                        p = read(z, stem)
                        u = read(data, stem)
                        assert np.array_equal(u["ok32"], p["after"]) and np.array_equal(
                            p["pre"], initial["ok"]
                        )
                        shared = p["shared3"].astype(float).reshape(64, 16)
                        sc = {
                            "1": u["link"],
                            "2": u["cos"],
                            "3A": np.exp(u["nll1"].astype(float)) - np.exp(n),
                            "3B": initial["cloud"],
                            "6": fall,
                            "11": u["entropy1"] - initial["H"],
                            "12": initial["crowd"],
                            "15": shared / (128 - shared),
                            "16": u["icl"],
                        }
                        if mode == "m160":
                            with zipfile.ZipFile(D / "extended.zip") as more:
                                probe = read(more, stem)
                            sc["5B"] = probe["other"]
                            sc["14"] = probe["branch"]
                            h = read(ext, root)
                            sc["12B_L11"] = h["scores"][
                                list(h["methods"]).index("L11_raw"), int(b == "repeat")
                            ].reshape(64, 16)
                        if b == "own":
                            q = read(data, stem + "_32_solo")
                            diff = q["ok"].astype(int) - q["base"][:, None, :].astype(int)
                            sc["20"] = (diff.sum(2) - diff.diagonal(axis1=1, axis2=2)) / 15
                        write(stem, p, u["kl32"], sc, u["pred32"])


if __name__ == "__main__":
    main()
