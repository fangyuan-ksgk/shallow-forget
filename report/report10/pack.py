"""Join pre-update neighborhood probes to initial and final greedy correctness, without text or token IDs."""

import io, zipfile, os
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
R = D.parent
folder = Path(os.environ.get("PROBE_DIR", D.parents[2] / "night/neighbors10"))


def dump(name, **fields):
    b = io.BytesIO()
    np.savez_compressed(b, **fields)
    out.writestr(zipfile.ZipInfo(name + ".npz"), b.getvalue())


def zload(z, k):
    with np.load(io.BytesIO(z.read(k + ".npz"))) as v:
        return dict(v)


def controls(a, b, fields):
    assert a.shape == b.shape == (64, 16)
    ix = fields["index"]
    assert np.array_equal(fields["same"], a.reshape(-1, 1) == b.flatten()[ix])
    for name, z in [("A", a), ("B", b)]:
        fields["freq" + name] = (
            (a.reshape(-1, 1) == z.reshape(1, -1)).sum(1).astype("int16").reshape(64, 16)
        )
        fields["slot" + name] = (a[:, None, :] == z[None, :, :]).sum(1).astype("uint8")
    # Anonymous groups within this A draw only. No mapping back to vocabulary.
    _, inverse = np.unique(a, return_inverse=True)
    seq = np.random.default_rng(2026).permutation(inverse.max() + 1)
    fields["group"] = seq[inverse].reshape(64, 16).astype("int16")


def class_runs():
    for seed in range(41, 44):
        for order in (0, 1):
            tag = f"n{seed}r{order}"
            z = np.load(R / "report2/results" / f"{tag}_before.npz")
            r = np.load(R / "report3/data" / f"{tag}_replay.npz")
            a = np.load(R / "report1/experiments/news" / f"{tag}.npz")
            p = np.load(R / "report3/data" / f"{tag}_probes.npz")
            sim = z["cos"].reshape(1024, 1024)
            same = z["same"].reshape(1024, 1024)
            assert np.array_equal(same, r["target"].reshape(-1, 1) == r["Btarget"].reshape(1, -1))
            idx = np.argsort(-sim, axis=1, kind="stable")[:, :8]
            choose = lambda v: np.take_along_axis(v, idx, axis=1)
            np.testing.assert_allclose(sim.max(1), p["cos"].flatten(), rtol=0, atol=2e-5)
            assert np.array_equal(z["mastered"], a["a0_ok"].all(1))
            fields = {
                "cos": choose(sim),
                "index": idx.astype("int16"),
                "same": choose(same),
                "pre": a["a0_ok"],
                "after": a["a80_ok"],
                "nll": a["a0_nll"],
                "crowd": p["crowd"],
                "prefix": p["cos"],
            }
            for i, k in enumerate([3, 7, 11], 1):
                j = p["overlap" + str(k)]
                fields["shared" + str(i)] = np.rint(128 * j / (1 + j)).astype("uint8").flatten()
            controls(r["target"], r["Btarget"], fields)
            dump("class_" + tag, **fields)


def other_runs():
    import hashlib, csv

    sets = np.load(Path(os.environ.get("NIGHT_DIR", D.parents[2] / "night")) / "sets.npz")
    sets = dict(sets)
    for row in csv.DictReader((R / "report4/data/manifest.csv").open()):
        a = sets[row["corpus"] + row["seed"] + "_" + row["split"]][int(row["item"])]
        assert hashlib.sha256(a.astype("<i4").tobytes()).hexdigest() == row["tokens_sha256"]
    with zipfile.ZipFile(R / "report4/data/measurements.zip") as old:
        for model in ["m160", "p160", "p70"]:
            for src in ["cnn", "xsum", "dialog", "arxiv"]:
                for seed in range(101, 109):
                    tag = f"{model}_{src}_{seed}"
                    a = zload(old, tag + "_initial")
                    f = np.load(folder / (tag + ".npz"))
                    for branch in ["own", "repeat"]:
                        b = zload(old, tag + "_" + branch)
                        first = lambda ok: np.where(ok.all(1), 16, (~ok).argmax(1))
                        assert np.array_equal(first(b["ok32"]), first(b["pred32"]))
                        fields = {
                            k.removeprefix(branch + "_"): f[k]
                            for k in f.files
                            if k.startswith(branch + "_")
                        }
                        np.testing.assert_allclose(
                            fields["cos"][:, 0], b["cos"].flatten(), atol=2e-5, rtol=0
                        )
                        controls(
                            sets[src + str(seed) + "_A"][:, -16:],
                            sets[src + str(seed) + ("_B1" if branch == "own" else "_B2")][:, -16:],
                            fields,
                        )
                        dump(
                            tag + "_" + branch,
                            pre=a["ok"],
                            after=b["ok32"],
                            crowd=a["crowd"],
                            prefix=b["cos"],
                            nll=a["old"],
                            **fields,
                        )


if __name__ == "__main__":
    with zipfile.ZipFile(D / "probes.tmp", "w") as out:
        class_runs()
        other_runs()
        assert len(out.namelist()) == 198
    (D / "probes.tmp").replace(D / "probes.zip")
