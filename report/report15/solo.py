"""Compare individual and sequential correction using identical targets and locations."""

from geometry import *


def analyze():
    frames = []
    seq = []
    with zipfile.ZipFile(D / "solo.zip") as z, zipfile.ZipFile(
        R / "report14/greedy.zip"
    ) as long, zipfile.ZipFile(R / "report13/decoded.zip") as fixed:
        assert len(z.namelist()) == 102
        for name in sorted(z.namelist()):
            x = read(z, name)
            h = x["hit"]
            idx = x["item"]
            ok = x["ok"][idx]
            base = h[:, 0]
            assert np.array_equal(idx, np.flatnonzero(x["pre"].all(1) & ~x["ok"].all(1)))
            if not len(idx):
                continue
            if name.startswith("n"):
                study, s, r, b = "news", "cnn", int(name[1:3]), name[3:5]
                arm = "class"
            else:
                study, s, r, b = name[:-4].split("_")
                r = int(r)
                arm = "same" if b == "own" else "cross"
            a = read(fixed if study == "p160" else long, name)
            # Prefix k and free continuation, including supplied positions.
            pre = np.stack(
                [np.c_[np.ones((len(idx), k), bool), a["hit" + str(k)][idx]] for k in range(16)]
                + [np.ones((len(idx), 16), bool)],
                1,
            )
            row = np.arange(len(h))
            f = length(ok)
            assert (h[:, 1:].diagonal(axis1=1, axis2=2)).all()
            assert (
                (length(base) == f).all()
                and (h[:, 0] == pre[:, 0]).all()
                and (h[:, 1] == pre[:, 1]).all()
            )
            assert (h[row, f + 1] == pre[row, f + 1]).all()
            assert not (h[:, 1:] != h[:, 0:1]).any(2)[base].any()
            assert not ((h[:, 1:] != h[:, 0:1]) & np.tril(np.ones((16, 16), bool), -1)).any()
            assert np.array_equal(
                np.diff(length(pre.reshape(-1, 16)).reshape(-1, 17), axis=1), intervals(ok)
            )
            # Use the rollout immediately after the previous correction, avoiding re-prefilling identical contexts.
            previous = np.maximum.accumulate(
                np.c_[np.zeros(len(ok), int), np.where(~ok, np.arange(1, 17), 0)], axis=1
            )
            assert (h[:, 1:].all(2).sum(1) == ((~ok).sum(1) == 1)).all()
            full = np.ones_like(x["ok"])
            free = full.copy()
            cue = full.copy()
            free[idx] = base
            cue[idx] = h[row, f + 1]
            full[idx] = ok
            frames.append(
                score(study, s, r, b, "80" if study == "news" else "32", x["pre"], full, free, cue, arm)
            )
            i, j = np.where(~ok)
            # Future matches only. Correct prior faults consecutively, then add this one.
            after = np.arange(16) > j[:, None]
            v0, v1, p0, p1 = [
                (v & after).sum(1) for v in [base[i], h[i, j + 1], pre[i, previous[i, j]], pre[i, j + 1]]
            ]
            assert not pre[i, previous[i, j], j].any()
            reprefill = (pre[i, j] != pre[i, previous[i, j]]).any(1)
            seq.append(
                pd.DataFrame(
                    dict(
                        reprefill=reprefill,
                        study=study,
                        source=s,
                        seed=r,
                        donor=b,
                        arm=arm,
                        item=idx[i],
                        depth=(~ok).sum(1)[i],
                        rank=(~ok).cumsum(1)[i, j],
                        slot=j + 1,
                        remaining=15 - j,
                        gap=intervals(ok)[i, j],
                        none=v0,
                        only_current=v1,
                        only_prior=p0,
                        joint=p1,
                        free_wrong=(~base[i, j]).astype(int),
                        alone=v1 - v0,
                        sequential=p1 - p0,
                        interaction=p1 - p0 - v1 + v0,
                    )
                )
            )
    return components(pd.concat(frames, ignore_index=True)), pd.concat(seq, ignore_index=True)


def summarize(u):
    rows = []
    for (study, arm), g in u.groupby(["study", "arm"]):
        for rank in range(1, 7):
            for limit in (0, 4):
                x = g[(g["rank"] == rank) & (g.remaining >= limit)]
                if not len(x):
                    continue
                vals = dict(study=study, arm=arm, rank=rank, min_future=limit, n=len(x))
                for k in [
                    "slot",
                    "gap",
                    "free_wrong",
                    "none",
                    "only_current",
                    "only_prior",
                    "joint",
                    "alone",
                    "sequential",
                    "interaction",
                ]:
                    vals[k] = x[k].mean()
                    vals[k + "_lo"], vals[k + "_hi"] = interval(x, k)
                vals.update(positive=(x.interaction > 0).mean(), negative=(x.interaction < 0).mean())
                rows.append(vals)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    v, u = analyze()
    out = summarize(u)
    print(
        out.query("min_future==0 and rank<=3")[
            [
                "study",
                "arm",
                "rank",
                "n",
                "slot",
                "gap",
                "free_wrong",
                "alone",
                "sequential",
                "interaction",
                "interaction_lo",
                "interaction_hi",
                "positive",
                "negative",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    for x, name in [(v, "validation_items"), (u, "faults")]:
        x.to_csv(
            D / (name + ".csv.gz"),
            index=False,
            float_format="%.12g",
            compression=dict(method="gzip", mtime=0),
        )
    g = estimates(v)
    print(
        g[
            [
                "study",
                "arm",
                "lost",
                "depth",
                "opening",
                "random_gap",
                "contiguous",
                "gain",
                "downstream",
                "random_first_gap",
                "first_gap",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    g.to_csv(D / "validation.csv", index=False, float_format="%.9g")
    out.to_csv(D / "interaction.csv", index=False, float_format="%.9g")
