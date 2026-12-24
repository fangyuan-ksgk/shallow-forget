"""A and B exact sequence accuracy under decoding cues or parameter updates."""

from pathlib import Path
import io, zipfile
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent
rows = []
cost = []
trace = []


def read(f, name):
    return dict(np.load(io.BytesIO(f.read(name))))


def collect(study, arm, method, mask, b, pre):
    for group, select in [("learned", pre), ("all", np.ones(len(pre), bool))]:
        rows.append(
            dict(
                study=study,
                arm=arm,
                method=method,
                group=group,
                n_A=select.sum(),
                correct_A=mask[select].sum(),
                n_B=len(b),
                correct_B=b.all(1).sum(),
                tf_B=b.sum(),
            )
        )


def build():
    with zipfile.ZipFile(D / "outcomes.zip") as f:
        for name in sorted(f.namelist()):
            s, r, d = name[:-4].split("_")
            study = "grid" if int(r) <= 208 else "follow"
            arm = "own" if s == d else "cross"
            a = read(f, name)
            pre = a["pre"].all(1)
            b = a["before_B"]
            ok = a["ok32"]
            free = a["free32"]
            assert np.array_equal(ok.all(1), free.all(1))
            steps = (~ok).sum(1)
            assert np.array_equal(a["cue32"].all(1), steps <= 1)
            for method, mask in [
                ("none", steps == 0),
                ("slot1", ok[:, 1:].all(1)),
                ("error", steps <= 1),
                ("every", steps <= 16),
                ("key", a["key"].all(1)),
                ("random", a["random"].all(1)),
                ("dense", a["dense"].all(1)),
            ]:
                bb = a.get(method + "_B", b)
                collect(study, arm, method, mask, bb, pre)
                if r == "201":
                    collect("pilot", arm, method, mask, bb, pre)
            for i in range(16):
                cost.append(
                    dict(
                        study=study,
                        arm=arm,
                        seed=r,
                        source=s,
                        donor=d,
                        item=i,
                        learned=pre[i],
                        edits=steps[i],
                        prefix=(((~ok[i]) * np.arange(1, 17)).max()),
                    )
                )
            if r == "201" and (D / "relearn.zip").exists():
                with zipfile.ZipFile(D / "relearn.zip") as pilot:
                    t = read(pilot, name)
                assert np.array_equal(ok, t["A"][0]) and np.array_equal(b, t["B"][0])
                collect("pilot", arm, "fixed_update", t["fixedA"].all(1), t["fixedB"], pre)
                for step, H, J in zip(t["steps"], t["A"], t["B"]):
                    trace.append(
                        dict(
                            source=s,
                            donor=d,
                            step=step,
                            A_correct=H.all(1).sum(),
                            A_learned=pre.sum(),
                            A_kept=H[pre].all(1).sum(),
                            B_correct=J.all(1).sum(),
                            B_tokens=J.sum(),
                        )
                    )
                collect("pilot", arm, "replay", t["A"][-1].all(1), t["B"][-1], pre)
    x = pd.DataFrame(rows).groupby(["study", "arm", "group", "method"], sort=False).sum().reset_index()
    for a in ["A", "B"]:
        x["acc_" + a] = x["correct_" + a] / x["n_" + a]
    x["tf_B"] /= 16 * x.n_B
    x.to_csv(D / "accuracy.csv", index=False, float_format="%.9g")
    v = pd.DataFrame(cost)
    v.to_csv(D / "cost.csv", index=False)
    result = []
    for (study, arm), g in v.groupby(["study", "arm"]):
        for group, q in [("learned", g[g.learned]), ("lost", g[g.learned & (g.edits > 0)]), ("all", g)]:
            for k in range(17):
                result.append(
                    dict(
                        study=study,
                        arm=arm,
                        group=group,
                        k=k,
                        n=len(q),
                        correct=(q.edits <= k).sum(),
                        acc=(q.edits <= k).mean(),
                        prefix_acc=(q.prefix <= k).mean() if k < 16 else np.nan,
                        mean_edits=q.edits.mean(),
                        max_edits=q.edits.max(),
                    )
                )
    pd.DataFrame(result).to_csv(D / "budget.csv", index=False, float_format="%.9g")
    if trace:
        pd.DataFrame(trace).to_csv(D / "replay_trace.csv", index=False)


if __name__ == "__main__":
    build()
