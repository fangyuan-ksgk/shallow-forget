"""Leave one draw out across all four corpora. No repair outcomes enter the choice."""

from summarize import *
import json

order = {
    "1": "link",
    "2": "cos",
    "3A": "ppl_jump",
    "3B": "cloud",
    "11": "entropy_jump",
    "12": "crowd",
    "16": "icl",
}


def rank():
    scores = []
    for seed in seeds:
        for corpus in corpora:
            start = D / f"p160_{corpus}_{seed}_initial.npz"
            a = get(start)
            b = get(D / f"p160_{corpus}_{seed}_own.npz")
            x = features(a, b)
            peak = b["kl32"].argmax(1)
            for idea, k in order.items():
                scores.append(
                    pd.DataFrame(
                        dict(
                            seed=seed,
                            corpus=corpus,
                            rule=k,
                            value=x[k].astype(float).ravel(),
                            key=(np.arange(16) == peak[:, None]).ravel(),
                        )
                    )
                )
    df = pd.concat(scores, ignore_index=True)
    rows = []
    for seed in seeds:
        train = df.loc[df.seed != seed]
        assert len(train) == 7 * 4 * 1024 * len(order)
        for num, k in order.items():
            g = train.loc[train.rule == k]
            u = g.loc[g.key, "value"]
            v = g.loc[~g.key, "value"]
            sd = np.sqrt(((len(u) - 1) * u.var() + (len(v) - 1) * v.var()) / (len(g) - 2))
            assert sd > 0 and np.isfinite(sd)
            effect = (u.mean() - v.mean()) / sd
            rows.append(
                dict(
                    held_out=seed,
                    idea=num,
                    rule=k,
                    d=effect,
                    strength=abs(effect),
                    direction=1 if effect > 0 else -1,
                )
            )
    frame = pd.DataFrame(rows)
    frame["rank"] = frame.groupby("held_out").strength.rank(method="first", ascending=False).astype(int)
    return frame.sort_values(["held_out", "rank"])


def selected(a, b, s):
    rules = pd.read_csv(home / "data" / "selection.csv")
    pick = rules[(rules.held_out == s) & (rules["rank"] <= 4)]
    assert len(pick) == 4
    sc = features(a, b)
    return {
        f"rank{n}": (sign * sc[k]).argmax(1)
        for n, sign, k in zip(pick["rank"], pick.direction, pick.rule)
    }


if __name__ == "__main__":
    frame = rank()
    print(frame[frame["rank"] <= 4].groupby(["rank", "rule"]).size())
    fn = home / "data" / "selection.csv"
    if fn.exists():
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), pd.read_csv(fn), check_exact=False)
    else:
        frame.to_csv(fn, index=False)
