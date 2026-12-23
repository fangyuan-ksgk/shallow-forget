"""Paired gains and costs of replaying both domains on the same old and incoming examples."""

from inference import *


def build_cost():
    raw = zipfile.Path(home / "data" / "measurements.zip")
    rows = []
    for i, c in enumerate(corpora):
        b = corpora[(i + 1) % 4]
        for s in seeds:
            tag = f"p160_{c}_{s}_{b}_32"
            path = raw / (tag + "_balance.npz")
            if not path.exists():
                continue
            joint = get(raw / (tag + "_joint.npz"))
            full = get(raw / (tag + "_equal.npz"))
            bal = get(path)
            assert np.array_equal(joint["schedule"], bal["schedule"])
            for label in ("balanced", "half"):
                assert np.array_equal(bal[label + "1_apos"], full["adaptive_post_plan"][0])
                for p in range(1, 5):
                    for k in ("a", "b"):
                        x = bal[f"{label}{p}_{k}pos"]
                        assert x.shape == (64,) and x.min() >= 0 and x.max() < 16
            for label in ("all_A", "half", "balanced", "matched_full"):
                item = dict(seed=s, corpus=c, incoming=b, rule=label)
                for group in "abv":
                    ref = joint["base_" + group]
                    if label == "all_A":
                        values = [full["adaptive_post4_" + group]]
                    elif label == "matched_full":
                        values = [full[f"equal{j}4_" + group] for j in range(3)]
                    else:
                        values = [bal[label + "_" + group]]
                    item[group + "_exact"] = (
                        np.mean([k.all(1).mean() for k in values]) - ref.all(1).mean()
                    )
                    item[group + "_token"] = np.mean([k.mean() for k in values]) - ref.mean()
                rows.append(item)
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(["rule", "seed", "corpus"])
    df.to_csv(home / "tradeoff_blocks.csv", index=False)
    if len(rows) != 128:
        return
    out = []
    for k, g in df.groupby("rule"):
        assert full_block(g)
        for field in ["a_token", "b_token", "v_token", "a_exact", "b_exact", "v_exact"]:
            for ctrl in ["baseline", "all_A", "half", "matched_full"]:
                if k == ctrl:
                    continue
                values = g.groupby("seed")[field].mean()
                if ctrl != "baseline":
                    values = values - df[df.rule == ctrl].groupby("seed")[field].mean()
                out.append(dict(rule=k, reference=ctrl, metric=field, **ci(values)))
    pd.DataFrame(out).to_csv(home / "tradeoff.csv", index=False, float_format="%.10g")
    print("Verified split supervision on 32 blocks, 2,048 A and 2,048 B examples.")


full_block = full
if __name__ == "__main__":
    build_cost()
