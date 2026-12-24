"""Optional GPU rebuild of pre-B scores. Needs Report 3 and 4 A checkpoints plus original local inputs."""

from pathlib import Path
import os, sys, json
import numpy as np, pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "report4"))
import transfer as tr
import torch


@torch.inference_mode()
def probe(model, seq, b, old, pre, run, group):
    y = seq[:, -16:]
    original = []
    blank = []
    unrelated = []
    read = []
    correct = []
    for start in range(0, 64, 8):
        sl = slice(start, start + 8)
        batch = seq[sl]
        tgt = y[sl]
        scores = tr.logits(model, batch)
        read.append(tr.arr(tr.nll(scores.log_softmax(-1), tgt)))
        correct.append(tr.arr(scores.argmax(-1) == tgt))
        competing = scores.clone()
        competing.scatter_(2, tgt[..., None], -torch.inf)
        original.append(tr.arr(scores.gather(-1, tgt[..., None]).squeeze(-1) - competing.max(-1).values))
        for target, inp in [
            (blank, batch[:, 64:]),
            (unrelated, torch.cat([b[sl, :64], batch[:, 64:]], 1)),
        ]:
            target.append(tr.arr(tr.nll(tr.logits(model, inp).log_softmax(-1), tgt)))
    np.testing.assert_allclose(np.vstack(read), old, atol=1e-4, rtol=0)
    assert np.array_equal(np.vstack(correct), pre)
    a = tr.arr(y[:, 0])
    B = tr.arr(b[:, -16])
    doc = tr.arr(seq[:, :64])
    aux = dict(
        margin=np.vstack(original), without_article=np.vstack(blank), other_article=np.vstack(unrelated)
    )
    first = pd.DataFrame(
        dict(
            model=group,
            run=run,
            item=np.arange(64),
            a_count=(a[:, None] == a).sum(1),
            b_count=(a[:, None] == B).sum(1),
            copies=(a[:, None] == doc).sum(1),
        )
    )
    for key, v in aux.items():
        first[key] = v[:, 0]
        if key == "margin":
            first["other_min"] = v[:, 1:].min(1)
    return first


def main():
    m = tr.model(160)
    rows = []
    for src in tr.corpora:
        for seed in tr.seeds:
            n = f"p160_{src}_{seed}"
            tr.load(m, n)
            z = np.load(tr.out / (n + "_initial.npz"))
            rows.append(
                probe(
                    m,
                    tr.cohort(src, seed, "A"),
                    tr.cohort(src, seed, "B1"),
                    z["old"],
                    z["ok"],
                    src + str(seed),
                    "160M",
                )
            )
        print(src, flush=True)
    pool = json.loads((tr.news / "pool.json").read_text())["train"]
    for seed in (41, 42, 43):
        rng = np.random.default_rng(seed)
        data = [c[j] for c in pool for j in rng.choice(len(c), 32, replace=False)]
        inp = torch.cat(
            [
                tr.t([r[1] for r in data]),
                tr.t(tr.tokenizer.encode("\nSummary:")).expand(128, -1),
                tr.t([r[2] for r in data]),
            ],
            1,
        )
        for k in [0, 1]:
            run = f"n{seed}r{k}"
            a, b = inp.split(64)[:: 1 if not k else -1]
            check = np.load(root.parent / "report3/data" / (run + "_replay.npz"))
            assert np.array_equal(check["target"], tr.arr(a[:, -16:])) and np.array_equal(
                check["Btarget"], tr.arr(b[:, -16:])
            )
            state = Path(os.getenv("STATE_DIR", tr.news.parent.parent / "checkpoints")) / (run + "A.pt")
            m.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
            z = np.load(root.parent / "report1/experiments/news" / (run + ".npz"))
            rows.append(probe(m, a, b, z["a0_nll"], z["a0_ok"], run, "class"))
    df = pd.concat(rows, ignore_index=True)
    assert len(df) == 2432
    df.to_csv(root / "pre_b.csv", index=False, float_format="%.10g")
    print("verified", len(df), flush=True)


if __name__ == "__main__":
    main()
