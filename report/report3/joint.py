"""Equal-pass, held-seed-out joint repair. Reset optimizer state to empty for every arm."""

from common import *
from independent import lr


@torch.no_grad()
def cached_decode(m, x):
    z = m.gpt_neox(prompt(x), use_cache=True)
    predictions = []
    for k in range(16):
        if k:
            z = m.gpt_neox(predictions[-1][:, None], past_key_values=z.past_key_values, use_cache=True)
        predictions.append(m.get_output_embeddings()(z.last_hidden_state[:, -1]).argmax(-1))
    return torch.stack(predictions, 1)


def trial(m, run):
    selections = json.loads((out / "selection.json").read_text())
    a, _, v, _ = unpack(run)
    x, y, _ = a
    peak = np.load(out / f"{run}_replay.npz")["peak"]
    arms = {"Key": peak, "Full": None}
    for seed in [101, 102, 103]:
        skip = np.random.default_rng(seed + int(run[1:3]) * 1000 + int(run[-1]) * 100000).integers(
            15, size=64
        )
        arms[f"Random{seed}"] = skip + (skip >= peak)
    for i, ids in enumerate(selections[run]):
        arms[f"Rank{i+1}"] = np.array(ids)
    sch = np.random.default_rng(int(run[1:3]) + 300).permutation(64).reshape(4, 16)
    z = {"schedule": sch, "A": y, "V": v[1]}
    for label in ["Base", *arms]:
        restore(m, run, "B")
        if label != "Base":
            opt = torch.optim.AdamW(m.parameters(), lr=lr, fused=True, weight_decay=0)
            if arms[label] is not None:
                z[label + "idx"] = arms[label]
            for j in sch:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.bfloat16):
                    q = logits(m, x[j], y[j])
                    if label == "Full":
                        loss = F.cross_entropy(q.flatten(0, 1), y[j].flatten())
                    else:
                        idx = t(arms[label][j])
                        row = torch.arange(16, device=D)
                        loss = F.cross_entropy(q[row, idx], y[j][row, idx])
                loss.backward()
                opt.step()
            opt.zero_grad(set_to_none=True)
            del opt
        for k, data in [("A", a), ("V", v)]:
            pred = cached_decode(m, data[0])
            if label == "Base":
                check((pred == data[1]).all(1), reference(run)[k.lower() + "80_ok"].all(1), 0)
            z[label + k] = pred
        print(run, label, float((z[label + "A"] == y).all(1).float().mean()), flush=True)
    save(out / f"{run}_joint.npz", z)


if __name__ == "__main__":
    import fcntl

    lock = (cache / "solo.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    m = model()
    for run in sys.argv[1:] or runs:
        if not (out / f"{run}_joint.npz").exists():
            trial(m, run)
