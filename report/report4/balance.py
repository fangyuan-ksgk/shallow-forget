"""Matched 50/50 replay in the cyclic domain transfer test. No further hyperparameter search."""

from joint4 import *


def balance(m, c, s):
    incoming = corpora[(corpora.index(c) + 1) % 4]
    tag = name(160, c, s)
    stage = f"{tag}_{incoming}_32"
    dest = out / (stage + "_balance.npz")
    if dest.exists():
        return
    a = cohort(c, s, "A")
    b = cohort(incoming, s, "B1")
    v = cohort(c, s, "V")
    ref = np.load(out / (stage + "_joint.npz"))
    schedule = ref["schedule"]
    raw = np.load(out / (stage + "_equal.npz"))
    data = dict(schedule=schedule)
    for rule in ["half", "balanced"]:
        load(m, stage)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0, fused=True)
        for p, batches in enumerate(schedule, 1):
            ka = details(m, a)["nll"].argmax(1)
            kb = (~details(m, b)["ok"]).long().argmax(1)
            if p == 1:
                check(ka, raw["adaptive_post_plan"][0], 0)
                check(greedy(m, b) == b[:, -16:], ref["base_b"], 0)
                check(greedy(m, v) == v[:, -16:], ref["base_v"], 0)
            data[rule + str(p) + "_apos"] = arr(ka)
            data[rule + str(p) + "_bpos"] = arr(kb)
            for ids in batches:
                opt.zero_grad(set_to_none=True)
                for z, slot, idx, weight in [
                    (a, ka, ids[:8], 0.5),
                    (b, kb, ids[8:], 0.5 if rule == "balanced" else 0.0),
                ]:
                    ii = t(idx)
                    seq = z[ii]
                    target = slot[ii]
                    rows = torch.arange(8, device=D)
                    with torch.autocast("cuda", torch.bfloat16):
                        score = logits(m, seq)[rows, target]
                        loss = weight * F.cross_entropy(score, seq[rows, target - 16])
                    loss.backward()
                    del loss, score
                page(opt, D)
                opt.step()
                opt.zero_grad(set_to_none=True)
                page(opt, "cpu")
        for suffix, z in [("a", a), ("b", b), ("v", v)]:
            data[rule + "_" + suffix] = arr(greedy(m, z) == z[:, -16:])
        del opt
    save(dest, **data)
    print(stage, "balance verified", time.strftime("%T"), flush=True)


if __name__ == "__main__":
    assert sys.argv[1] == "160"
    m = model(160)
    for s in list(map(int, sys.argv[2:])) or seeds:
        for c in corpora:
            balance(m, c, s)
            gc.collect()
