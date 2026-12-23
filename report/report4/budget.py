"""Match target counts by supervising a single complete sequence per original batch."""

from joint4 import *


def match(m, c, s, size=160, dose=32, branch="own"):
    tag = name(size, c, s)
    stage = f"{tag}_{branch}_{dose}"
    dest = out / (stage + "_equal.npz")
    if dest.exists():
        return
    a = cohort(c, s, "A")
    b = cohort(c if branch == "own" else branch, s, "B1")
    v = cohort(c, s, "V")
    y = a[:, -16:]
    raw = np.load(out / (stage + "_joint.npz"))
    schedule = raw["schedule"]
    load(m, tag)
    _, prior, _ = details(m, a, keep=True)
    result = dict(schedule=schedule)
    for label in [
        "equal0",
        "equal1",
        "equal2",
        "adaptive_error",
        "adaptive_post",
        "adaptive_peak",
        "diverse",
    ]:
        load(m, stage)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0, fused=True)
        if label.startswith("equal"):
            choice = np.random.default_rng(s + 12001 + int(label[-1]) * 2222).integers(16, size=(4, 4))
            result[label + "_draw"] = choice
        if label == "diverse":
            gen = np.random.default_rng(s + 16620)
            perm = np.stack([gen.permutation(16)[:4] for i in range(64)])
            result["diverse_plan"] = perm
        positions = []
        for p, batches in enumerate(schedule, 1):
            if label.startswith("adaptive"):
                status = details(m, a, prior if label == "adaptive_peak" else None)
                if label == "adaptive_error":
                    slot = (~status["ok"]).long().argmax(1)
                elif label == "adaptive_post":
                    slot = status["nll"].argmax(1)
                elif label == "adaptive_peak":
                    slot = status["kl"].argmax(1)
                if p == 1:
                    check(slot, raw[label[9:] + "_idx"], 0)
                positions.append(arr(slot))
            if label == "diverse":
                slot = t(perm[:, p - 1])
            for batch, ids in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                for half, sub in enumerate(np.split(ids, 2)):
                    ii = t(sub)
                    z = a[ii]
                    with torch.autocast("cuda", torch.bfloat16):
                        logit = logits(m, z)
                        if label.startswith("equal"):
                            losses = F.cross_entropy(
                                logit.flatten(0, 1), y[ii].flatten(), reduction="none"
                            ).view(8, 16)
                            index = int(choice[p - 1, batch])
                            loss = losses[index % 8].mean() * (index // 8 == half)
                        else:
                            at = slot[ii]
                            row = torch.arange(8, device=D)
                            loss = F.cross_entropy(logit[row, at], y[ii, at]) / 2
                    loss.backward()
                    del loss, logit
                page(opt, D)
                opt.step()
                opt.zero_grad(set_to_none=True)
                page(opt, "cpu")
            if p in (1, 4):
                for suffix, z in [("a", a), ("b", b), ("v", v)]:
                    correct = greedy(m, z) == z[:, -16:]
                    if p == 1 and label.startswith("adaptive"):
                        check(correct, raw[label[9:] + "1_" + suffix], 0)
                    result[f"{label}{p}_{suffix}"] = arr(correct)
        if positions:
            result[label + "_plan"] = np.stack(positions)
        del opt
    save(dest, **result)
    print(stage, "equal-label and adaptive verified", time.strftime("%T"), flush=True)


if __name__ == "__main__":
    size = int(sys.argv[1])
    m = model(size)
    for s in list(map(int, sys.argv[2:])) or seeds:
        for c in corpora:
            match(m, c, s, size)
            gc.collect()
