"""Multi-item repair, dose response and comparison with equal supervision."""

from transfer import *
import gc

lr = 3e-6


def hazard(n):
    n = n.double()
    return (-torch.expm1(-n)) * torch.exp(n - n.cumsum(1))


def trial(m, size, c, s, dose, ranked=False, branch="own", basic=False):
    tag = name(size, c, s)
    stage = f"{tag}_{branch}_{dose}"
    dest = out / (stage + "_joint.npz")
    if ranked:
        dest = out / (stage + "_ranked.npz")
    if dest.exists():
        return
    a = cohort(c, s, "A")
    b = cohort(c if branch == "own" else branch, s, "B1")
    v = cohort(c, s, "V")
    y = a[:, -16:]
    init = np.load(out / f"{tag}_initial.npz")
    ref = np.load(out / f"{tag}_{branch}.npz")
    k = t(ref[f"kl{dose}"].argmax(1))
    first = (t(ref[f"pred{dose}"]) != y).long().argmax(1)
    idx = {
        "peak": k,
        "error": first,
        "post": t(ref[f"nll{dose}"].argmax(1)),
        "old": t(init["old"].argmax(1)),
        "cloud": t(init["cloud"].argmax(1)),
        "icl": t(ref["icl"].argmax(1)),
        "hazard": hazard(torch.tensor(ref["icl_nll"])).argmax(1).to(D),
        "position": k[t(np.random.default_rng(s + 1331).permutation(64))],
        "full": None,
    }
    from frozen import predict

    frozen = predict(
        dict(
            old=init["old"],
            entropy=init["H"],
            cloud=init["cloud"],
            crowd=init["crowd"],
            link=ref["link"],
            cos=ref["cos"],
            icl=ref["icl"],
        )
    )
    idx.update(
        first_slot=torch.zeros_like(first),
        hazard_A=hazard(torch.tensor(init["old"])).argmax(1).to(D),
        error_position=first[t(np.random.default_rng(s + 1331).permutation(64))],
        aonly_gain=t(frozen["aonly_gain"].argmax(1)),
    )
    for no in range(3):
        r = t(np.random.default_rng(781 * no + s).integers(15, size=64))
        idx[f"rand{no}"] = r + (r >= k)
    if ranked:
        from rank import selected

        idx = {label: t(ids) for label, ids in selected(init, ref, s).items()}
    if basic:
        idx = {key: idx[key] for key in ("peak", "post", "error", "full", "rand0", "rand1", "rand2")}
    schedules = np.random.default_rng(s + 300)
    batches = np.stack([schedules.permutation(64).reshape(4, 16) for _ in range(4)])
    data = {"schedule": batches, "ys": y, "by": b[:, -16:], "vy": v[:, -16:]}
    for label, slot in idx.items():
        load(m, stage)
        if slot is not None:
            data[label + "_idx"] = arr(slot)
        if label in ("peak", "rank1"):
            check(details(m, a)["nll"], ref[f"nll{dose}"], 0)
            for tag1, z, original in [("a", a, "pred"), ("b", b, "bpred"), ("v", v, "v")]:
                pred = greedy(m, z) if tag1 != "a" else aligned(m, z, t(ref[f"ok{dose}"]).bool())[0]
                if tag1 == "a" or branch == "own":
                    check(pred, ref[original + str(dose)], 0)
                data["base_" + tag1] = arr(pred == z[:, -16:])
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0, fused=True)
        for p, schedule in enumerate(batches, 1):
            for ids in schedule:
                opt.zero_grad(set_to_none=True)
                for sub in np.split(ids, 2):
                    ii = t(sub)
                    z = a[ii]
                    with torch.autocast("cuda", torch.bfloat16):
                        logit = logits(m, z)
                        if slot is None:
                            loss = F.cross_entropy(logit.flatten(0, 1), z[:, -16:].flatten()) / 2
                        else:
                            loc = slot[ii]
                            row = torch.arange(len(ii), device=D)
                            loss = F.cross_entropy(logit[row, loc], y[ii, loc]) / 2
                    loss.backward()
                del loss, logit
                page(opt, D)
                opt.step()
                opt.zero_grad(set_to_none=True)
                page(opt, "cpu")
            if p in (1, 4):
                for suffix, z in [("a", a), ("b", b), ("v", v)]:
                    data[f"{label}{p}_{suffix}"] = arr(greedy(m, z) == z[:, -16:])
        del opt
    for k in ["ys", "by", "vy"]:
        del data[k]
    save(dest, **data)
    print(stage, "joint verified", time.strftime("%T"), flush=True)


if __name__ == "__main__":
    size = int(sys.argv[1])
    m = model(size)
    for s in list(map(int, sys.argv[3:])) or seeds:
        for c in corpora:
            trial(m, size, c, s, int(sys.argv[2]))
            gc.collect()
