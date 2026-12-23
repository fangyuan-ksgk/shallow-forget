from common import *


def replay(run):
    s = int(run[1:3])
    torch.manual_seed(s)
    a, b, v, w = unpack(run)
    x, y, _ = a
    m = model()
    z = reference(run)
    fit(m, a, 160, 3e-5, s)
    torch.save(m.state_dict(), cache / f"{run}A.pt")
    p, pre = evalset(m, a)
    check(pre["nll"], z["a0_nll"])
    print(run, "verified A", flush=True)
    p = p.cpu()
    # First error time uses all B updates, including updates omitted by the earlier archive.
    fields = {
        "target": y,
        "Btarget": b[1],
        "batch": np.random.default_rng(s + 10).choice(64, 16, replace=False),
    }

    def record(j):
        with torch.no_grad():
            if j in [1, 80]:
                q, r = evalset(m, a)
                check(r["nll"], z[f"a{j}_nll"])
                before = p.to(D)
                d = kl(before, q)
                check(d, z[f"a{j}_kl"])
                if j == 80:
                    check(d.argmax(1), z["a80_kl"].argmax(1), 0)
                    fields["peak"] = d.argmax(1)
                    independent = []
                    for ix in range(0, 64, 4):
                        sl = slice(ix, ix + 4)
                        independent.append(
                            F.kl_div(
                                q[sl].double(), before[sl].double(), log_target=True, reduction="none"
                            )
                            .sum(-1)
                            .float()
                        )
                    check(d, torch.cat(independent))
                    check(torch.cat(independent).argmax(1), fields["peak"], 0)
                    fields["kl"] = d
                mask = r["ok"]
            else:
                mask = torch.cat(
                    [logits(m, h, l).argmax(-1) == l for h, l in zip(x.split(8), y.split(8))]
                )
            timeline.append(arr(mask))

    timeline = []
    fit(m, b, 80, 2e-5, s + 10, record)
    fields["timeline"] = np.stack(timeline)
    torch.save(m.state_dict(), cache / f"{run}B.pt")
    restore(m, run)
    fit(m, a, 1, 2e-5, s + 10)
    fields["rehearsal"] = evalset(m, a)[1]["nll"]
    save(out / f"{run}_replay.npz", fields)
    print(run, "verified B and 80 steps", flush=True)


if __name__ == "__main__":
    for r in sys.argv[1:] or runs:
        if not (out / f"{r}_replay.npz").exists():
            replay(r)
