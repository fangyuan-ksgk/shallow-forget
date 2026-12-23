"""Recompute endpoint KL and implement the one-token no-training intervention."""

from transfer import *


@torch.no_grad()
def run(m, size, c, s):
    tag = name(size, c, s)
    dest = out / (tag + "_clamp.npz")
    if dest.exists():
        return
    a = cohort(c, s, "A")
    y = a[:, -16:]
    load(m, tag)
    stats, p, ha = details(m, a, keep=True)
    initial = np.load(out / f"{tag}_initial.npz")
    check(stats["nll"], initial["old"], 0)
    for key, corp, split in bank(c)[:2]:
        path = out / f"{tag}_{key}.npz"
        with np.load(path) as f:
            z = dict(f)
        if "icl_nll" not in z:
            extra = b_scores(m, a, cohort(corp, s, split), p, ha)
            for k, v in extra.items():
                if k in z:
                    check(z[k], v, 0)
                else:
                    z[k] = arr(v)
            save(path, **z)
    ref = np.load(out / f"{tag}_own.npz")
    calc = {}
    for step in ([8, 32, 80] if size == 160 else [32]):
        load(m, f"{tag}_own_{step}")
        check(details(m, a)["nll"], ref[f"nll{step}"], 0)
        d = []
        for old, batch in zip(p, a.split(8)):
            q = logits(m, batch).log_softmax(-1)
            d.append(F.kl_div(q.double(), old.to(D).double(), log_target=True, reduction="none").sum(-1))
        d = torch.cat(d)
        check(d, ref[f"kl{step}"], 1e-4)
        check(d.argmax(1), ref[f"kl{step}"].argmax(1), 0)
        calc[f"kl{step}"] = d
        basepred, _ = aligned(m, a, t(ref[f"ok{step}"]).bool())
        check(basepred, ref[f"pred{step}"], 0)
        if step != 32:
            continue
        output = []
        for pos in range(16):
            guess = basepred.clone()
            guess[:, pos] = y[:, pos]
            if pos != 15:
                for i in [0, 32]:
                    part = slice(i, i + 32)
                    b = torch.cat([a[part, :-16], guess[part, : pos + 1]], 1)
                    prior = m.gpt_neox(b, use_cache=True)
                    for j in range(pos + 1, 16):
                        if j > pos + 1:
                            prior = m.gpt_neox(
                                guess[part, j - 1 : j],
                                past_key_values=prior.past_key_values,
                                use_cache=True,
                            )
                        guess[part, j] = m.get_output_embeddings()(
                            prior.last_hidden_state[:, -1]
                        ).argmax(-1)
            # If the token was already correct, no edit occurred.
            guess[basepred[:, pos] == y[:, pos]] = basepred[basepred[:, pos] == y[:, pos]]
            assert torch.equal(guess[:, pos], y[:, pos])
            assert torch.equal(guess[:, :pos], basepred[:, :pos])
            output.append(guess == y)
        calc["clamp"] = torch.stack(output, 1)
        calc["base"] = basepred == y
        correct = t(ref["ok32"])
        exact = (correct.sum(1, keepdim=True) - correct.long()) == 15
        check(calc["clamp"].all(2), exact, 0)
    save(dest, **calc)
    print(tag, "checked", time.strftime("%T"), flush=True)


if __name__ == "__main__":
    size = int(sys.argv[1])
    m = model(size)
    for s in list(map(int, sys.argv[2:])) or seeds:
        for c in corpora:
            run(m, size, c, s)
