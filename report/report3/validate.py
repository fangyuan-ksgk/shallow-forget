"""Independent checks of evaluation alignment, repair step and visibility, across all runs."""

from common import *
from independent import lr


def audit(run, m):
    r = np.load(out / f"{run}_replay.npz")
    p = np.load(out / f"{run}_probes.npz")
    solo = np.load(out / f"{run}_solo.npz")
    joint = np.load(out / f"{run}_joint.npz")
    ids = unpack(run)
    x, y, _ = ids[0]
    check(joint["A"], y, 0)
    check(joint["V"], ids[2][1], 0)
    restore(m, run)
    rows = {}
    with torch.no_grad():
        # Match the original tensor dimensions while independently changing the
        # inaccessible continuation. This isolates position and causal masking.
        for stage, step in [("B", 80), ("A", 0)]:
            restore(m, run, stage)
            reference_loss = reference(run)[f"a{step}_nll"]
            for k in range(16):
                values = []
                for i in range(0, 64, 8):
                    target = y[i : i + 8]
                    q = torch.cat(
                        [prompt(x[i : i + 8]), target[:, :k], torch.zeros_like(target[:, k:15])], 1
                    )
                    h = m.gpt_neox(q, use_cache=False).last_hidden_state[:, -16:]
                    logp = m.get_output_embeddings()(h).log_softmax(-1)
                    values.append(nll(logp[:, k], target[:, k]))
                check(torch.cat(values), reference_loss[:, k], 0)
        rows["prefix_checks"] = np.array([1024, 1024])
        e = np.load(out / f"{run}_edits.npz")
        for k in [0, 7, 14]:
            for name, xx in [("local", x), ("query", ids[1][0]), ("intact", x)]:
                yy = y[:2].clone()
                if name == "local":
                    yy[:, k] = t(e["replacements"][0, :2, k])
                g = greedy(m, xx[:2], yy, k + 1)
                ok = g[:, k + 1 :] == y[:2, k + 1 :]
                check(ok.float().mean(1), e[name][:2, k, 1])
                check(ok.all(1), e[name][:2, k, 2], 0)
        original = np.load(ref / f"check{run}.npz")
        check(p["overlap11"], np.maximum(original["share"], original["same"]))
        check(p["icl"], original["icl_true"])
    # Match the baseline decoder to the fixed-length, single-item repair kernel.
    # Cache and batch shape can affect argmax near a tie. Retain both traces.
    restore(m, run, "B")
    with torch.no_grad():
        inputs = prompt(x)
        base = t(solo["base"]).clone()
        for i in range(64):
            for _ in range(17):
                h = m.gpt_neox(
                    torch.cat([inputs[i : i + 1], base[i : i + 1, :-1]], 1), use_cache=False
                ).last_hidden_state[:, -16:]
                opt_tokens = m.get_output_embeddings()(h).argmax(-1)
                if torch.equal(opt_tokens, base[i : i + 1]):
                    break
                base[i : i + 1] = opt_tokens
            else:
                raise ValueError("No fixed point")
        check((base == y).all(1), reference(run)["a80_ok"].all(1), 0)
        print(
            run,
            "predicted token differences for cached vs fixed shape",
            int((base != t(joint["BaseA"])).sum()),
            "correctness differences",
            int(((base == y) != (t(joint["BaseA"]) == y)).sum()),
            flush=True,
        )
        rows["matched_base"] = base
    # Direct sequential decoding and the library optimizer are independent of the graph implementation.
    for ix, j in [(0, 0), (1, 7), (2, 15), (3, int(r["peak"][3]))]:
        restore(m, run, "B")
        opt = torch.optim.AdamW(m.parameters(), lr=lr, fused=True, weight_decay=0)
        opt.zero_grad(set_to_none=True)
        q = logits(m, x[ix : ix + 1], y[ix : ix + 1])
        loss = F.cross_entropy(q[:, j], y[ix : ix + 1, j])
        loss.backward()
        opt.step()
        del opt
        m.zero_grad(set_to_none=True)
        guess = greedy(m, x[ix : ix + 1], y[ix : ix + 1])
        check(guess[0], solo["pred"][ix, j], 0)
        rows[f"trial_{ix}_{j}"] = guess[0]
    print(run, "prefixes, suffixes, overlap, KL and independent repairs verified", flush=True)
    save(out / f"{run}_check.npz", rows)


if __name__ == "__main__":
    m = model()
    for run in sys.argv[1:] or runs:
        if not (out / f"{run}_check.npz").exists() or "prefix_checks" not in np.load(
            out / f"{run}_check.npz"
        ):
            audit(run, m)
