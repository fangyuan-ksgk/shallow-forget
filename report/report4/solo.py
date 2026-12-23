"""Independent repair intervention. No B labels are needed to train or decode any repair."""

from transfer import *
import gc

lr = 3e-6


def match_model(m, tag, branch, dose, z):
    load(m, f"{tag}_{branch}_{dose}")
    ref = np.load(out / f"{tag}_{branch}.npz")
    check(details(m, z)["nll"], ref[f"nll{dose}"], 0)
    return t(ref[f"pred{dose}"])


def sweep(m, size, c, s, branch, dose):
    tag = name(size, c, s)
    z = cohort(c, s, "A")
    y = z[:, -16:]
    key = f"{tag}_{branch}_{dose}_solo"
    target = out / (key + ".npz")
    partial = cache / (key + ".npz")
    if target.exists():
        with np.load(target) as old:
            if "baseline_checks" in old or not old["decoder_changes"].any():
                return
    tic = time.monotonic()
    start = match_model(m, tag, branch, dose, z)
    params = list(m.parameters())
    orig = [p.detach().clone() for p in params]
    seq = z[:1].clone()
    slot = t([0])
    guess = start[:1].clone()

    def train_one():
        with torch.no_grad():
            torch._foreach_copy_(params, orig)
        m.zero_grad(set_to_none=True)
        h = hidden(m, seq).index_select(1, slot)[:, 0]
        loss = F.cross_entropy(m.get_output_embeddings()(h), seq[:, -16:].index_select(1, slot)[:, 0])
        loss.backward()
        with torch.no_grad():
            for p in params:
                p.addcdiv_(p.grad, p.grad.abs().add_(1e-8), value=-lr)

    @torch.no_grad()
    def forward():
        q = logits(m, torch.cat([seq[:, :-16], guess], 1)).argmax(-1)
        stable = (q == guess).all()
        guess.copy_(q)
        return stable

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            train_one()
            forward()
    torch.cuda.current_stream().wait_stream(stream)
    m.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    g = torch.cuda.CUDAGraph()
    h = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        train_one()
    with torch.cuda.graph(h):
        stable = forward()

    def decode(initial):
        guess.copy_(initial)
        for j in range(1, 17):
            h.replay()
            if bool(stable):
                break
        return guess.clone(), j

    preds = []
    steps = []
    bases = []
    if partial.is_file():
        with np.load(partial) as q:
            preds = list(q["preds"])
            steps = list(q["steps"])
            bases = list(q["bases"])
    for i in range(len(preds), 64):
        seq.copy_(z[i : i + 1])
        choices = []
        iters = []
        with torch.no_grad():
            torch._foreach_copy_(params, orig)
        basepred, _ = decode(start[i : i + 1])
        bases.append(arr(basepred[0]))
        for j in range(16):
            slot.fill_(j)
            g.replay()
            q, count = decode(basepred)
            choices.append(q)
            iters.append(count)
        preds.append(arr(torch.cat(choices)))
        steps.append(iters)
        if (i + 1) % 8 == 0:
            save(partial, preds=np.stack(preds), steps=steps, bases=np.stack(bases))
            print(key, i + 1, round(time.monotonic() - tic, 1), "seconds", flush=True)
    truth = arr(y)
    answer = np.stack(preds)
    basepred = np.stack(bases)
    # The baseline for independent repair must use the same tensor dimensions as its update.
    mismatches = np.flatnonzero(np.any(basepred != arr(start), axis=1))
    baselines = []
    with torch.no_grad():
        torch._foreach_copy_(params, orig)
        for i in mismatches:
            r = t(basepred[i : i + 1]).clone().zero_()
            k0 = int(np.flatnonzero(basepred[i] != arr(start)[i])[0])
            for k in range(16):
                logit = logits(m, torch.cat([z[i : i + 1, :-16], r], 1))[0, k]
                r[0, k] = logit.argmax()
                if k == k0:
                    margin = float(logit.max() - logit[start[i, k]])
            check(r[0], basepred[i], 0)
            baselines.append(
                [
                    i,
                    k0,
                    margin,
                    float((basepred[i] == truth[i]).all()),
                    float((arr(start)[i] == truth[i]).all()),
                ]
            )
            print(key, "same-shape sequential baseline verified", baselines[-1], flush=True)
    assert answer.shape == (64, 16, 16)
    # Cross-check a first, middle and last position using independent torch AdamW.
    # Save only correctness masks for publication.
    orig = [w.cpu() for w in orig]
    del g, h
    m.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    diagnostics = []
    for i, j in [(0, 0), (1, 7), (2, 15)]:
        # Try an independent full matrix projection. If it disagrees, match
        # the vocabulary projection shape while retaining the library optimizer.
        for mode in range(3):
            with torch.no_grad():
                for w, w0 in zip(params, orig):
                    w.copy_(w0)
            m.zero_grad(set_to_none=True)
            seqi = z[i : i + 1]
            logit = (
                logits(m, seqi)[:, j] if mode == 0 else m.get_output_embeddings()(hidden(m, seqi)[:, j])
            )
            loss = F.cross_entropy(logit, y[i : i + 1, j])
            loss.backward()
            if mode < 2:
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=0, fused=True)
                opt.step()
                del opt
            else:
                with torch.no_grad():
                    for w in params:
                        w.addcdiv_(w.grad, w.grad.abs() + 1e-8, value=-lr)
            m.zero_grad(set_to_none=True)
            with torch.no_grad():
                resolved = basepred[i : i + 1].copy()
                for k in range(16):
                    feed = torch.cat([z[i : i + 1, :-16], t(resolved)], 1)
                    resolved[0, k] = int(logits(m, feed)[0, k].argmax())
                if np.array_equal(resolved[0], answer[i, j]):
                    break
                k = int(np.where(resolved[0] != answer[i, j])[0][0])
                reference = t(answer[i, j][None])
                all_logits = logits(m, torch.cat([z[i : i + 1, :-16], reference], 1))
                margin = float(all_logits[0, k].max() - all_logits[0, k, reference[0, k]])
                diagnostics.append(
                    [
                        i,
                        j,
                        mode,
                        k,
                        margin,
                        int(((resolved[0] == truth[i]) != (answer[i, j] == truth[i])).sum()),
                    ]
                )
                print(key, "reference mismatch", diagnostics[-1], flush=True)
        check(resolved[0], answer[i, j], 0)
    save(
        target,
        ok=answer == truth[:, None, :],
        base=basepred == truth,
        steps=steps,
        decoder_changes=(arr(start) != basepred),
        checked=[0, 7, 15],
        baseline_checks=np.asarray(baselines, float).reshape(-1, 5),
        differences=np.asarray(diagnostics, float).reshape(-1, 6),
    )
    print(key, "verified", flush=True)


def runblock(size, dose, mode, seedlist):
    m = model(size)
    for s in seedlist:
        for idx, c in enumerate(corpora):
            branch = "own" if mode == "own" else corpora[(idx + 1) % 4]
            sweep(m, size, c, s, branch, dose)
            m.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    runblock(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], list(map(int, sys.argv[4:])) or seeds)
