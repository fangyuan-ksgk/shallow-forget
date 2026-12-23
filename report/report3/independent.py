"""Independent one-label repairs. Fresh AdamW, zero decay, step 1 in closed form."""

from common import *

lr = 3e-6


def batch(run, m):
    restore(m, run, "B")
    x, y, _ = unpack(run)[0]
    base = greedy(m, x, y)
    check((base == y).all(1), reference(run)["a80_ok"].all(1), 0)
    seq = torch.cat([prompt(x), y], 1)
    inp = seq[:1].clone()
    j = t([0])
    guess = base[:1].clone()
    origin = [p.detach().clone() for p in m.parameters()]
    params = list(m.parameters())

    def step():
        with torch.no_grad():
            torch._foreach_copy_(params, origin)
        m.zero_grad(set_to_none=True)
        h = m.gpt_neox(inp[:, :-1], use_cache=False).last_hidden_state[:, -16:]
        loss = F.cross_entropy(
            m.get_output_embeddings()(h.index_select(1, j)[:, 0]), inp[:, -16:].index_select(1, j)[:, 0]
        )
        loss.backward()
        with torch.no_grad():
            for p in params:
                p.addcdiv_(p.grad, p.grad.abs().add_(1e-8), value=-lr)

    @torch.no_grad()
    def advance():
        # Parallel fixed-point decoding. The first k positions are final after k iterations.
        z = torch.cat([inp[:, :-16], guess[:, :-1]], 1)
        h = m.gpt_neox(z, use_cache=False).last_hidden_state[:, -16:]
        q = m.get_output_embeddings()(h).argmax(-1)
        same = (q == guess).all()
        guess.copy_(q)
        return same

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
            advance()
    torch.cuda.current_stream().wait_stream(stream)
    m.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    g = torch.cuda.CUDAGraph()
    h = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    with torch.cuda.graph(h):
        same = advance()
    target = out / f"{run}_solo.npz"
    tmp = cache / f"{run}_partial.npz"
    done = []
    iters = []
    if tmp.exists():
        with np.load(tmp) as part:
            done = list(part["pred"])
            iters = list(part["steps"])
    for i in range(len(done), 64):
        inp.copy_(seq[i : i + 1])
        pred = []
        counts = []
        for slot in range(16):
            j.fill_(slot)
            guess.copy_(base[i : i + 1])
            g.replay()
            for count in range(1, 17):
                h.replay()
                if bool(same):
                    break
            if i == 0 and slot in (0, 7, 15):
                direct = greedy(m, x[:1], y[:1])
                check(direct, guess, 0)
            pred.append(guess.clone())
            counts.append(count)
        done.append(arr(torch.cat(pred)))
        iters.append(counts)
        if (i + 1) % 4 == 0 or i == 0:
            print(run, i + 1, "mean iterations", np.mean(iters), flush=True)
            save(tmp, dict(pred=np.stack(done), steps=np.stack(iters)))
    save(target, dict(pred=np.stack(done), steps=np.stack(iters), base=base))


if __name__ == "__main__":
    m = model()
    for run in sys.argv[1:] or runs:
        import fcntl

        with (cache / f"{run}.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if not (out / f"{run}_solo.npz").exists():
                batch(run, m)
                m.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
