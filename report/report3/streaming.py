"""Streaming extension to Idea 2. Each encode holds at most 8 A articles."""

from common import *
import csv


@torch.no_grad()
def experiment(m, run):
    restore(m, run)
    a, b, _, _ = unpack(run)

    def enc(group, i, cut=15):
        x, y, _ = group
        q = torch.cat([prompt(x[i : i + 8]), y[i : i + 8, :cut]], 1)
        h = m.gpt_neox(q, use_cache=False).last_hidden_state[:, -(cut + 1) :]
        return F.normalize(h, dim=-1)

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    bank = torch.cat([enc(b, i) for i in range(0, 64, 8)]).flatten(0, 1)
    truth = reference(run)["a80_kl"].argmax(1)
    rows = []

    def push(c, k, guesses, dt, footprint, peak):
        y = arr(guesses)
        d = abs(y - truth)
        rows.append([run, c, k, (y == exact).mean(), (d == 0).mean(), d.mean(), dt, footprint, peak])

    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    tic = clock()
    scores = torch.cat([(enc(a, i) @ bank.T).amax(-1) for i in range(0, 64, 8)])
    exact = arr(scores.argmax(-1))
    tm = clock() - tic
    np.testing.assert_array_equal(exact, np.load(out / f"{run}_probes.npz")["cos"].argmax(1))
    push(0, 16, scores.argmax(1), tm, 0, torch.cuda.max_memory_allocated() - before)
    for size in [32, 128]:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        tic = clock()
        sums = enc(a, 0).flatten(0, 1)[:size].clone()
        # Update once per batch. No retained list of individual A states.
        for i in range(0, 64, 8):
            batch = enc(a, i).flatten(0, 1)
            if i == 0:
                batch = batch[size:]
            if len(batch):
                idx = (batch @ F.normalize(sums, dim=1).T).argmax(1)
                sums += F.one_hot(idx, num_classes=size).float().T @ batch
            del batch
        centers = F.normalize(sums, dim=1)
        del sums
        mapping = torch.cat([(enc(a, i) @ centers.T).argmax(-1).byte() for i in range(0, 64, 8)])
        shortlist = (centers @ bank.T).amax(1)[mapping.long()]
        setup = clock() - tic
        for k in [2, 8]:
            tic = clock()
            top = shortlist.argsort(dim=1, stable=True, descending=True)[:, :k]
            guesses = []
            for i in range(0, 64, 8):
                slots = top[i : i + 8]
                take = enc(a, i, int(slots.max()))[torch.arange(8, device=D)[:, None], slots]
                refined = torch.full((8, 16), -torch.inf, device=D).scatter_(
                    1, slots, (take @ bank.T).amax(-1)
                )
                guesses.append(refined.argmax(1))
            g = torch.cat(guesses)
            push(
                size,
                k,
                g,
                clock() - tic + setup,
                centers.numel() * 4 + mapping.numel(),
                torch.cuda.max_memory_allocated() - before,
            )
        del centers, mapping, shortlist
    print(run, "streaming search", flush=True)
    return rows


if __name__ == "__main__":
    m = model()
    rows = [row for run in runs for row in experiment(m, run)]
    with open(out / "streaming.csv", "w") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            "run clusters shortlist agreement hit distance seconds persistent_bytes peak_extra_bytes".split()
        )
        w.writerows(rows)
