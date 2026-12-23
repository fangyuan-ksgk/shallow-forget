"""One edited input at each candidate, with identical L2 budget for paired controls."""

from common import *


@torch.no_grad()
def paired(m, run):
    restore(m, run)
    x, y, _ = unpack(run)[0]
    seq = torch.cat([prompt(x), y], 1)
    torch.manual_seed(int(run[1:3]) + 710 + int(run[-1]))
    result = []
    for j in range(16):
        z = seq[:, : seq.size(1) - 16 + j]
        emb = m.get_input_embeddings()(z)

        def dist(inp):
            h = m.gpt_neox(inputs_embeds=inp, use_cache=False).last_hidden_state[:, -1]
            return m.get_output_embeddings()(h).log_softmax(-1)

        p = dist(emb)
        draws = []
        for _ in range(4):
            choices = y.ravel()[torch.randint(y.numel(), (64,), device=D)]
            while (choices == z[:, -1]).any():
                bad = choices == z[:, -1]
                choices[bad] = y.ravel()[torch.randint(y.numel(), (int(bad.sum()),), device=D)]
            alt = emb.clone()
            alt[:, -1] = m.get_input_embeddings()(choices)
            delta = (alt[:, -1] - emb[:, -1]).norm(dim=1, keepdim=True)
            noise = emb.clone()
            noise[:, -1] += delta * F.normalize(torch.randn_like(alt[:, -1]), dim=1)
            check((noise[:, -1] - emb[:, -1]).norm(dim=1), delta[:, 0], 1e-5)
            draws.append(torch.stack([kl(p, dist(alt)), kl(p, dist(noise)), delta[:, 0]]))
        result.append(torch.stack(draws))
    save(out / f"{run}_budget.npz", dict(paired=torch.stack(result, -1)))
    print(run, "input L2 control verified", flush=True)


if __name__ == "__main__":
    if all((out / f"{run}_budget.npz").exists() for run in runs):
        sys.exit(0)
    m = model()
    for run in runs:
        if not (out / f"{run}_budget.npz").exists():
            paired(m, run)
