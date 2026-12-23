"""Candidate-preserving and local edits for Ideas 4, 7–10 and 18."""

from common import *
import re


@torch.no_grad()
def edit(m, run):
    a, b, _, _ = unpack(run)
    x, y, _ = a
    u = b[0]
    rng = np.random.default_rng(int(run[1:3]) + 50)
    results = {}

    def substitute():
        yy = t(rng.choice(arr(y).ravel(), size=y.shape))
        while (yy == y).any():
            bad = yy == y
            yy[bad] = t(rng.choice(arr(y).ravel(), size=int(bad.sum())))
        return yy

    rep, second = substitute(), substitute()
    results["replacements"] = torch.stack([rep, second])

    def loss(xx, yy):
        return torch.cat(
            [nll(logits(m, a, b).log_softmax(-1), b) for a, b in zip(xx.split(8), yy.split(8))]
        )

    for stage in ["B", "A"]:
        restore(m, run, stage)
        intact = loss(x, y)
        check(intact, reference(run)["a" + ("0" if stage == "A" else "80") + "_nll"])
        changes = []
        for alt in (rep, second):
            matrix = []
            for j in range(13):
                q = y.clone()
                q[:, j] = alt[:, j]
                matrix.append(loss(x, q))
            changes.append(torch.stack(matrix, 1))
        results[stage] = torch.stack(changes)
    # First change to a plausible alternative under each original prefix.
    logits2 = torch.cat([logits(m, z, w).topk(2).indices for z, w in zip(x.split(8), y.split(8))])
    plausible = torch.where(logits2[:, :, 0] == y, logits2[:, :, 1], logits2[:, :, 0])
    # Prefer a number or capitalized piece also found in the highlight.
    entity = x.clone()
    eligible = np.zeros(64, bool)
    for i, record in enumerate(arr(x)):
        choices = []
        for j, w in enumerate(record):
            text = tok.decode([int(w)]).strip()
            if w in arr(y[i]) and re.fullmatch(r"([A-Z][a-z]{2,}|[0-9]+)", text):
                choices.append(j)
        if choices:
            j = choices[0]
            eligible[i] = True
            entity[i, j] = tok.encode(
                " 8" if tok.decode([int(record[j])]).strip().isdigit() else " Morgan"
            )[0]
            if entity[i, j] == x[i, j]:
                entity[i, j] = tok.encode(" 9")[0]
    results["entity_eligible"] = eligible
    rel = x.reshape(2, 32, -1).roll(1, 1).reshape_as(x)

    def evaluate(inputs, j):
        # Output P(correct candidate), suffix token accuracy and suffix exact match.
        outputs = []
        for block in torch.cat(inputs).split(64):
            n = len(block)
            q = block[:, : -16 + j + 1]
            h = m.gpt_neox(q, use_cache=True)
            past = h.past_key_values
            prob = (
                m.get_output_embeddings()(h.last_hidden_state[:, -2])
                .softmax(-1)
                .gather(1, block[:, j - 16, None])[:, 0]
            )
            preds = []
            for k in range(j + 1, 16):
                if k > j + 1:
                    h = m.gpt_neox(preds[-1][:, None], past_key_values=past, use_cache=True)
                preds.append(m.get_output_embeddings()(h.last_hidden_state[:, -1]).argmax(1))
            ok = torch.stack(preds, 1) == block[:, j - 15 :]
            outputs.append(torch.stack([prob, ok.float().mean(1), ok.all(1).float()], 1))
        return torch.cat(outputs).reshape(len(inputs), 64, 3)

    def pack(xx, yy):
        return torch.cat([prompt(xx), yy], 1)

    for j in range(15):
        baseline = pack(x, y)
        q = y.clone()
        q[:, j] = rep[:, j]
        rows = {
            "intact": baseline,
            "local": pack(x, q),
            "query": pack(u, y),
            "related": pack(rel, y),
            "entity": pack(entity, y),
        }
        for d in range(1, j + 1):
            q = y.clone()
            q[:, j - d] = rep[:, j - d]
            rows["skip" + str(d)] = pack(x, q)
            if d in (1, 3, 6):
                q[:, j - d] = plausible[:, j - d]
                rows["likely" + str(d)] = pack(x, q)
        for d in (1, 5):
            if j > d:
                q = y.clone()
                sl = slice(j - d - 1, j - d + 1)
                q[:, sl] = rep[:, sl]
                rows["span" + str(d)] = pack(x, q)
                q[:, sl] = y[:, sl].flip(1)
                rows["shuffle" + str(d)] = pack(x, q)
        scores = evaluate(list(rows.values()), j)
        if j in (0, 6, 14):
            direct = greedy(m, x[:4], y[:4], j + 1)[:, j + 1 :]
            check((direct == y[:4, j + 1 :]).float().mean(1), scores[0, :4, 1])
        for key, value in zip(rows, scores):
            results.setdefault(key, np.full((64, 15, 3), np.nan, np.float32))[:, j] = arr(value)
        if j % 5 == 4:
            print(run, j + 1, "suffix positions", flush=True)
    save(out / f"{run}_edits.npz", results)


if __name__ == "__main__":
    m = model()
    for run in sys.argv[1:] or runs:
        if not (out / f"{run}_edits.npz").exists():
            edit(m, run)
