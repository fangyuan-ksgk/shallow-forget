"""Matched sequential summarization. No supervision outside the target span."""

from prepare import *
from paging import page
import torch, torch.nn.functional as F, sys, time
from transformers import AutoModelForCausalLM

torch.set_num_threads(3)
torch.cuda.set_per_process_memory_fraction(0.245)
out = base / "data"
cache = local / "state"
cache.mkdir(exist_ok=True)
D = "cuda"
tokenizer = AutoTokenizer.from_pretrained(news / "pythia", local_files_only=True)


def t(x):
    return torch.as_tensor(x, dtype=torch.long, device=D)


def arr(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def save(p, **data):
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **{k: arr(v) for k, v in data.items()})
    os.replace(tmp, p)


def state(m, name):
    p = cache / (name + ".pt")
    tmp = p.with_suffix(".tmp")
    torch.save(m.state_dict(), tmp)
    os.replace(tmp, p)


def load(m, name):
    m.load_state_dict(torch.load(cache / (name + ".pt"), map_location="cpu", weights_only=True))
    m.eval()


def model(size):
    path = news / "pythia" if size == 160 else local / "pythia70"
    assert (
        AutoTokenizer.from_pretrained(path, local_files_only=True).get_vocab() == tokenizer.get_vocab()
    )
    return (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
        )
        .eval()
        .to(D)
    )


def cohort(c, s, k):
    with np.load(local / "sets.npz") as f:
        data = t(f[f"{c}{s}_{k}"])
    return torch.cat(
        [data[:, :64], t(tokenizer.encode("\nSummary:")).expand(len(data), -1), data[:, 64:]], 1
    )


mastered = os.environ.get("MASTERY") == "1"


def name(size, c, s):
    return ("m" if mastered else "p") + f"{size}_{c}_{s}"


def bank(c):
    return [("own", c, "B1"), ("repeat", c, "B2")] + [(b, b, "B1") for b in corpora if b != c]


def hidden(m, seq):
    return m.gpt_neox(seq[:, :-1], use_cache=False).last_hidden_state[:, -16:]


def logits(m, seq):
    return m.get_output_embeddings()(hidden(m, seq)).float()


def nll(lp, y):
    return -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)


def kl(p, q):
    return (p.exp() * (p - q)).sum(-1).clamp_min(0)


def check(x, y, tol=1e-5):
    np.testing.assert_allclose(arr(x), arr(y), atol=tol, rtol=0)


def train(m, z, seed, n, lr, callback=None):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0, fused=True)
    for step in range(1, n + 1):
        batch = z[t(rng.choice(len(z), 16, replace=False))]
        opt.zero_grad(set_to_none=True)
        for mb in batch.split(8):
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.cross_entropy(logits(m, mb).flatten(0, 1), mb[:, -16:].flatten()) / 2
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        del loss
        page(opt, D)
        opt.step()
        opt.zero_grad(set_to_none=True)
        page(opt, "cpu")
        if callback:
            callback(step)


@torch.no_grad()
def details(m, z, before=None, keep=False):
    feats = []
    pri = []
    records = []
    for i, batch in enumerate(z.split(8)):
        h = hidden(m, batch)
        lp = m.get_output_embeddings()(h).log_softmax(-1)
        hard = lp.argmax(-1) == batch[:, -16:]
        metrics = dict(nll=nll(lp, batch[:, -16:]), ok=hard, entropy=-(lp.exp() * lp).sum(-1))
        if before is not None:
            p = before[i].to(D)
            metrics["kl"] = kl(p, lp)
            assert torch.isfinite(metrics["kl"]).all()
        if keep:
            pri.append(lp.cpu())
            feats.append(F.normalize(h, dim=-1))
        records.append(metrics)
    stats = {k: torch.cat([r[k] for r in records]) for k in records[0]}
    if keep:
        return stats, pri, torch.cat(feats)
    return stats


@torch.no_grad()
def greedy(m, z):
    items = []
    for q in z.split(32):
        prior = m.gpt_neox(q[:, :-16], use_cache=True)
        guesses = []
        for j in range(16):
            if j:
                prior = m.gpt_neox(
                    guesses[-1][:, None], past_key_values=prior.past_key_values, use_cache=True
                )
            guesses.append(m.get_output_embeddings()(prior.last_hidden_state[:, -1]).argmax(-1))
        items.append(torch.stack(guesses, 1))
    return torch.cat(items)


@torch.no_grad()
def aligned(m, z, ok):
    # A mismatch at first error can be a near tie under two tensor shapes.
    # Recompute affected blocks using the same shape as the KL measurement.
    result = greedy(m, z)

    def first(hit):
        return torch.where(hit.all(1), 16, (~hit).long().argmax(1))

    flagged = first(result == z[:, -16:]) != first(ok)
    if flagged.any():
        for block in (torch.where(flagged)[0] // 8).unique().tolist():
            part = slice(8 * block, 8 * block + 8)
            seq = z[part].clone()
            seq[:, -16:] = 0
            for pos in range(16):
                seq[:, pos - 16] = logits(m, seq)[:, pos].argmax(1)
            result[part] = seq[:, -16:]
    check(first(result == z[:, -16:]), first(ok), 0)
    return result, flagged


@torch.no_grad()
def a_scores(m, a):
    z, p, h = details(m, a, keep=True)
    pred, changed = aligned(m, a, z["ok"])
    outputs = dict(old=z["nll"], H=z["entropy"], ok=z["ok"], pred=pred, changed=changed)
    check((outputs["pred"] == a[:, -16:]).all(1), z["ok"].all(1), 0)
    hh = h.flatten(0, 1)
    outputs["crowd"] = (hh @ hh.T).fill_diagonal_(-torch.inf).topk(8).values.mean(1).reshape(64, 16)
    for word in ["cloud", "paper", "music", "green"]:
        inp = torch.cat([t(tokenizer.encode(" " + word)).expand(64, -1), a], 1)
        outputs[word] = (details(m, inp)["nll"] - z["nll"]).abs()
    outputs["multi"] = torch.stack([outputs[k] for k in ["cloud", "paper", "music", "green"]]).mean(0)
    return outputs, p, h


@torch.no_grad()
def b_scores(m, a, b, prior, ha):
    data, _, hb = details(m, b, keep=True)
    scores = {}
    sim = ha.flatten(0, 1) @ hb.flatten(0, 1).T
    value, ix = sim.max(1)
    scores["cos"] = value.view(64, 16)
    scores["link"] = data["nll"].flatten()[ix].view(64, 16)
    scores["best"] = ix.view(64, 16)
    for method, z in [
        ("icl", b),
        ("permuted", torch.cat([b[:, :-16], b.roll(1, 0)[:, -16:]], 1)),
        ("second", b.roll(19, 0)),
    ]:
        q = torch.cat([z, z.roll(-1, 0), a], 1)
        more = details(m, q, prior)
        scores[method] = more["kl"]
        scores[method + "_nll"] = more["nll"]
    scores["delta"] = scores["icl"] - scores["permuted"]
    scores["avg"] = (scores["icl"] + scores["second"]) / 2
    scores["incoming0"] = data["nll"]
    return scores


def getA(size, c, s):
    tag = name(size, c, s)
    a = cohort(c, s, "A")
    path = out / (tag + "_initial.npz")
    torch.manual_seed(s)
    m = model(size)
    if not path.exists() or not (cache / (tag + ".pt")).exists():
        if not mastered:
            train(m, a, s, 160, 3e-5)
        else:
            assert size == 160
            load(m, f"p{size}_{c}_{s}")
            history = []

            class Reached(Exception):
                pass

            def criterion(j):
                if j % 16:
                    return
                n = int(details(m, a)["ok"].all(1).sum())
                history.append((j, n))
                if n >= 58:
                    raise Reached

            try:
                criterion(0)
                train(m, a, s + 900, 400, 1e-5, criterion)
            except Reached:
                pass
            save(out / f"{tag}_history.npz", history=history)
        state(m, tag)
        aa, prior, h = a_scores(m, a)
        save(path, **aa)
        print(tag, "initial", arr(aa["ok"]).all(1).sum(), time.strftime("%T"), flush=True)
    else:
        load(m, tag)
        pre, prior, h = details(m, a, keep=True)
        check(pre["nll"], np.load(path)["old"])
        if "changed" not in np.load(path):
            prev = dict(np.load(path))
            prev["pred"], prev["changed"] = aligned(m, a, pre["ok"])
            save(path, **prev)
    return m, a, prior, h


def run(size, c, s, branches):
    tag = name(size, c, s)
    todo = [
        (k, b, part)
        for k, b, part in bank(c)
        if k in branches
        and (not (out / f"{tag}_{k}.npz").exists() or "changed32" not in np.load(out / f"{tag}_{k}.npz"))
    ]
    if not todo:
        return
    m, a, prior, ha = getA(size, c, s)
    v = cohort(c, s, "V")
    for k, b, part in todo:
        load(m, tag)
        new = cohort(b, s, part)
        scores = b_scores(m, a, new, prior, ha)

        def callback(step):
            if step not in (1, 8, 32, 80):
                return
            observed = details(m, a, prior)
            if k not in ("own", "repeat") and step == 32:
                with torch.no_grad():
                    independent = []
                    for old, inputs in zip(prior, a.split(8)):
                        logq = logits(m, inputs).log_softmax(-1)
                        independent.append(
                            F.kl_div(
                                logq.double(), old.to(D).double(), log_target=True, reduction="none"
                            ).sum(-1)
                        )
                    independent = torch.cat(independent)
                    check(independent, observed["kl"], 1e-4)
                    check(independent.argmax(1), observed["kl"].argmax(1), 0)
                    scores["audit32"] = independent
            for metric, d in observed.items():
                scores[f"{metric}{step}"] = d
            scores[f"B{step}"] = details(m, new)["ok"]
            if step == 1:
                return
            guess, changed = aligned(m, a, observed["ok"])
            scores[f"changed{step}"] = changed
            check((guess == a[:, -16:]).all(1), observed["ok"].all(1), 0)
            scores[f"pred{step}"] = guess
            if k == "own":
                scores[f"v{step}"] = greedy(m, v)
                scores[f"bpred{step}"] = greedy(m, new)
            if (k == "own" and (size == 160 or step == 32)) or (
                size == 160 and k == corpora[(corpora.index(c) + 1) % 4] and step == 32
            ):
                state(m, f"{tag}_{k}_{step}")

        train(m, new, s + 10, 80, 2e-5, callback)
        save(out / f"{tag}_{k}.npz", **scores)
        print(
            tag,
            k,
            "done",
            *[int(arr(scores[f"ok{step}"]).all(1).sum()) for step in [1, 8, 32, 80]],
            time.strftime("%T"),
            flush=True,
        )


if __name__ == "__main__":
    size = int(sys.argv[1])
    for s in (map(int, sys.argv[3:]) if sys.argv[3:] else seeds):
        for c in corpora:
            run(size, c, s, sys.argv[2].split(","))
