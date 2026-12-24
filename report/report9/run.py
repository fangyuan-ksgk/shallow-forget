"""Controlled post-A branches. See DESIGN.md. No texts or raw token IDs are exported."""

from pathlib import Path
import sys, os, hashlib, time, csv
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "report4"))
import transfer as tr
import torch
import torch.nn.functional as F

output = Path(os.getenv("TEST_OUT", str(tr.local / "association")))
output.mkdir(exist_ok=True, parents=True)
manifest = list(csv.DictReader((tr.out / "manifest.csv").open()))


def read(src, seed, split):
    x = tr.cohort(src, seed, split)
    g = [r for r in manifest if r["corpus"] == src and r["seed"] == str(seed) and r["split"] == split]
    assert len(x) == len(g) == 64
    for i, (v, r) in enumerate(zip(tr.arr(x), g)):
        assert (
            int(r["item"]) == i
            and hashlib.sha256(np.r_[v[:64], v[-16:]].astype("<i4").tobytes()).hexdigest()
            == r["tokens_sha256"]
        )
    return x


def branches(a, b, seed):
    p, y = a[:, :-16], a[:, -16:]
    q, z = b[:, :-16], b[:, -16:]
    assert not (p == q).all(1).any() and not (y == z).all(1).any()
    cat = lambda *v: torch.cat(v, 1)
    sets = {
        "replay": a,
        "conflict": cat(p, z),
        "alias": cat(q, y),
        "fresh": b,
        "rotated": cat(q, z.roll(1, 0)),
    }
    for n in [16, 32, 48]:
        sets[f"change{n}"] = cat(q[:, :n], a[:, n:])
    for n in [1, 4, 8]:
        sets[f"keep{n}"] = cat(p, y[:, :n], z[:, n:])
    # Randomized exposure with a fixed pool of 64 new documents. Complement assignment.
    mask = np.random.default_rng(seed + 9001).permutation(64) < 32
    for i in (0, 1):
        active = torch.as_tensor(mask if i == 0 else ~mask, device=a.device)[:, None]
        sets["mix" + str(i)] = cat(q, torch.where(active, y, z))
    return sets, mask


@torch.no_grad()
def baseline(m, a):
    logs = []
    masks = []
    loss = []
    for mb in a.split(8):
        lp = tr.logits(m, mb).log_softmax(-1)
        logs.append(lp.cpu())
        masks.append(lp.argmax(-1) == mb[:, -16:])
        loss.append(tr.nll(lp, mb[:, -16:]))
    return logs, torch.cat(masks), torch.cat(loss)


@torch.no_grad()
def evaluate(m, a, b, logs, step, results):
    masks = []
    nll = []
    kl = []
    alternate = []
    adopt = []
    ind = []
    other = []
    for i, (v, w) in enumerate(zip(a.split(8), b.split(8))):
        lp = tr.logits(m, v).log_softmax(-1)
        p = logs[i].to("cuda")
        pred = lp.argmax(-1)
        masks.append(pred == v[:, -16:])
        nll.append(tr.nll(lp, v[:, -16:]))
        kl.append(tr.kl(p, lp))
        alternate.append(tr.nll(lp, w[:, -16:]))
        adopt.append(pred == w[:, -16:])
        if step == 32:
            ind.append(
                F.kl_div(lp[:, 0].double(), p[:, 0].double(), log_target=True, reduction="none").sum(1)
            )
            other.append(tr.logits(m, w).argmax(-1) == w[:, -16:])
    if step == 32:
        check = torch.cat(ind)
        tr.check(check, torch.cat(kl)[:, 0], 1e-4)
        results["check"] = tr.arr(check)
        results["b_ok"] = tr.arr(torch.cat(other))
    for name, vals in [("ok", masks), ("loss", nll), ("kl", kl), ("alt", alternate), ("adopt", adopt)]:
        results[f"{name}{step}"] = tr.arr(torch.cat(vals))


@torch.inference_mode()
def cue_test(m, q, w):
    # Measure Y1 under the paired B prompt and under an unused prompt of the same source.
    probes = torch.cat([q, w], 0)
    h = m.gpt_neox(probes[:, :-16], use_cache=False).last_hidden_state[:, -1]
    lp = m.get_output_embeddings()(h).log_softmax(-1)
    return tr.arr(lp)


def go(prefix, schedule):
    m = tr.model(160)
    for seed in range(101, 109):
        for src in ["cnn", "dialog", "xsum", "arxiv"]:
            stem = f"{prefix}_{src}_{seed}"
            pending = [k for k in schedule if not (output / f"{stem}_{k}.npz").exists()]
            if not pending:
                continue
            start = time.time()
            a = read(src, seed, "A")
            b = read(src, seed, "B1")
            w = read(src, seed, "B2")
            sets, mask = branches(a, b, seed)
            if "foreign" in pending:
                source_order = ["cnn", "xsum", "dialog", "arxiv"]
                other = source_order[(source_order.index(src) + 1) % 4]
                donor = read(other, seed, "B1")
                sets["foreign"] = torch.cat([donor[:, :-16], a[:, -16:]], 1)
            state = torch.load(tr.cache / (stem + ".pt"), map_location="cpu", weights_only=True)
            m.load_state_dict(state)
            m.eval()
            logs, pre, old = baseline(m, a)
            orig = np.load(tr.out / f"{stem}_initial.npz")
            tr.check(old, orig["old"], 1e-4)
            tr.check(pre, orig["ok"], 0)
            idx = np.arange(128)
            token = np.tile(tr.arr(a[:, -16]), 2)
            init_cue = cue_test(m, b, w)[idx, token].reshape(2, 64)
            if "foreign" in pending:
                initial_foreign = cue_test(m, donor, w)[idx, token].reshape(2, 64)
            for k in pending:
                new = sets[k]
                m.load_state_dict(state)
                result = {
                    "pre": tr.arr(pre),
                    "before": tr.arr(old),
                    "diff": tr.arr(a[:, -16:] != new[:, -16:]),
                    "qdiff": tr.arr((a[:, :64] != new[:, :64]).sum(1)),
                    "mask": mask,
                }

                def cb(t):
                    if t in (1, 8, 32):
                        evaluate(m, a, new, logs, t, result)

                tr.train(m, new, seed + 10, 32, 2e-5, cb)
                cue = cue_test(m, donor if k == "foreign" else b, w)
                result.update(
                    cue_before=initial_foreign if k == "foreign" else init_cue,
                    cue_after=cue[idx, token].reshape(2, 64),
                    cue_hit=(cue.argmax(1) == token).reshape(2, 64),
                )
                if k == "fresh":
                    control = np.load(tr.out / f"{stem}_own.npz")
                    for t in (1, 8, 32):
                        result["old_kl_diff" + str(t)] = np.abs(
                            control[f"kl{t}"] - result[f"kl{t}"]
                        ).max()
                        result["old_ok_diff" + str(t)] = (control[f"ok{t}"] != result[f"ok{t}"]).sum()
                tr.save(output / f"{stem}_{k}.npz", **result)
                print(
                    stem,
                    k,
                    "time",
                    round(time.time() - start, 2),
                    "maxMiB",
                    int(torch.cuda.max_memory_allocated() / 2**20),
                    flush=True,
                )
            del state, logs


if __name__ == "__main__":
    go(sys.argv[1], sys.argv[2:])
