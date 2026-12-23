from pathlib import Path
import os, sys

root = Path(__file__).resolve().parent
ref = root.parent / "report1" / "experiments" / "news"
sys.path.insert(0, str(ref))
work = Path(os.getenv("NEWS_DIR", root.parents[2] / "experiments" / "news")).resolve()
cache = Path(os.getenv("STATE_DIR", work.parent.parent / "checkpoints")).resolve()
cache.mkdir(exist_ok=True)
os.chdir(work)
from news import *
import torch.nn.functional as F

out = root / "data"
out.mkdir(exist_ok=True)
runs = [f"n{s}r{r}" for s in [41, 42, 43] for r in [0, 1]]


def unpack(run):
    s = int(run[1:3])
    a, b, v, w = sets(s)
    return (b, a, w, v) if run[-1] == "1" else (a, b, v, w)


def arr(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else x


def save(path, fields):
    with open(str(path) + ".tmp", "wb") as f:
        np.savez_compressed(f, **{k: arr(v) for k, v in fields.items()})
    os.replace(str(path) + ".tmp", path)


def restore(m, run, stage="A"):
    m.load_state_dict(torch.load(cache / f"{run}{stage}.pt", map_location="cpu", weights_only=True))
    m.eval()


def prompt(x):
    return torch.cat([x, t(tok.encode("\nSummary:")).expand(len(x), -1)], 1)


def nll(p, y):
    return -p.gather(-1, y[..., None]).squeeze(-1)


def kl(p, q):
    return (p.exp() * (p - q)).sum(-1)


def reference(run):
    return np.load(ref / (run + ".npz"))


def check(a, b, tol=1e-4):
    np.testing.assert_allclose(arr(a), arr(b), rtol=0, atol=tol)


@torch.no_grad()
def greedy(m, x, y, start=0):
    # Generate exactly to token 16. Each call sees only the supplied prefix.
    result = y.clone()
    for j in range(start, 16):
        h = m.gpt_neox(torch.cat([prompt(x), result[:, :j]], 1), use_cache=False).last_hidden_state[
            :, -1
        ]
        result[:, j] = m.get_output_embeddings()(h).argmax(-1)
    return result
