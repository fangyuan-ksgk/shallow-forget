"""Optional GPU extraction for Ideas 5B and 14 on four more sources."""

from pack import R, D, read, np, zipfile
import torch, sys
from scipy.special import xlogy
from scipy.cluster.vq import kmeans2
import torch.nn.functional as F

sys.path.insert(0, str(R / "report4"))
import transfer as tr


@torch.no_grad()
def main():
    m = tr.model(160)
    dest = tr.local / "probes14"
    dest.mkdir(exist_ok=True)
    files = []
    with zipfile.ZipFile(R / "report4/data/measurements.zip") as z:
        for s in tr.corpora:
            for r in tr.seeds:
                root = f"m160_{s}_{r}"
                tr.load(m, root)
                a = tr.cohort(s, r, "A")

                def losses(q):
                    return torch.cat(
                        [tr.nll(tr.logits(m, h).log_softmax(-1), h[:, -16:]) for h in q.split(8)]
                    )

                tr.check(losses(a), read(z, root + "_initial")["old"], 1e-4)
                for arm, split in [("own", "B1"), ("repeat", "B2")]:
                    p = dest / f"{root}_{arm}.npz"
                    files.append(p)
                    if p.exists():
                        continue
                    b = tr.cohort(s, r, split)
                    switched = torch.cat([b[:, :-16], a[:, -16:]], 1)
                    other = losses(switched)
                    q = torch.cat([a, b])
                    h = F.normalize(
                        torch.cat([tr.hidden(m, mb) for mb in q.split(8)]).flatten(0, 1), dim=1
                    )
                    last = F.normalize(
                        torch.cat(
                            [
                                m.gpt_neox(mb, use_cache=False).last_hidden_state[:, -1]
                                for mb in q.split(8)
                            ]
                        ),
                        dim=1,
                    )
                    centers, idx = kmeans2(tr.arr(h), 128, iter=12, minit="++", seed=r, missing="raise")
                    labels = idx.reshape(128, 16)
                    final = tr.arr(
                        (last @ F.normalize(torch.tensor(centers, device="cuda"), dim=1).T).argmax(1)
                    )
                    counts = np.zeros((128, 128), int)
                    np.add.at(counts, (idx, np.c_[labels[:, 1:], final].ravel()), 1)
                    freq = counts / counts.sum(1, keepdims=True)
                    branch = -xlogy(freq, freq).sum(1)[labels[:64]]
                    tr.save(p, other=other, branch=branch)
                print(root, flush=True)
    with zipfile.ZipFile(D / "extended.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.name)


if __name__ == "__main__":
    main()
