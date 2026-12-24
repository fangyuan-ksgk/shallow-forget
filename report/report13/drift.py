"""Compare post-B rollout distributions to the original A path at slots 9..16."""

from analyze import D, old, read, zipfile, np, pd, bounds, weights


def compute():
    import sys, torch

    sys.path.insert(0, str(D.parent / "report4"))
    import transfer as tr

    folder = tr.local / "drift13"
    folder.mkdir(exist_ok=True)
    files = []
    with torch.inference_mode(), zipfile.ZipFile(D.parent / "report4/data/measurements.zip") as z:
        m = tr.model(160)
        for i, s in enumerate(old):
            for r in tr.seeds:
                stem = f"p160_{s}_{r}"
                path = folder / (stem + ".npz")
                files.append(path)
                if path.exists():
                    continue
                j = np.flatnonzero(read(z, stem + "_initial")["ok"].all(1))
                a = tr.cohort(s, r, "A")[tr.t(j)]
                out = {"item": j}
                if len(a):
                    tr.load(m, stem)
                    ref = torch.cat([tr.logits(m, q)[:, -8:].log_softmax(-1) for q in a.split(8)])
                    assert (ref.argmax(-1) == a[:, -8:]).all()
                    for b in ["own", old[(i + 1) % 4]]:
                        tr.load(m, stem + "_" + b + "_32")
                        for k in [0, 1, 4, 8]:
                            hits = []
                            div = []
                            for t, q in enumerate(a.split(32)):
                                cache = None
                                inp = q[:, : k - 16]
                                guesses = []
                                drift = []
                                for pos in range(k, 16):
                                    h = m.gpt_neox(inp, past_key_values=cache, use_cache=True)
                                    cache = h.past_key_values
                                    scores = m.get_output_embeddings()(h.last_hidden_state[:, -1:])
                                    inp = scores.argmax(-1)
                                    guesses.append(inp)
                                    if pos >= 8:
                                        drift.append(
                                            tr.kl(
                                                ref[t * 32 : t * 32 + len(q), pos - 8],
                                                scores[:, 0].log_softmax(-1),
                                            )
                                        )
                                hits.append(torch.cat(guesses, 1) == q[:, k - 16 :])
                                div.append(torch.stack(drift, 1))
                            out[b + "hit" + str(k)] = torch.cat(hits)
                            out[b + "kl" + str(k)] = torch.cat(div)
                tr.save(path, **out)
                print(stem, len(j), flush=True)
    with zipfile.ZipFile(D / "drift.zip", "w", zipfile.ZIP_DEFLATED) as f:
        for path in files:
            f.write(path, path.name)


def summarize():
    blocks = []
    diff = 0
    checks = []
    with zipfile.ZipFile(D / "drift.zip") as z, zipfile.ZipFile(D / "decoded.zip") as h, zipfile.ZipFile(
        D.parent / "report4/data/measurements.zip"
    ) as raw:
        assert len(z.namelist()) == 32
        for name in sorted(z.namelist()):
            stem = name[:-4]
            _, s, r = stem.split("_")
            d = read(z, stem)
            j = d["item"]
            assert np.array_equal(j, np.flatnonzero(read(raw, stem + "_initial")["ok"].all(1)))
            if not len(j):
                continue
            for b in ["own", old[(old.index(s) + 1) % 4]]:
                hit = read(h, stem + "_" + b)
                post = read(raw, stem + "_" + b)
                ref = post["kl32"][j, -8:]
                for k in [0, 1, 4, 8]:
                    mask = d[b + "hit" + str(k)]
                    diff += np.any(mask != hit["hit" + str(k)][j], axis=1).sum()
                    kl = d[b + "kl" + str(k)]
                    assert np.isfinite(kl).all() and (kl >= 0).all()
                    same = np.cumprod(np.c_[np.ones(len(j)), mask[:, :-1]], 1)[:, -8:].astype(bool)
                    checks.extend(abs(kl[same] - ref[same]))
                    blocks.append(
                        pd.DataFrame(
                            dict(
                                seed=int(r),
                                arm="own" if b == "own" else "cross",
                                source=s,
                                item=j,
                                k=k,
                                lost=~post["ok32"][j].all(1),
                                tf_kl=ref.mean(1),
                                kl=kl.mean(1),
                                base=d[b + "kl0"].mean(1),
                                tail=mask[:, -8:].mean(1),
                            )
                        )
                    )
    a = pd.concat(blocks, ignore_index=True)
    assert len(a) == 2 * 488 * 4
    print("drift comparisons", len(a), "trajectories differing by batch shape", diff)
    print("same-history KL differences", len(checks), np.mean(checks), np.max(checks))
    assert diff == 0 and np.mean(checks) < 0.001 and np.max(checks) < 0.01
    out = []
    for (arm, k), v in a.groupby(["arm", "k"]):
        for subset, x in [("all", v), ("lost", v[v.lost])]:
            g = (x.kl - x.base).groupby(x.seed).agg(["sum", "size"])
            c, w = weights(len(g))
            lo, hi = bounds((c @ g["sum"].values) / (c @ g["size"].values), w)
            out.append(
                dict(
                    arm=arm,
                    k=k,
                    subset=subset,
                    n=len(x),
                    tf_kl=x.tf_kl.mean(),
                    kl=x.kl.mean(),
                    median=x.kl.median(),
                    change=(x.kl - x.base).mean(),
                    low=lo,
                    high=hi,
                    tail=x["tail"].mean(),
                    below_01=(x.kl <= 0.1).mean(),
                )
            )
    pd.DataFrame(out).to_csv(D / "drift.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    import sys

    if "--gpu" in sys.argv:
        compute()
    else:
        summarize()
