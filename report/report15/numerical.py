"""Recheck differences between cached and parallel argmax, without saving any text or logits."""

from intervention import *


@torch.inference_mode()
def main():
    m = tr.model(160)
    tr.load(m, "m160_arxiv_104_own_32")
    a = tr.cohort("arxiv", 104, "A")
    i = 27
    with zipfile.ZipFile(D / "solo.zip") as z:
        idx = read(z, "m160_arxiv_104_own.npz")["item"]
    rows = np.repeat(idx, 17)
    row = np.where(idx == i)[0][0] * 17 + 2
    sub = rows[row // 128 * 128 : row // 128 * 128 + 128]
    b = tr.t(sub)
    out = []
    for size, k in [(1, 0), (len(b), row % 128)]:
        x = a[b] if size > 1 else a[i : i + 1]
        for mode in ["parallel", "cached", "prefix"]:
            if mode == "cached":
                h = m.gpt_neox(x[:, :-16], use_cache=True)
                for j in range(2):
                    h = m.gpt_neox(
                        x[:, -16 + j : -15 + j], past_key_values=h.past_key_values, use_cache=True
                    )
                v = m.get_output_embeddings()(h.last_hidden_state[:, -1])[k]
            elif mode == "parallel":
                v = m.get_output_embeddings()(
                    m.gpt_neox(x[:, :-1], use_cache=False).last_hidden_state[:, -16:]
                )[k, 2]
            else:
                v = m.get_output_embeddings()(
                    m.gpt_neox(x[:, :-14], use_cache=False).last_hidden_state[:, -1]
                )[k]
            target = x[k, -14]
            logit = v[target].item()
            v[target] = -torch.inf
            out.append(f"{size},{mode},{logit-v.max().item():.10g}")
    print(out)
    (D / "numerical.csv").write_text("batch,mode,target_minus_best_other\n" + "\n".join(out) + "\n")


if __name__ == "__main__":
    main()
