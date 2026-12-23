"""Which token failed, and how much does its selective repair help? CPU only."""

from summarize import *


def mechanisms():
    raw = zipfile.Path(home / "data" / "measurements.zip")
    out = []
    breakdown = []
    examples = []
    for model, c, s in itertools.product([160, 70, 1160], corpora, seeds):
        tag = f"p{model}_{c}_{s}" if model != 1160 else f"m160_{c}_{s}"
        if not (raw / f"{tag}_own.npz").exists():
            continue
        a = get(raw / f"{tag}_initial.npz")
        b = get(raw / f"{tag}_own.npz")
        pre = a["ok"].all(1)
        sc = features(a, b)
        for dose in [8, 32, 80]:
            info = dict(model=model, corpus=c, seed=s, dose=dose)
            teacher = b[f"ok{dose}"]
            greedy = b[f"pred{dose}"]
            kl = b[f"kl{dose}"]
            first = (~teacher).argmax(1)
            peak = kl.argmax(1)
            assert np.array_equal(first, (~greedy).argmax(1))
            miss = (~teacher).sum(1)
            assert np.array_equal(miss == 0, greedy.all(1))
            lost = pre & (miss > 0)
            row = np.arange(64)
            n = a["old"].astype(float)
            m = b[f"nll{dose}"].astype(float)
            # Two-category KL based on the probability of the true token.
            pn = np.exp(-n)
            pm = np.exp(-m)
            eps = 1e-30
            binary = pn * (m - n) + (1 - pn) * np.log(np.maximum(1 - pn, eps) / np.maximum(1 - pm, eps))
            valid = (n > 0) & (
                m > 1e-3
            )  # FP32 rounded log probabilities near 0 do not resolve complementary mass.
            if valid.any():
                assert (binary - kl)[valid].max() < 0.001
            for subset, keep in [("all", np.ones(64, bool)), ("failed", miss > 0), ("lost", lost)]:
                i = row[keep]
                k = peak[i]
                e = first[i]
                v = valid[i, k]
                flips = a["ok"] & ~teacher
                baseline = flips[i].sum(1) - flips[i, k].astype(int)
                breakdown.append(
                    dict(
                        **info,
                        subset=subset,
                        n=len(i),
                        initial=pre.sum(),
                        slot1=(e == 0).sum(),
                        single=(miss[i] == 1).sum(),
                        peak_single=((miss[i] == 1) & (k == e)).sum(),
                        misses=miss[i].sum(),
                        greedy_wrong=(~greedy[i]).sum(),
                        peak_at_error=(e == k).sum(),
                        peak_before=(k < e).sum(),
                        peak_wrong=(~teacher[i, k]).sum(),
                        peak_flip=flips[i, k].sum(),
                        nonkey_flip=baseline.sum(),
                        peak_new_error_and_only=((k == e) & (miss[i] == 1) & pre[i]).sum(),
                        valid=v.sum(),
                        key_binary_share=safe(binary[i, k][v] / kl[i, k][v]),
                        mean_peak=safe(k + 1),
                        mean_error=safe(e[miss[i] > 0] + 1),
                    )
                )
            for method in ("solo", "clamp"):
                if method == "clamp" and dose != 32:
                    continue
                path = raw / (f"{tag}_own_{dose}_solo.npz" if method == "solo" else f"{tag}_clamp.npz")
                if not path.exists():
                    continue
                z = get(path)
                result = z["ok" if method == "solo" else "clamp"]
                base = z["base"]
                if method == "clamp":
                    assert np.array_equal(result.all(2), (teacher.sum(1, keepdims=True) - teacher) == 15)
                delta = result.astype(float) - base[:, None, :]
                slots = np.arange(16)
                gains = (delta.sum(2) - np.diagonal(delta, axis1=1, axis2=2)) / 15
                choices = dict(error=first, peak=peak, first_slot=np.zeros_like(first), post=m.argmax(1))
                for label in (
                    "cloud",
                    "icl",
                    "hazard_A",
                    "aonly_gain",
                    "aonly_first",
                    "all_gain",
                    "old",
                    "old_error",
                ):
                    choices[label] = sc[label].argmax(1)
                for label, slot in choices.items():
                    other = paired(result, base, slot, choices["first_slot"])["gap"]
                    vs_err = paired(result, base, slot, first)["gap"]
                    vs_peak = paired(result, base, slot, peak)["gap"]
                    self_gain = delta[row, slot, slot]
                    changed = delta[row, slot]
                    upstream = (changed * (slots < slot[:, None])).sum(1)
                    downstream = (changed * (slots > slot[:, None])).sum(1)
                    assert np.allclose(upstream + downstream, 15 * gains[row, slot])
                    if method == "clamp":
                        assert not upstream.any()
                    for group, mask in [
                        ("all", np.ones(64, bool)),
                        ("lost", lost),
                        ("single", lost & (miss == 1)),
                        ("multiple", lost & (miss > 1)),
                        ("late", lost & (first > 0)),
                    ]:
                        i = row[mask]
                        j = slot[i]
                        if len(i) == 0:
                            continue
                        pick = gains[i, j]
                        # Average over every uniform slot permutation within the same subset and block (allow fixed points).
                        placebo = gains[i][:, j].mean(1)
                        out.append(
                            dict(
                                **info,
                                subset=group,
                                method=method,
                                rule=label,
                                n=len(i),
                                gain=pick.mean(),
                                placebo=placebo.mean(),
                                adjusted=(pick - placebo).mean(),
                                vs_first=other[i].mean(),
                                vs_error=vs_err[i].mean(),
                                vs_peak=vs_peak[i].mean(),
                                own=self_gain[i].mean(),
                                up=upstream[i].mean(),
                                down=downstream[i].mean(),
                                upstream_n=j.sum(),
                                downstream_n=(15 - j).sum(),
                                at_error=(j == first[i]).sum(),
                                at_peak=(j == peak[i]).sum(),
                                first_slot=(j == 0).sum(),
                                exact=result[i, j].all(1).sum(),
                                before=base[i].all(1).sum(),
                                hurt=(pick < 0).sum(),
                                help=(pick > 0).sum(),
                            )
                        )
                if dose == 32 and model in (160, 1160):
                    for i in row:
                        record = dict(
                            **info,
                            method=method,
                            item=i,
                            learned=pre[i],
                            lost=lost[i],
                            miss=miss[i],
                            peak=peak[i] + 1,
                            first=first[i] + 1 if miss[i] else None,
                        )

                        def show(arr):
                            return "".join("1" if q else "0" for q in arr)

                        record.update(
                            pre=show(a["pred"][i]),
                            teacher=show(teacher[i]),
                            free=show(base[i]),
                            peak_repair=show(result[i, peak[i]]),
                            error_repair=show(result[i, first[i]]),
                        )
                        examples.append(record)
    for df, name in [(out, "contrasts"), (breakdown, "where"), (examples, "examples")]:
        if df:
            write(df, name)


if __name__ == "__main__":
    mechanisms()
