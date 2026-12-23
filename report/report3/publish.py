"""Generate the Markdown, three-column CSV, dedicated repair table and PDF."""

from measure import *
from pathlib import Path


def read(file):
    return pd.read_csv(out / (file + ".csv"))


def f(x):
    return f"{x:.5g}"


def pct(x):
    return f"{x:.2%}"


def table(rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [rows[0], ["---"] + ["---:"] * (len(rows[0]) - 1), *rows[1:]]
    )


def assemble():
    s = read("summary").set_index("idea")
    rep = read("repair").groupby("strategy").mean(numeric_only=True)
    selections = json.loads((out / "selection.json").read_text())
    z = pd.read_csv(out / "tokens.csv.gz")
    assert len(z) == 6144

    def row(k):
        tag = " · A-only" if k in prior else " · one-step forecast" if k in ["3A", "11"] else ""
        rate = "N/A" if k in na else pct(s.loc[k, "rate"])
        if k == "12":
            rate = "High " + rate + " / low " + pct(s.loc["12low", "rate"])
        return [labels[k] + tag, rate, f(s.loc[k, "keys"]), f(s.loc[k, "others"])]

    rows = [
        ["Idea and metric", "1. Predictability (Top-1)", "2. Key-token mean", "3. Non-key-token mean"]
    ] + [row(k) for k in ideas]
    assert [a[0].split(" · ")[0] for a in rows[1:]] == schema["rows"]
    pd.DataFrame(rows[1:], columns=rows[0]).to_csv(root / "results.csv", index=False)
    rand = rep.loc[["Random101", "Random102", "Random103"]]
    mu = rand.Again.mean()
    ci = 4.303 * rand.Again.std() / np.sqrt(3)
    held = ["41", "42", "43"]

    def chosen(seed, i):
        a = selections[seed]
        k = a["rank"][i]
        return k + ("↑" if a["d"][k] > 0 else "↓")

    def gain(k):
        return f'{rep.loc[k,"Again"]:+.2f}'

    repair = [
        [
            "Repair strategy",
            "Supervised targets per pass",
            "Gain in exact recall on A (percentage points)",
        ],
        ["Key", "64", gain("Key")],
        ["Random non-key", "64", f"{mu:+.2f} [{mu-ci:+.2f}, {mu+ci:+.2f}]"],
        ["Full", "1,024", gain("Full")],
    ]
    for i in range(4):
        repair.append(
            [
                f"Metric ranked {i+1} · " + " / ".join(chosen(seed, i) for seed in held),
                "64",
                gain("Rank" + str(i + 1)),
            ]
        )
    pd.DataFrame(repair[1:], columns=repair[0]).to_csv(root / "repair.csv", index=False)
    g = z["20"].to_numpy().reshape(384, 16)
    peak = z.key.to_numpy().reshape(384, 16).argmax(1)
    best = g == g.max(1, keepdims=True)
    credit = best[np.arange(384), peak] / best.sum(1)
    positive = g.max(1) > 0

    def mt(k):
        v = read("matched").set_index("idea").loc[k]
        return f"{f(v.key)} vs {f(v.nonkey)} across {int(v.matched_keys)} matched keys"

    def means(k):
        v = s.loc[k]
        return f'{f(v["keys"])} vs {f(v.others)}'

    def result(k):
        return f'{pct(s.loc[k,"rate"])} ({means(k)})'

    early = read("one_step")
    rapid = read("rapid")
    comp = read("competition").set_index("rule")
    variants = read("variants")
    corr = read("failure")
    skip = read("skip_matched").dropna()
    timing = corr.query("timing=='observed'").rho.to_numpy()
    n = read("audit")

    def desc(k, body):
        return "### " + schema["sections"][ideas.index(k)] + "\n\n" + body

    notes = {}
    notes["1"] = (
        f'For each A prefix, find the closest B prefix among all 1,024 candidates. Use the surprise of its actual continuation in nats. An A-only NLL baseline reached {pct(s.loc["old","rate"])}. In the separate fixed-A, single-article experiment, {int(comp.loc["link","moved"]):,} pairs of B updates moved the peak. Linked surprise caught both peaks in {pct(comp.loc["link","rate_given_move"])} of those pairs.'
    )
    notes["2"] = (
        f'Use the highest cosine in each A row. Search all 64 B articles, including off-diagonal and matching next tokens. Exact hits were {int(s.loc["2","hits"])}/384 with {s.loc["2","mae"]:.2f} tokens mean absolute error. When the peak moved between individual updates, the rule caught both peaks in {pct(comp.loc["cosine","rate_given_move"])} of pairs. The [streamed search](data/streaming.csv) with 128 clusters and eight finalists agreed with exact predictions in 97.14% of cases. It took 0.96 s per run versus 0.27 s for exhaustive scoring at this scale. [Additional checks](CHECKS.md) cover memory and other settings.'
    )
    notes["3A"] = (
        f'The raw signed means are influenced by a few very low initial probabilities. See [distribution checks](CHECKS.md). Subtract the pre-step reciprocal probability from its value after one B update. {int(early.no_positive.sum())} highlights had no positive rise. Mean distance was {early.distance.mean():.2f} tokens. One-step KL hit {pct(s.loc["stepKL","rate"])}. Across {len(rapid)} updated B items the fastest learner had mean initial perplexity rank {rapid.initial_rank.mean():.2f} (1 is highest). Its similarity to the closest final A key was {rapid.max_cosine.mean():.4f}, versus {rapid.control_cosine.mean():.4f} for the nearest initial log-perplexity control. [Match quality](data/rapid_matched.csv) varies. No A–B article prompts were identical, so there is no first-divergence test here.'
    )
    notes["3B"] = (
        "Prepend the unrelated word “cloud” and rank by absolute correct-token NLL change in nats. Every candidate retains the original prompt and prefix. This A-only rule had the highest Top-1 rate among the main rows. The separate A-only NLL baseline hit 105 peaks, three more than this rule."
    )
    notes["4"] = (
        f'Greedily generate the suffix after supplying the true token or a random replacement. The score is the drop in the fraction correct. The key-minus-other difference was {s.loc["4","keys"]-s.loc["4","others"]:+.5f}. Matching within run and position gave {mt("4")}. Pre-B entropy drop and rise hit {pct(s.loc["preHdrop","rate"])} and {pct(s.loc["preHrise","rate"])} with {int(s.loc["preHdrop","n"])} and {int(s.loc["preHrise","n"])} eligible keys. The post-B diagnostics hit {pct(s.loc["postHdrop","rate"])} and {pct(s.loc["postHrise","rate"])}.'
    )
    notes["5A"] = (
        f'Of {int(z.censored.count()):,} initially correct tokens, {int(z.censored.sum()):,} were right-censored at step 80. The main row averages negative first-failure step among observed failures. Censoring fractions were {means("censored")}. Mean time restricted to 80 steps was {means("restricted_time")}. Spearman correlations with earlier observed failure for initial perplexity, entropy, rehearsal NLL decrease and first-step B-induced NLL increase were '
        + ", ".join(f"{x:.3f}" for x in timing)
        + "."
    )
    notes["5B"] = (
        f'The primary cue is a different-topic article of equal length. Pre-B top-1 rates and means for same-topic substitution, no article and the original article were {result("related")}, {result("blank")} and {result("old")}. Post-B means for unrelated, same-topic, removed and intact cues were {means("otherpost")}, {means("relatedpost")}, {means("blankpost")} and {means("post")}.'
    )
    notes["6"] = (
        f'Count decreases across the next three transitions. The fraction with three consecutive falls was {means("fall3")}. Current log perplexity minus the next three tokens’ mean was {means("log_gap")}. Positions 14–16 remain labeled but have no window.'
    )
    notes["7"] = (
        f'For positions 4–13, average two random substitutions. The score is the mean change in perplexity of the same next three true tokens. Editing two or three tokens earlier gave {means("A2")} and {means("A3")}. Position-matched local-minus-skip means were {mt("Agap")}.'
    )
    notes["8"] = (
        f'Using the same edits and post-B intact baseline, offsets two and three gave {means("B2")} and {means("B3")}. The raw key-minus-other gap for local perturbation changed by {(s.loc["8","keys"]-s.loc["8","others"])-(s.loc["7","keys"]-s.loc["7","others"]):+.4g} perplexity units from pre-B to post-B. Position-matched contrast gave {mt("Bgap")}. Large reciprocal probabilities can dominate these means.'
    )
    notes["9"] = (
        f"Keep the candidate intact. Average suffix accuracy drops over random edits at every earlier distance. Lower scores rank first. Restricting the edited position to a non-key and matching run, distance and candidate position gave {np.average(skip.key,weights=skip.matched_keys):.5f} vs {np.average(skip.nonkey,weights=skip.matched_keys):.5f}. [Variant results](data/variants.csv) separate plausible replacements, spans, shuffles, article edits, and absolute changes in candidate probability below or above 0.05."
    )
    notes["10"] = (
        f'Subtract mean skip cost at offsets two and three from local cost. Both measure the next three correct tokens in perplexity units. Local costs are so large that the two rows coincide at the displayed precision. Local means were {means("A0")}. Skip means were '
        + " vs ".join(f((s.loc["A2", c] + s.loc["A3", c]) / 2) for c in ["keys", "others"])
        + "."
    )
    notes["11"] = (
        f'Use full-vocabulary entropy after the same first B step as Idea 3A minus pre-B entropy in nats. Low initial entropy alone hit {pct(s.loc["initial_entropylow","rate"])}. High initial entropy hit {pct(s.loc["initial_entropy","rate"])}.'
    )
    notes["12"] = (
        "Average cosine to the eight nearest other A predictor states among 1,024 per run. The two prediction directions use identical raw values."
    )
    notes["13"] = (
        f'Average forward KL over four independent weight directions of norm 0.001 times the model norm. Taking the direction with highest mean KL without key labels gave {result("largebest")}. At relative norm 0.0001, random and selected results were {result("small")} and {result("smallbest")}. With equal L2 change to the immediately preceding embedding, noise gave {result("equal_noise")} and token replacement gave {result("equal_replace")}.'
    )
    notes["14"] = (
        f'Cluster A and B predictor states into 128 groups and compute entropy in nats over observed successor clusters. Distinct successor counts were {means("degree128")}. Matching by position and occupancy bin gave {mt("14")}. With 32 clusters the entropy result was {result("branch32")} and successor counts were {means("degree32")}.'
    )
    notes["15"] = (
        f'Take maximum Jaccard overlap of the 64 most active feed-forward units against all B states at layer 12. Random B matches gave {means("random11")}. Muting the shared units changed NLL by {means("abl11")}, versus {means("ctrl11")} for equal-count random active units. Top-1 at layers 4 and 8 was {pct(s.loc["overlap3","rate"])} and {pct(s.loc["overlap7","rate"])}.'
    )
    notes["16"] = (
        f'Compare the original distribution with two B demonstrations prepended. The original result was reproduced on the same 384 highlights. Permuting demonstration answers gave {result("icl_shuffled")}. Conditional attention change on aligned context positions was {means("attention")} in total variation. Attention mass on the demonstrations was {means("mass")}.'
    )
    notes["17"] = (
        f'Ablate each of 144 heads separately and take the largest increase in correct-token NLL. Uniform random-head expectation was {means("randomhead")}. The leading head accounted for {means("headshare")} of the summed positive increases.'
    )
    notes["18"] = (
        f'Use exact greedy suffix recall. Changing the candidate reduced recall by {means("key_edit")}. Replacing only the article reduced it by {means("query_edit")}. The main metric subtracts the second drop from the first. The same contrast matched on run and position gave {mt("18")}.'
    )
    notes["19"] = (
        f'Split one token into two vocabulary pieces with identical decoded text. Use absolute change in span NLL per character. {int(s.loc["19","n"]+s.loc["19","other_n"]):,} spans qualified. Matching on character length, number of possible splits and token-frequency bin gave {mt("19")}.'
    )
    notes["20"] = (
        f'Across 6,144 single-token repairs, mean accuracy gains on the other 15 positions were {100*s.loc["20","keys"]:.2f} percentage points for keys and {100*s.loc["20","others"]:.2f} for non-keys. Keys led in four of six runs. Giving ties fractional credit, the maximum-KL position agreed with the best repair in {pct(credit.mean())} of highlights (uniform reference 6.25%). {int((~positive).sum())}/384 highlights had no positive gain. Among the {positive.sum()} with any positive gain, agreement was {pct(credit[positive].mean())}. Each intervention starts from the original post-B weights and an empty AdamW state.'
    )
    short = {
        "3B": "Prompt sensitivity",
        "5B": "Altered-cue NLL",
        "13": "Weight noise",
        "15": "Unit overlap",
        "16": "In-context KL",
        "17": "Head ablation",
    }

    def named(seed, i):
        tag = chosen(seed, i)
        return short.get(tag[:-1], tag[:-1]) + tag[-1]

    foldrows = [["Held-out seed", "Rank 1", "Rank 2", "Rank 3", "Rank 4"]] + [
        [seed] + [named(seed, i) for i in range(4)] for seed in held
    ]
    selections_text = "Each rank is a separate arm. The identifiers read left to right for held-out seeds 41, 42 and 43. ↑ takes the largest score and ↓ the smallest. We ranked absolute standardized differences on the other two seeds, using the pooled within-group standard deviation. Both orders of the evaluation seed were excluded. The [frozen selections](data/selection.json) include signed differences and the positions used in each run."
    random_text = (
        "Random selection seeds 101, 102 and 103 gave "
        + ", ".join(f"{v:+.2f}" for v in rand.Again)
        + " percentage points. The approximate 95% interval uses 4.303 × the sample standard deviation divided by √3 over the three pooled gains. It describes selection variability only. On the same 14 positions that neither method supervised, token accuracy gains were "
        + f"{rand.Key14.mean():+.2f} points for key repair and {rand.Random14.mean():+.2f} for random non-key repair."
    )
    assert (rep.Vexact == 0).all()
    valtext = "Unrepaired exact recall on A was 5/384 (1.30%). Key repair added one net highlight, the same as the random average. Full repair and rank 4 each added four. No strategy recalled a complete validation highlight in any of the 192 article–run observations."
    explanation = "Top-1 chooses the highest score within each highlight, except Idea 9 (lowest) and the two directions shown for Idea 12. Ties go to the earliest token. The denominator contains highlights whose original key is eligible. No boundary is relabeled. Each mean pools all eligible token occurrences, including non-keys in highlights with an ineligible key. N/A marks a retrospective question. Raw values have different units across rows."
    quality = "Six runs cover seeds 41–43 in both topic orders. Each has 64 unique old articles, 64 incoming articles and 32 old-topic validation articles. All 384 highlights and 6,144 target positions were processed. There were no missing or duplicate IDs within a run. Reused articles across runs are dependent. Full-vocabulary KL and the 384 peak labels agreed with the archived results. Five negative round-off values below 10⁻⁹ in magnitude were clipped to zero."
    question = "Pythia-160M learns sport and politics followed by health and crime, or the reverse. A is the first training set. B is the second. Given 64 article tokens, a summary marker and the correct previous highlight tokens, compare the full pre-B and post-B distributions at positions 1–16. The key maximizes KL(pre-B ‖ post-B). It is an observed distribution shift. The repair experiment separately tests its effect on recall."
    example = f"For example, in seed 41 forward, article 0, position 6 (token ID 16795) went from perplexity {early.before_ppl[0]:.3f} to {early.after_ppl[0]:.3f} after one B step. Idea 3A chose position 6. The actual KL also peaked at 6."
    intro = "[PDF](Shallow-Forget-Report-3.pdf) · [Main table](results.csv) · [Repair table](repair.csv) · [Methods and verification](METHODS.md) · [All token scores](data/tokens.csv.gz)"
    link = "[Run counts](data/audit.csv) · [Coverage by idea and run](data/by_run.csv) · [Position baselines](data/baseline.csv) · [Diagnostics](data/summary.csv)"
    setup = "Each arm starts at the identical post-B checkpoint with the same empty optimizer state. All 64 A sequences receive one pass in the same four batches. AdamW uses a learning rate of 0.000003. We measure greedy exact recall on 16 tokens from the article prompt alone. Full repair supervises 16 times as many targets."
    write = [
        "# Shallow forgetting on CNN/DailyMail",
        intro,
        "## Required checks before reporting any experiment",
        quality,
        link,
        "## Final results table — CNN/DailyMail only",
        table(rows),
        explanation,
        "## What are we trying to predict?",
        question,
        example,
    ]
    for k in ideas[:-1]:
        write.append(desc(k, notes[k]).replace("### Idea", "## Idea"))
    write += [
        "## " + schema["sections"][-1],
        "### Primary comparison — joint repair across all 64 A training sequences per run",
        setup,
        table(repair),
        selections_text,
        table(foldrows),
        random_text,
        valtext,
        "[Per-run recall and random draws](data/repair.csv)",
        "### Complementary test — independent repairs within each sequence",
        notes["20"],
    ]
    (root / "README.md").write_text("\n\n".join(write) + "\n")
    return locals()


if __name__ == "__main__":
    assemble()
