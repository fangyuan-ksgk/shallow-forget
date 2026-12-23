# Shallow Forget | Research handoff

## Opening message for a fresh discussion

I am studying whether LLM forgetting concentrates at a few retrieval positions, whether we can identify those positions before new training, and whether fixing them improves retention efficiently. Please read the attached report and scripts as empirical evidence. First explain the strongest result and strongest alternative explanation. Then audit the original two-path task, the controlled conflict extension, and the news experiment separately. Which of my annotated ideas survive the right controls? Cite pages, script names, fields and denominators. Distinguish observed results from new hypotheses. Be concise. Do not retrain unless requested.

## Reading order

Use the 30-page Idea-by-Idea report. In discussion, preserve annotation order #1 through #18, including both #3 and both #5 entries and the two unnumbered opening proposals. Distinguish partial tests from negative findings. Pages 5–26 give each question a full page. Page 4 follows the same real GPT-2 example as those pages.

## What the report establishes

**Two paths, one answer.** For each seed GPT-2 learned 64 synthetic eight-word answers, each accessible via X and Y. The two routes had distinct two-word identifiers. The new training set B paired X's first identifier with a fresh second identifier and a new answer. A control used two unrelated identifiers with the same new answers. In notation, A contains (a,b) → S and (c,d) → S, overlapping B uses (a,e) → R, and control B uses (f,e) → R. Letters stand for identifier tokens. Each condition starts from the same A checkpoint. “Either” gives credit for success through at least one route. It assumes access to the correct answer to select the route.

Of 192 X–Y pairs after overlapping B, both worked in 56, only X in 33, only Y in 41, and neither in 62. Thus 41/103 failures on X were accessible via Y. The Y−X accuracy difference was 4.17 points with overlap and 1.56 without. The incremental effect is 2.60 points. Route asymmetry is compatible with access failure, but two independently learned copies could also produce it.

**Changing the conflict.** In a separate variant the new answer shares an old prefix, with a known first conflict at k. It then has a random suffix. The KL peak hit k in 153/192. Moving k by four modulo eight hit 151/192. It tracked BOTH placements within the same fact 116/192 times. In the single-edit variant the other seven answer tokens were exactly rehearsed. The conflict matched the peak in 179/192. This is a controlled intervention with aligned answers, not 93% prediction on arbitrary news. “Position of conflict” and “highest surprise under the old model on the B sequence” are different scores. The latter hit 85.9% in the single-edit setting but only 14.6% for old X in the original task.

**Real text.** Pythia-160M trained on CNN/DailyMail 3.0.0. The class labels are keyword-defined. Two topics arrived first, then two others, and the order was reversed for each of three seeds. Topic prediction is a four-way choice and highlight recovery is a separate continuation objective. A correct fixed 16-token prefix is the memory criterion, not a score for general summarization. Across 384 old article–run observations, 128 were exactly correct before B. On that subset only 3 stayed exact. The largest position averaged 43.76% of summed token KL and the largest four averaged 88.11%. Unfiltered mean peak share was 32.60%. One run contributed no mastered examples. Articles can recur across seeds and orders. Treat the six runs as paired and the three seeds as very limited replication.

**Which signals work?** For all old news observations, old target NLL hit 27.34% (position-shuffled expectation 8.54%), old entropy 24.74% (9.25%). Both hit 18.75% among initially exact highlights. Two in-context B examples scored 20.83% on all news, tied with deliberately mismatched highlights. GPT-2's last-layer feed-forward overlap contrast hit 23.2% and head ablation hit 20.3%. The corresponding news results were 15.5% and 6.25%. The annotated probes are exploratory, including choices of layer and aggregation. A pre-B input can be reconstructed retrospectively. That is weaker evidence than testing a frozen predictor on a previously unseen task.

**Repair.** Thirty-two old articles per run received repair, and the other 32 tested transfer. All had been used in A. With 128 supervised target exposures, transfer token accuracy was 68.65% unrepaired, 69.99% random, 70.64% full replay with fewer articles, 71.06% high pre-B NLL, and 71.19% observed peak. Full replay on the same batches with 2,048 target exposures reached 75.26%. The 0.55-point gap versus equal-label full replay is descriptive. Peak repair did not restore old topic classification. Training a single target still uses its correct prefix. These experiments establish neither storage-free repair nor lower compute.

## Theory that motivated the project

For a fixed partition of an answer into key K and content C, the KL chain rule gives
D(P(K,C)||Q(K,C)) = D(P(K)||Q(K)) + E[k~P(K)] D(P(C|k)||Q(C|k)).
This equality depends on the partition. It does not identify a causally privileged K. Token KL in these experiments is evaluated along one observed ground-truth path. Summing it is not the full expectation over old model histories.

The user's earlier retrospective idea for an old prefix c and a competing B prefix c' uses p0 = old(.|c), p = new(.|c), q = new(.|c'). For normalized Hellinger distance h, L(c) = sup over c' of |h(p0,q) − h(p,q)| ≤ h(p0,p). Then KL(p0||p) ≥ −2 log(1−L²). It needs post-training information and need not preserve the ranking of KL. The earlier Qwen bound experiment is background only. The enclosed GPT-2 and Pythia experiments use measured KL as the target. They do not test the bound directly. A proposed combination of surprise with neural overlap has not been validated here.

## Questions worth pressing

1. Does copying seven out of eight old targets protect them from drift and mechanically concentrate loss at the remaining position? Compare the suffix and single-edit tests by k.
2. How much evidence for one shared memory remains after paired X/Y controls? Count both directions of disagreement, not only rescues.
3. Is high old NLL predicting failure of already weak tokens? Restrict to mastered examples and compare position-conditioned baselines.
4. Does an intervention recover the correct continuation, or just improve next-token accuracy? Compare old exact, old token, new token and unseen topic scores under the same label and batch budgets.
5. Is there evidence that the actual content of B matters beyond the model's generic sensitivity to longer context? Compare true, shuffled and old demonstrations.
