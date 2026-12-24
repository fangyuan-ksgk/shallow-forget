# Shallow Forget

Where does a language model lose an old answer when it learns something new? Can we locate that position **before training** and recover the answer with fewer labels?

**[Report 15](report/report15/) · [Report 14](report/report14/) · [Report 13](report/report13/) · [Report 12](report/report12/) · [Report 11](report/report11/) · [Report 10](report/report10/) · [Report 9](report/report9/) · [Report 8](report/report8/) · [Report 7](report/report7/) · [Report 6](report/report6/) · [Report 5](report/report5/) · [Report 4](report/report4/) · [Report 3](report/report3/) · [Report 2](report/report2/) · [Report 1](report/report1/) · [Latest progress](PROGRESS.md) · [All 22 results in order](report/report8/results.csv) · [Latest PDF](report/report15/Shallow-Forget-Gaps.pdf) · [Original KL table](report/report6/results.csv) · [Excel](report/report8/Shallow-Forget-First-Lost.xlsx) · [Report 8 data and scripts](report/report8/METHODS.md)**

## Report 15 · Why does fixing the first error help the next correction?

On 1,579 forgotten answers with at least two errors under correct history, fixing the second error raised downstream matches by 1.418 tokens alone and 2.697 after the first correction. That interaction weakened when skipping the second error. A prefix identity separates where failure starts from how many corrections complete recovery requires. All positions here are diagnosed after B training.

[Report 15](report/report15/) · [Illustrated PDF](report/report15/Shallow-Forget-Gaps.pdf) · [Paired interventions](report/report15/factorial.csv) · [Methods and replay](report/report15/METHODS.md)

## Report 14 · Can a selected token restore the next four tokens?

After supplying the prefix through each method’s top-ranked position, 5B and 16 restored the next four greedy tokens on roughly half the eligible news cases. On extended four-source training, 12B reached 41.3% against a 38.2% position-matched baseline on B1. That gain shrank on B2. Report 12 now opens with before-and-after A and B accuracy, exact correction budgets and a separate full-A replay experiment.

[Report 14](report/report14/) · [Illustrated PDF](report/report14/Shallow-Forget-Selection.pdf) · [All ideas](report/report14/comparison.csv) · [Methods and replay](report/report14/METHODS.md)

## Report 13 · Can a correct prefix restore the rest of a forgotten answer?

On 356 memorized summaries, supplying the first token restored the entire suffix in 3.3% of same-source and 3.1% of cross-source failures after 32 updates. At eight updates the rates were 3.4% and 7.6%. Free continuations on 64 saved checkpoints show better fixed-tail accuracy and lower rollout KL with correct prompts. The early advantage did not generalize consistently.

[Report 13](report/report13/) · [Illustrated PDF](report/report13/Shallow-Forget-Prefix.pdf) · [Paired estimates](report/report13/contrasts.csv) · [Methods and replay](report/report13/METHODS.md)

## Report 12 · Does dissimilar training cause shallower forgetting?

The new before/after tables cover all 384 old summaries in 72 branches. Pre-B accuracy on A was 92.71%. After 32 updates, exact B accuracy was 2.28% within source and 2.21% across sources. Continuing until at least 58 of 64 training summaries were exact in every branch gave B accuracies of 92.77% and 92.58%. A fell to 3.91% and 0%. All 15 correct old answers came from BillSum → BillSum. The original 32-step analysis of the 356 initially exact answers remains available.

[Report 12](report/report12/) · [Illustrated PDF](report/report12/Shallow-Forget-Depth.pdf) · [A/B accuracy](report/report12/accuracy_tables.csv) · [Threshold comparisons](report/report12/mastery_contrasts.csv) · [32-step estimates](report/report12/contrasts.csv) · [Methods and replay](report/report12/METHODS.md)

## Report 11 · 12B across layers and projections

On held-out seeds of the extended 160M model, selecting block 11 raised position-matched AUC from 0.7205 to 0.7361. The paired difference interval includes zero. Whitening reduced concentration on popular neighbors but also reduced predictive accuracy. Earlier layers helped localization, with little improvement in choosing which B causes earlier failure.

[Report 11](report/report11/) · [Illustrated PDF](report/report11/Shallow-Forget-Layers.pdf) · [Paired estimates](report/report11/contrasts.csv) · [Methods and replay](report/report11/METHODS.md)

## Report 10 · Position bias and A–B conflict crowding

The target is the first greedy error. On 125 previously exact, subsequently lost answers, prefix similarity chose slot 1 on 79.2% and feed-forward overlap on 91.2%. Removing slot 1 from both the sample and the candidates gives A-only crowding 18 hits in 59 later errors. The previous sample-only restriction gave 1 hit.

New row 12B averages cosine contributions from conflicting continuations among the eight nearest B states. Across four sources it reaches 0.701 position-matched AUC, falling to 0.603 on identical-target pairs. It localizes 43.7% of 3,595 first errors, close to the 43.3% first-slot baseline. Which B causes earlier failure remains difficult.

[Report 10](report/report10/) · [PDF](report/report10/Shallow-Forget-Position-Controls.pdf) · [All rows including 12B](report/report10/results.csv) · [Methods](report/report10/METHODS.md) · [Exact prefix scoring at scale](report/report10/SCALING.md)

## Report 9 · Testing prompt–response interference

On 1,855 initially exact answers across four sources, exchanging only the prompt increased first-token errors from 7.1% under replay to 35.6%. Exchanging only the answer raised errors to 58.3%. In 1,474 matched cases, moving the first conflict from token 1 to 5 raised the probability of a first error at 5 from 2.7% to 32.8%.

With the same new prompts, reusing old responses raised the frequency of a first-position KL peak from 14.7% to 42.0%, while absolute first KL fell from 1.53 to 1.24 nats. Later positions changed much less. In a complementary mixed assignment, reusing a given answer reduced its first-token error rate by 17.3 percentage points. This separates KL concentration from loss of recall.

[Report 9](report/report9/) · [Chinese illustrated PDF](report/report9/Shallow-Forget-Prompt-Response.pdf) · [Main table](report/report9/main.csv) · [Paired intervals](report/report9/paired.csv) · [Methods and replay](report/report9/METHODS.md)

## Report 8 · First lost token, all 22 ideas

A lost key is the first greedy mismatch after B on a previously exact A answer. The KL peak is a separate diagnostic. In 125 lost CNN/DailyMail observations these positions coincide 47 times. Repairing the first error beats peak repair by 11.54 percentage points on the same 14 unsupervised tokens, while restoring 10 whole answers versus 11 for peak repair.

[All 22 rows](report/report8/results.csv) · [Same 125 with KL labels](report/report8/matched_peak.csv) · [Pre-B confidence and first errors](report/report8/confidence.png) · [Prefix matching on DialogSum](report/report8/branching.png) · [Code and checks](report/report8/METHODS.md)

Six class-incremental runs include 384 A observations. Of 128 originally exact, 125 failed after B. Top-1 is conditional on eligibility. N/A marks a diagnostic. [Denominators and position controls](report/report8/coverage.csv).

| Idea and metric | 1. Predictability (Top-1) | 2. Key-token mean | 3. Non-key-token mean |
| --- | ---: | ---: | ---: |
| MUST — Idea 1, B surprise | 8.80% | 11.331 | 9.5704 |
| MUST — Idea 2, Prefix similarity | 44.80% | 0.8863 | 0.79524 |
| MUST — Idea 3A, One-step perplexity rise · one-step forecast | 24.80% | 0.90099 | 0.18307 |
| MUST — Idea 3B, Prompt sensitivity · A-only | 29.60% | 0.15191 | 0.022691 |
| MUST — Idea 4, Local dependency | N/A | 0.93085 | 0.93309 |
| MUST — Idea 5A, First failure timing | N/A | -21.928 | -25.436 |
| MUST — Idea 5B, Altered-cue NLL · A-only | 22.40% | 8.0821 | 3.3608 |
| MUST — Idea 6, Falling perplexity · A-only | 29.27% | 1.7967 | 1.472 |
| MUST — Idea 7, Local perturbation · A-only | 14.29% | 1.8841e+13 | 1.4786e+16 |
| MUST — Idea 8, Post-B local perturbation | N/A | 6.1293e+13 | 1.1056e+21 |
| MUST — Idea 9, Skip perturbation · A-only | 13.56% | 0.075527 | 0.13413 |
| MUST — Idea 10, Local minus skip · A-only | 14.29% | 1.8841e+13 | 1.4786e+16 |
| MUST — Idea 11, One-step entropy rise · one-step forecast | 22.40% | 0.19487 | 0.052471 |
| MUST — Idea 12, Representation crowding · A-only | High 44.80% / low 0.00% | 0.8881 | 0.81161 |
| MUST — Idea 13, Weight perturbation KL · A-only | 24.00% | 0.0029091 | 0.00095322 |
| MUST — Idea 14, Geometric branching | 24.00% | 2.3209 | 1.7348 |
| MUST — Idea 15, Feed-forward overlap | 50.40% | 0.41792 | 0.2459 |
| MUST — Idea 16, In-context KL | 36.00% | 3.0518 | 0.59702 |
| MUST — Idea 17, Single-head dependence · A-only | 18.40% | 1.4533 | 0.6192 |
| MUST — Idea 18, Key versus query dependence | N/A | 0 | 0.093714 |
| MUST — Idea 19, Alternative tokenization · A-only | 0.82% | 10.011 | 12.609 |
| MUST — Idea 20, Independent repair gain | N/A | 0.2192 | 0.019449 |

## Report 7 · Share of KL at the three largest positions

[Figures and definitions](report/report7/) · [PDF with the full idea table](report/report7/Shallow-Forget-KL-Top3.pdf) · [All ranks](report/report7/ranks.csv)

The top three positions account for 66.69% of KL on average across 384 CNN/DailyMail observations and 59.34% across 2,048 summaries in the separate four-source study. For previously exact answers that became incorrect, the corresponding shares are 80.67% and 65.33%. These descriptive shares do not measure recovery from repair.

## Report 6 · All 22 results in requested order

The historical [22-row KL table](report/report6/) remains available in its original order.

## Start a review

Give a GPT agent this message. It can return feedback in the chat without write access.

> Read https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/PROGRESS.md and follow the links to the evidence. Identify the strongest supported claim, its strongest alternative explanation, and the single most informative next experiment. Cite file paths and denominators. Distinguish concentration, prospective prediction and causal repair. Reply in this chat.

For written feedback on GitHub, use the [research review form](https://github.com/fangyuan-ksgk/shallow-forget/issues/new?template=research-review.yml).

## Report 5 · Where do KL peaks occur?

[Five-page PDF](report/report5/Shallow-Forget-KL-Positions.pdf) · [Position heatmaps](report/report5/) · [Paired contrasts](report/report5/paired.csv) · [First errors](report/report5/errors.png)

Reanalysis of Report 4 at 160M and 32 B updates shows that the first token accounts for 8.40% of peaks within source and 33.50% across sources on the same 2,048 old summaries. Each old item receives equal weight. The increase varies by source pair. Among 475 lost summaries in the same-source condition, 155 peaks coincide with the first error (32.63% versus 11.40% expected after within-block reassignment). Randomizing prefix length while keeping content fixed would test whether peaks track the first content position or the first absolute position.

## Report 4 · Four-source replication and targeted repair

[Chinese PDF](report/report4/Shallow-Forget-Report-4.pdf) · [Results in annotation order](report/report4/ordered.csv) · [Joint replay by domain](report/report4/replay.csv) · [Paired estimates](report/report4/paired_replay.csv) · [Reproduction](report/report4/METHODS.md) · [Audit](report/report4/CHECKS.md)

On 2,048 old summaries from CNN/DailyMail, XSum, DialogSum and arXiv, independently updating the largest KL position beat a uniform non-peak by 2.91 percentage points on 14 other tokens. Choosing the first wrong token instead of the peak improved that measure by another 8.29 points. Both require post-training data. Predicting the change of peak when replacing B is still difficult.

With the same supervised-position count and number of updates, refreshing the highest current target NLL each pass raised exact A recall by 7.37 points against 2.18 for replaying fewer full summaries. Of 475 previously exact summaries that were lost, it recovered 79, compared with 78 for the refreshed first-error rule. The larger net improvement partly reflects newly learned answers. The refreshed strategy reads the whole reference. Under domain change its B token accuracy decreased by 2.29 points. See [the trade-off experiment](report/report4/tradeoff.csv).

## Report 3 · CNN/DailyMail in the revised annotation order

[22-row table](report/report3/) · [Repair experiment](report/report3/repair.csv) · [PDF](report/report3/Shallow-Forget-Report-3.pdf) · [Checks](report/report3/CHECKS.md)

The six Pythia-160M runs cover 384 old highlights and 6,144 token positions. We define a key by the largest forward KL on the same correct prefix. Ideas 3A and 11 see the first B step. A-only scores cannot anticipate changes in B. Exact localization and repair are evaluated separately.

One joint pass changed exact recall on old training highlights by +0.26 percentage points with the measured key, +0.26 with random non-keys and +1.04 with full supervision. Full supervision uses 16 times as many target tokens. See [held-out seed selections](report/report3/data/selection.json) for the four score-based repair arms.

## Report 2 · Hold A fixed and change B

[The new experiment](report/report2/) corrects two gaps in Report 1. Old-answer surprise is a baseline. It cannot respond to a change in incoming data. We now test incoming surprise linked to each old prefix and the unrestricted closest pair of prefixes.

[Results by idea](report/report2/) show the exact hit rate and each score’s mean at the key and at other tokens. Across 6,144 single-article comparisons, linked surprise hit 12.65% and closest-prefix cosine hit 28.92%. Always choosing the first position hit 30.40%.

## Report 1 · What happened when we moved the conflict?

![Correct predictions out of 24 per position. Suffix 79.7%, shifted 78.6%, single edit 93.2%.](report/report1/conflict.png)

We trained GPT-2 to retrieve the same eight-word answer through two different cues. A competing cue changed a suffix or a single word. In the single-edit case, the changed position had the largest KL in **179 of 192** facts. In that condition training also reinforced the seven unchanged words. On a different task, news highlights lacked this convenient one-to-one alignment.

Pythia-160M reproduced 128 of 384 old article–run examples exactly before the second training stage. In those 128, one token accounted for **43.8%** of total KL on average. At equal labels the benefit of targeting the observed peak over full replay was small. Full replay did better when it received the same batches and supervision on all positions.

## Check a claim

Run [the short audit](report/report1/audit.py) from the repository root with NumPy installed. It reads saved measurements and needs no GPU.

```bash
python report/report1/audit.py
```

The [replay instructions](report/report1/REPRODUCE.md) cover table regeneration and optional training. The [progress history](report/README.md) records what changed. The [review guide](AGENTS.md) explains how to contribute the next report.
