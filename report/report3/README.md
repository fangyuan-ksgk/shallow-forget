# Shallow forgetting on CNN/DailyMail

[PDF](Shallow-Forget-Report-3.pdf) · [Main table](results.csv) · [Repair table](repair.csv) · [Methods and verification](METHODS.md) · [All token scores](data/tokens.csv.gz)

## Required checks before reporting any experiment

Six runs cover seeds 41–43 in both topic orders. Each has 64 unique old articles, 64 incoming articles and 32 old-topic validation articles. All 384 highlights and 6,144 target positions were processed. There were no missing or duplicate IDs within a run. Reused articles across runs are dependent. Full-vocabulary KL and the 384 peak labels agreed with the archived results. Five negative round-off values below 10⁻⁹ in magnitude were clipped to zero.

[Run counts](data/audit.csv) · [Coverage by idea and run](data/by_run.csv) · [Position baselines](data/baseline.csv) · [Diagnostics](data/summary.csv)

## Final results table — CNN/DailyMail only

| Idea and metric | 1. Predictability (Top-1) | 2. Key-token mean | 3. Non-key-token mean |
| --- | ---: | ---: | ---: |
| MUST — Idea 1, B surprise | 9.11% | 11.694 | 9.726 |
| MUST — Idea 2, Prefix similarity | 12.50% | 0.86162 | 0.83075 |
| MUST — Idea 3A, One-step perplexity rise · one-step forecast | 16.67% | -22351 | -2705.7 |
| MUST — Idea 3B, Prompt sensitivity · A-only | 26.56% | 0.59831 | 0.23182 |
| MUST — Idea 4, Local dependency | N/A | 0.68971 | 0.64877 |
| MUST — Idea 5A, First failure timing | N/A | -16.982 | -19.468 |
| MUST — Idea 5B, Altered-cue NLL · A-only | 12.76% | 6.8749 | 3.8697 |
| MUST — Idea 6, Falling perplexity · A-only | 16.01% | 1.7451 | 1.4631 |
| MUST — Idea 7, Local perturbation · A-only | 10.80% | 8.131e+16 | 4.338e+19 |
| MUST — Idea 8, Post-B local perturbation | N/A | 2.5577e+19 | 3.7238e+20 |
| MUST — Idea 9, Skip perturbation · A-only | 7.95% | 0.08 | 0.090143 |
| MUST — Idea 10, Local minus skip · A-only | 10.80% | 8.131e+16 | 4.338e+19 |
| MUST — Idea 11, One-step entropy rise · one-step forecast | 11.72% | 0.094662 | 0.063624 |
| MUST — Idea 12, Representation crowding · A-only | High 12.50% / low 3.39% | 0.87097 | 0.84824 |
| MUST — Idea 13, Weight perturbation KL · A-only | 20.57% | 0.013698 | 0.0048546 |
| MUST — Idea 14, Geometric branching | 10.16% | 2.0424 | 1.8283 |
| MUST — Idea 15, Feed-forward overlap | 14.84% | 0.32893 | 0.274 |
| MUST — Idea 16, In-context KL | 20.83% | 2.2151 | 0.89476 |
| MUST — Idea 17, Single-head dependence · A-only | 15.89% | 2.4008 | 1.148 |
| MUST — Idea 18, Key versus query dependence | N/A | 0.095506 | 0.074019 |
| MUST — Idea 19, Alternative tokenization · A-only | 5.21% | 9.9076 | 11.618 |
| MUST — Idea 20, Independent repair gain | N/A | 0.055035 | 0.013808 |

Top-1 chooses the highest score within each highlight, except Idea 9 (lowest) and the two directions shown for Idea 12. Ties go to the earliest token. The denominator contains highlights whose original key is eligible. No boundary is relabeled. Each mean pools all eligible token occurrences, including non-keys in highlights with an ineligible key. N/A marks a retrospective question. Raw values have different units across rows.

## What are we trying to predict?

Pythia-160M learns sport and politics followed by health and crime, or the reverse. A is the first training set. B is the second. Given 64 article tokens, a summary marker and the correct previous highlight tokens, compare the full pre-B and post-B distributions at positions 1–16. The key maximizes KL(pre-B ‖ post-B). It is an observed distribution shift. The repair experiment separately tests its effect on recall.

For example, in seed 41 forward, article 0, position 6 (token ID 16795) went from perplexity 8.222 to 20.582 after one B step. Idea 3A chose position 6. The actual KL also peaked at 6.

## Idea 1 — Surprise on incoming data

For each A prefix, find the closest B prefix among all 1,024 candidates. Use the surprise of its actual continuation in nats. An A-only NLL baseline reached 27.34%. In the separate fixed-A, single-article experiment, 34,399 pairs of B updates moved the peak. Linked surprise caught both peaks in 1.41% of those pairs.

## Idea 2 — Does the closest pair of prefixes predict the KL peak?

Use the highest cosine in each A row. Search all 64 B articles, including off-diagonal and matching next tokens. Exact hits were 48/384 with 6.95 tokens mean absolute error. When the peak moved between individual updates, the rule caught both peaks in 0.85% of pairs. The [streamed search](data/streaming.csv) with 128 clusters and eight finalists agreed with exact predictions in 97.14% of cases. It took 0.96 s per run versus 0.27 s for exhaustive scoring at this scale. [Additional checks](CHECKS.md) cover memory and other settings.

## Idea 3A — Which token in A shows the largest perplexity jump after one B update?

The raw signed means are influenced by a few very low initial probabilities. See [distribution checks](CHECKS.md). Subtract the pre-step reciprocal probability from its value after one B update. 0 highlights had no positive rise. Mean distance was 5.41 tokens. One-step KL hit 22.40%. Across 96 updated B items the fastest learner had mean initial perplexity rank 1.12 (1 is highest). Its similarity to the closest final A key was 0.8463, versus 0.8482 for the nearest initial log-perplexity control. [Match quality](data/rapid_matched.csv) varies. No A–B article prompts were identical, so there is no first-divergence test here.

## Idea 3B — Sensitivity to an irrelevant prompt prefix

Prepend the unrelated word “cloud” and rank by absolute correct-token NLL change in nats. Every candidate retains the original prompt and prefix. This A-only rule had the highest Top-1 rate among the main rows. The separate A-only NLL baseline hit 105 peaks, three more than this rule.

## Idea 4 — Do actual key tokens show stronger local dependency than non-key tokens?

Greedily generate the suffix after supplying the true token or a random replacement. The score is the drop in the fraction correct. The key-minus-other difference was +0.04094. Matching within run and position gave 0.68971 vs 0.63428 across 356 matched keys. Pre-B entropy drop and rise hit 27.25% and 23.64% with 356 and 330 eligible keys. The post-B diagnostics hit 16.29% and 15.76%.

## Idea 5A — Order of forgetting

Of 5,345 initially correct tokens, 2,182 were right-censored at step 80. The main row averages negative first-failure step among observed failures. Censoring fractions were 0.013514 vs 0.42534. Mean time restricted to 80 steps was 17.833 vs 45.214. Spearman correlations with earlier observed failure for initial perplexity, entropy, rehearsal NLL decrease and first-step B-induced NLL increase were 0.469, 0.472, -0.053, 0.515.

## Idea 5B — Remove the original cue

The primary cue is a different-topic article of equal length. Pre-B top-1 rates and means for same-topic substitution, no article and the original article were 15.10% (6.5754 vs 3.5768), 15.10% (4.5583 vs 2.6809) and 27.34% (1.6273 vs 0.47225). Post-B means for unrelated, same-topic, removed and intact cues were 9.9688 vs 6.1266, 9.2497 vs 5.1492, 6.7937 vs 3.807 and 5.319 vs 1.3406.

## Idea 6 — Do key tokens start a run of falling perplexity?

Count decreases across the next three transitions. The fraction with three consecutive falls was 0.094771 vs 0.037985. Current log perplexity minus the next three tokens’ mean was 1.2266 vs -0.0077299. Positions 14–16 remain labeled but have no window.

## Idea 7 — Local perturbation score

For positions 4–13, average two random substitutions. The score is the mean change in perplexity of the same next three true tokens. Editing two or three tokens earlier gave 16342 vs 8.1235e+05 and -8.0098 vs 7.1299e+05. Position-matched local-minus-skip means were 8.131e+16 vs 4.9257e+19 across 213 matched keys.

## Idea 8 — Local perturbation score after training on B

Using the same edits and post-B intact baseline, offsets two and three gave 1.5958e+06 vs 7.7997e+07 and 5.2809e+05 vs 6.3838e+06. The raw key-minus-other gap for local perturbation changed by -3.035e+20 perplexity units from pre-B to post-B. Position-matched contrast gave 2.5577e+19 vs 6.5339e+20 across 213 matched keys. Large reciprocal probabilities can dominate these means.

## Idea 9 — Does an intact key preserve suffix recall?

Keep the candidate intact. Average suffix accuracy drops over random edits at every earlier distance. Lower scores rank first. Restricting the edited position to a non-key and matching run, distance and candidate position gave 0.05621 vs 0.06011. [Variant results](data/variants.csv) separate plausible replacements, spans, shuffles, article edits, and absolute changes in candidate probability below or above 0.05.

## Idea 10 — Local versus skip perturbation

Subtract mean skip cost at offsets two and three from local cost. Both measure the next three correct tokens in perplexity units. Local costs are so large that the two rows coincide at the displayed precision. Local means were 8.131e+16 vs 4.338e+19. Skip means were 8167.1 vs 7.6267e+05.

## Idea 11 — Does one B update increase uncertainty at the key?

Use full-vocabulary entropy after the same first B step as Idea 3A minus pre-B entropy in nats. Low initial entropy alone hit 0.78%. High initial entropy hit 24.74%.

## Idea 12 — Are key tokens predicted from more or less crowded representations?

Average cosine to the eight nearest other A predictor states among 1,024 per run. The two prediction directions use identical raw values.

## Idea 13 — Sensitivity to random weight perturbations

Average forward KL over four independent weight directions of norm 0.001 times the model norm. Taking the direction with highest mean KL without key labels gave 19.79% (0.018376 vs 0.00606). At relative norm 0.0001, random and selected results were 20.31% (0.00015526 vs 9.0048e-05) and 17.71% (0.00016737 vs 0.00016754). With equal L2 change to the immediately preceding embedding, noise gave 5.21% (1.9861 vs 1.9508) and token replacement gave 2.60% (13.022 vs 14.247).

## Idea 14 — Branching in geometric prefix space

Cluster A and B predictor states into 128 groups and compute entropy in nats over observed successor clusters. Distinct successor counts were 13.688 vs 11.623. Matching by position and occupancy bin gave 2.0424 vs 1.9341 across 384 matched keys. With 32 clusters the entropy result was 9.64% (2.0063 vs 1.8969) and successor counts were 14.664 vs 13.758.

## Idea 15 — Shared feed-forward units

Take maximum Jaccard overlap of the 64 most active feed-forward units against all B states at layer 12. Random B matches gave 0.10039 vs 0.095426. Muting the shared units changed NLL by 1.4703 vs 0.62198, versus 1.0205 vs 0.43319 for equal-count random active units. Top-1 at layers 4 and 8 was 14.32% and 14.84%.

## Idea 16 — In-context KL

Compare the original distribution with two B demonstrations prepended. The original result was reproduced on the same 384 highlights. Permuting demonstration answers gave 20.83% (2.2466 vs 0.90199). Conditional attention change on aligned context positions was 0.42914 vs 0.43064 in total variation. Attention mass on the demonstrations was 0.52316 vs 0.52091.

## Idea 17 — Single-head dependence

Ablate each of 144 heads separately and take the largest increase in correct-token NLL. Uniform random-head expectation was -0.00091084 vs 0.014683. The leading head accounted for 0.21563 vs 0.31886 of the summed positive increases.

## Idea 18 — Does the suffix depend more on the key or the query?

Use exact greedy suffix recall. Changing the candidate reduced recall by 0.5927 vs 0.53146. Replacing only the article reduced it by 0.49719 vs 0.45744. The main metric subtracts the second drop from the first. The same contrast matched on run and position gave 0.095506 vs 0.073745 across 356 matched keys.

## Idea 19 — Alternative tokenization (original annotation numbered 18)

Split one token into two vocabulary pieces with identical decoded text. Use absolute change in span NLL per character. 5,626 spans qualified. Matching on character length, number of possible splits and token-frequency bin gave 9.9076 vs 10.739 across 365 matched keys.

## Idea 20 — Does the most forgotten token restore the most memory?

### Primary comparison — joint repair across all 64 A training sequences per run

Each arm starts at the identical post-B checkpoint with the same empty optimizer state. All 64 A sequences receive one pass in the same four batches. AdamW uses a learning rate of 0.000003. We measure greedy exact recall on 16 tokens from the article prompt alone. Full repair supervises 16 times as many targets.

| Repair strategy | Supervised targets per pass | Gain in exact recall on A (percentage points) |
| --- | ---: | ---: |
| Key | 64 | +0.26 |
| Random non-key | 64 | +0.26 [-0.39, +0.91] |
| Full | 1,024 | +1.04 |
| Metric ranked 1 · 3B↑ / 16↑ / 16↑ | 64 | +0.78 |
| Metric ranked 2 · 17↑ / 17↑ / 5B↑ | 64 | +0.52 |
| Metric ranked 3 · 13↑ / 5B↑ / 17↑ | 64 | +0.78 |
| Metric ranked 4 · 16↑ / 3B↑ / 15↑ | 64 | +1.04 |

Each rank is a separate arm. The identifiers read left to right for held-out seeds 41, 42 and 43. ↑ takes the largest score and ↓ the smallest. We ranked absolute standardized differences on the other two seeds, using the pooled within-group standard deviation. Both orders of the evaluation seed were excluded. The [frozen selections](data/selection.json) include signed differences and the positions used in each run.

| Held-out seed | Rank 1 | Rank 2 | Rank 3 | Rank 4 |
| --- | ---: | ---: | ---: | ---: |
| 41 | Prompt sensitivity↑ | Head ablation↑ | Weight noise↑ | In-context KL↑ |
| 42 | In-context KL↑ | Head ablation↑ | Altered-cue NLL↑ | Prompt sensitivity↑ |
| 43 | In-context KL↑ | Altered-cue NLL↑ | Head ablation↑ | Unit overlap↑ |

Random selection seeds 101, 102 and 103 gave +0.00, +0.52, +0.26 percentage points. The approximate 95% interval uses 4.303 × the sample standard deviation divided by √3 over the three pooled gains. It describes selection variability only. On the same 14 positions that neither method supervised, token accuracy gains were +1.11 points for key repair and +0.78 for random non-key repair.

Unrepaired exact recall on A was 5/384 (1.30%). Key repair added one net highlight, the same as the random average. Full repair and rank 4 each added four. No strategy recalled a complete validation highlight in any of the 192 article–run observations.

[Per-run recall and random draws](data/repair.csv)

### Complementary test — independent repairs within each sequence

Across 6,144 single-token repairs, mean accuracy gains on the other 15 positions were 5.50 percentage points for keys and 1.38 for non-keys. Keys led in four of six runs. Giving ties fractional credit, the maximum-KL position agreed with the best repair in 15.60% of highlights (uniform reference 6.25%). 59/384 highlights had no positive gain. Among the 325 with any positive gain, agreement was 17.47%. Each intervention starts from the original post-B weights and an empty AdamW state.
