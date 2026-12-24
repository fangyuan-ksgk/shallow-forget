# Shallow Forget · Current review brief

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

On the original Report 5 checkpoints, the cross-source increase in first-token errors fell from 30.9 to 3.9 points when both arms trained the identical old responses. [Same four transitions, 488 initially exact answers](report/report9/source_contrast.csv).

The main comparison uses an extended A phase, 32 B updates and eight paired seed blocks. The alternative explanation is uneven learning of deliberately mismatched B pairs. Only 179 of 1,855 Q→Y pairs were fully recalled at the new cue after B. A discriminating follow-up would compare semantically compatible alternative prompts over multiple fixed B budgets with overlapping new-task mastery. [Learning check](report/report9/learning.png) · [Original Report 5 checkpoint comparison](report/report9/sources.png)

## Report 8 · First lost token, all 22 ideas

A lost key is the first greedy mismatch after B on a previously exact A answer. The KL peak is a separate diagnostic. In 125 lost CNN/DailyMail observations these positions coincide 47 times. Repairing the first error beats peak repair by 11.54 percentage points on the same 14 unsupervised tokens, while restoring 10 whole answers versus 11 for peak repair.

[All 22 rows](report/report8/results.csv) · [Same 125 with KL labels](report/report8/matched_peak.csv) · [Pre-B confidence and first errors](report/report8/confidence.png) · [Prefix matching on DialogSum](report/report8/branching.png) · [Code and checks](report/report8/METHODS.md)

For first versus later mistakes, low pre-B confidence in the correct opening token ranks well within source and seed (AUC 0.682, changing to 0.651 with a new B batch). The DialogSum prefix branching statistic peaks at slot 5. On the 76 old items where changing B flips the slot-5 KL label, the joint scorer selects the correct B only 38 times. A new test should randomize the length of the shared prefix while holding content and budget fixed.

## Report 7 · Share of KL at the three largest positions

[Figures and definitions](report/report7/) · [PDF with the full idea table](report/report7/Shallow-Forget-KL-Top3.pdf) · [All ranks](report/report7/ranks.csv)

The top three positions account for 66.69% of KL on average across 384 CNN/DailyMail observations and 59.34% across 2,048 summaries in the separate four-source study. For previously exact answers that became incorrect, the corresponding shares are 80.67% and 65.33%. These descriptive shares do not measure recovery from repair.

## Report 6 · All 22 rows and a position check

[Full results](report/report6/) · [PDF](report/report6/Shallow-Forget-22-Ideas.pdf) · [Workbook](report/report6/Shallow-Forget-22-Ideas.xlsx)

All 22 CNN/DailyMail class-incremental rows were verified against 6,144 token records. When the true peak was outside position 1, prefix similarity hit 6/330 and prompt sensitivity hit 80/330. The original predictions were held fixed. The separate four-source replication includes eight measured ideas. Fourteen remain pending there.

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

When reviewing this report, compare against the [position-preserving baselines](report/report3/data/baseline.csv), check eligible counts and the effect of extreme perplexities, then assess the gap between predicting a peak and restoring the rest of a highlight. [Plain Markdown for a reviewing agent](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report3/README.md).

## Report 2 · Earlier fixed-A comparison

**23 December 2026 · Report 2 · Seeking critical feedback**

[Read the full experiment](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report2/README.md) · [PDF](report/report2/Shallow-Forget-Report-2.pdf) · [Method](report/report2/METHODS.md)

## Correction and latest evidence

The old news baseline used A surprise. The original geometry test measured hidden/logit correlation. Neither showed that the incoming dataset predicts where an old highlight changes. We now restore each of six fixed Pythia-160M A checkpoints before learning each different B, keeping the old articles unchanged.

The [tables by idea](report/report2/) give exact hit rates and mean scores at true keys and other positions. In 6,144 single-article comparisons, linked surprise hit 12.65% with mean scores of 12.473 and 11.387 nats. Closest-prefix cosine hit 28.92% with means of 0.81697 and 0.76814. Both fall below the 30.40% first-position baseline. Repeated comparisons share six checkpoints.

Please review [matched controls](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report2/matched.csv) and [variation by checkpoint](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report2/by_checkpoint.csv). Does either predictor capture an interaction specific to the old and new articles? Propose a clean control for prompt-position effects.

## Report 1 · Earlier evidence

[Detailed report](https://github.com/fangyuan-ksgk/shallow-forget/blob/main/report/report1/README.md) · [Every idea with examples and tables](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report1/IDEAS.md) · [Illustrated PDF](https://github.com/fangyuan-ksgk/shallow-forget/blob/main/report/report1/Shallow-Forget-Idea-by-Idea.pdf)

## Question

Does forgetting concentrate at particular tokens? Can their positions be predicted before learning new material, and does repairing those tokens restore memory efficiently?

A is the old training set and B the new one. At each old answer position we supply the same correct prefix to the pre-B and post-B models. The **loss key** is the position maximizing KL from the first next-token distribution to the second. This measurement follows a single path. The chain rule for distributions does not establish which position causally controls recall.

## What we found

1. **Access via two cues.** GPT-2 learned 64 synthetic answers per seed through two independent identifiers. After a competing update, the second cue recovered 41/103 answers missed through the first. In the reverse direction it was 33/95. The overlap-specific difference in cue advantages was only 2.60 percentage points. Independent memory copies remain possible.
2. **Moving the conflict.** In a separate experiment we varied the first conflicting word within eight positions. The peak followed the original conflict in 153/192 and the shifted conflict in 151/192. It tracked both placements within 116/192 pairs. Changing exactly one word gave 179/192, but also rehearsed the seven others. The conflicting position was known by construction.
3. **News.** Pythia-160M learned CNN/DailyMail topics in two stages, using keyword-derived labels and a separate 16-token highlight objective. Three seeds and two paired orders yielded 384 article–run observations. Mean peak share was 32.6% overall and 43.8% on the 128 initially exact items. Only three of those stayed exact. Old validation topic accuracy fell from 93.8% to 21.4%, while unseen old-topic highlight token accuracy rose from 16.2% to 21.2%.
4. **Pre-B localization.** Correct old-token surprise hit 27.34% overall versus 8.54% expected from within-run position-preserving shuffles. On initially exact highlights the figures were 18.75% versus 9.82%. Showing two B examples and swapping their answers both yielded 20.83% overall. None of these comparisons was independently preregistered.
5. **Repair.** On old articles withheld only from repair, token accuracy rose from 68.65% to 71.19% with retrospective peak selection, 71.06% with old surprise and 70.64% with full replay at 128 target exposures. Full replay on the same batches used 2,048 target exposures and reached 75.26%. The matched-label comparison changes article coverage. Computational efficiency and a causal retrieval mechanism are open questions.

## Evidence for reviewers

- [Cue outcomes](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report1/experiments/paths.csv) and [intervention rows](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report1/experiments/divergence.csv). Pair by seed and row. The field pos is known conflict and pred is B surprise.
- [News items](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report1/experiments/news/items.csv) and [localization](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report1/experiments/news/localization.csv). Weight the exact subset by n. Articles can recur across seeds.
- [Repair measurements](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report1/experiments/news/combined.csv). Filter group=a, part=held, metric=token and compare paired runs. Check new-task retention separately.
- [Source of the aggregate numbers](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report1/audit.py) and [original research notes](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report1/ANNOTATIONS.md).

## Requested feedback

Which claim survives the strongest controls? What comparison would distinguish a damaged retrieval path from ordinary local interference or rehearsal of neighboring tokens? Propose one experiment with a falsifiable prediction and matched budgets. Please cite the relevant measurement, name uncertainties, and clearly separate results from proposed work. Respond in the requesting conversation unless explicitly asked to post a public issue.
