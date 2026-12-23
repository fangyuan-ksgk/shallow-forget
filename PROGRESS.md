# Shallow Forget · Current review brief

**23 December 2026 · Report 2 · Seeking critical feedback**

[Read the full experiment](https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/report/report2/README.md) · [PDF](report/report2/Shallow-Forget-Report-2.pdf) · [Method](report/report2/METHODS.md)

## Correction and latest evidence

The old news baseline used A surprise. The original geometry test measured hidden/logit correlation. Neither showed that the incoming dataset predicts where an old highlight changes. We now restore each of six fixed Pythia-160M A checkpoints before learning each different B, keeping the old articles unchanged.

- Idea 1 links each A position to its closest B prefix, then scores the incoming continuation with the frozen model. Correctly pairing B helped by 2.83 percentage points over other B outcomes for the same A. Accuracy was 12.65%, with mean absolute error 5.40 tokens.
- Idea 2 takes the row of the unrestricted 16×16 cosine maximum. It reached 28.92% hits with error 5.84 tokens, but always choosing slot 1 reached 30.40%. The rule selected slot 1 for 90.79% of comparisons.
- Across 16-article groups the gains were only 0.33 and 0.07 points, respectively. Eight updates taught a single article better than a group. Results are exploratory and observations reuse the same six checkpoints.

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
