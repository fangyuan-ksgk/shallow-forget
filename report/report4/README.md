# Report 4 · Does a loss key transfer across datasets?

**Overnight run in progress, Singapore time, 23–24 December 2026.** [Locked protocol](PROTOCOL.md) · [Discovery data](data/discovery.csv) · [Sampling checks](data/coverage.json) · [Report 3](../report3/)

An earlier result motivates this test. On the 384 old items in Report 3, independently supervising the first incorrect greedy token instead of the maximum-KL token improved accuracy by 9.99 percentage points on the same 14 other tokens. When a sequence was already correct, the error rule defaulted to slot 1. When both methods chose the same token, the difference was zero. This is an exploratory comparison after B. It cannot predict a key before B.

We tested this result on disjoint CNN/DailyMail articles, XSum, DialogSum and arXiv. Pythia-160M is the primary model and Pythia-70M is the size replication. The primary experiment uses eight disjoint data draws and 32 B updates. Every article contributes all 16 single-token interventions.


## First complete replication · 01:16 Singapore

Across the 2,048 old examples the 32,768 independent repairs are verified. On the same 14 untrained positions the KL peak beats uniform non-key selection by **2.91 percentage points** (eight-block bootstrap interval 1.79 to 4.04). Choosing the first post-B mistake beats the KL peak by **8.29 points** (6.86 to 9.73). The latter difference is positive on every draw. Simply choosing slot 1 accounts for much of the apparent benefit. The first mistake still beats that control by 4.96 points (3.92 to 5.93). All of these are separate resets to post-B, one example at a time.

Only 488 examples were exactly reproduced after A. Of these, 475 failed after B. For those 475, the KL peak was wrong under a correct prefix on 452 and was the first mistake on 155. The first-mistake repair beat the peak by 9.61 points on these lost examples alone. A post-B repair rule cannot serve as a forecast before B.

[Ordered eight-row extension](ordered.csv) · [Effects and intervals](effects.csv) · [Independent checks](verify.py) · [Numerical diagnostics](differences.csv). One arXiv check gave different generated tokens with a full matrix versus a single-row vocabulary projection during training. All correctness bits agreed. Re-evaluating with matched projection shape and library AdamW recovered every saved token.

The multi-item training results, stronger initial learning, second model size and cross-domain comparisons are pending. Numerical archives and the illustrated report follow after the overnight runs.

## Matched-budget check · 05:03 Singapore

All three same-source cohorts completed. At 32 incoming updates, then four joint passes, refreshing the highest target NLL before each pass raised exact A recall by 7.37 points on 160M, 18.80 on the same model with extra A training and 5.18 on 70M. The corresponding advantages over replaying whole summaries at equal supervised-position and update counts were +5.19, +12.58 and +3.79 points. Each of these refreshes reads the entire correct sequence for scoring. This is exploratory evidence about targeting the training loss, with no demonstrated reduction in reference access or compute.

[Joint results by dataset](replay.csv) · [Paired uncertainty](paired_replay.csv) · [All score rows by source](ordered.csv) · [Methods](METHODS.md). Cross-domain joint repair and dose checks are underway. The final archive will include those additional conditions.
