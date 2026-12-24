# Shallow Forget

Where does a language model lose an old answer when it learns something new? Can we locate that position **before training** and recover the answer with fewer labels?

**[Report 7](report/report7/) · [Report 6](report/report6/) · [Report 5](report/report5/) · [Report 4](report/report4/) · [Report 3](report/report3/) · [Report 2](report/report2/) · [Report 1](report/report1/) · [Latest progress](PROGRESS.md) · [All 22 results in order](report/report6/results.csv) · [Latest PDF](report/report7/Shallow-Forget-KL-Top3.pdf) · [All 22 ideas PDF](report/report6/Shallow-Forget-22-Ideas.pdf) · [Excel](report/report6/Shallow-Forget-22-Ideas.xlsx) · [Data and scripts](report/report6/)**

## Report 7 · Share of KL at the three largest positions

[Figures and definitions](report/report7/) · [PDF with the full idea table](report/report7/Shallow-Forget-KL-Top3.pdf) · [All ranks](report/report7/ranks.csv)

The top three positions account for 66.69% of KL on average across 384 CNN/DailyMail observations and 59.34% across 2,048 summaries in the separate four-source study. For previously exact answers that became incorrect, the corresponding shares are 80.67% and 65.33%. These descriptive shares do not measure recovery from repair.

## Report 6 · All 22 results in requested order

CNN/DailyMail class-incremental learning, Pythia-160M, six runs and 384 old article observations. The largest full-vocabulary KL at the same correct prefix defines the key. Top-1 is computed on eligible keys. The five retrospective measures have both means and no prediction score.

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

[Eligibility and denominators](report/report6/coverage.csv) · [Peaks outside position 1](report/report6/later.csv) · [Separate four-source replication with 8 measured and 14 pending rows](report/report6/transfer.csv)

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
