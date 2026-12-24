# Shallow Forget

Where does a language model lose an old answer when it learns something new? Can we locate that position **before training** and recover the answer with fewer labels?

**[Report 5](report/report5/) · [Report 4](report/report4/) · [Report 3](report/report3/) · [Report 2](report/report2/) · [Report 1](report/report1/) · [Latest progress](PROGRESS.md) · [All 22 questions in order](report/report1/IDEAS.md) · [Latest PDF](report/report5/Shallow-Forget-KL-Positions.pdf) · [Data and scripts](report/report5/)**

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
