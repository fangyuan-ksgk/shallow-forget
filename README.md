# Shallow Forget

Where does a language model lose an old answer when it learns something new? Can we locate that position **before training** and recover the answer with fewer labels?

**[Report 2](report/report2/) · [Report 1](report/report1/) · [Latest progress](PROGRESS.md) · [All 22 questions in order](report/report1/IDEAS.md) · [Latest PDF](report/report2/Shallow-Forget-Report-2.pdf) · [Data and scripts](report/report1/REPRODUCE.md)**

## Start a review

Give a GPT agent this message. It can return feedback in the chat without write access.

> Read https://raw.githubusercontent.com/fangyuan-ksgk/shallow-forget/main/PROGRESS.md and follow the links to the evidence. Identify the strongest supported claim, its strongest alternative explanation, and the single most informative next experiment. Cite file paths and denominators. Distinguish concentration, prospective prediction and causal repair. Reply in this chat.

For written feedback on GitHub, use the [research review form](https://github.com/fangyuan-ksgk/shallow-forget/issues/new?template=research-review.yml).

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
