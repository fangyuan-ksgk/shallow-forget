# Reproducing the fixed-A experiments

[Results](README.md) · [Design decisions](protocol.md) · [Original news setup](../report1/experiments/news/news.py)

## Reading the three result columns

Each row has one score per eligible token. On each answer, locate the position of maximum forward KL over the full answer. Predictability is the average credit for picking that position. For Ideas 01–02 on news we use the first maximum, as in the saved predictions. Elsewhere a tie among k positions gives 1/k credit when the peak is among them. We average the raw score at the actual peak and separately over all other eligible positions regardless of success. For the 6,144 single-article comparisons this gives 6,144 key scores and 92,160 non-key scores. A low-score rule changes the direction of ranking, leaving the raw values intact.

The [reanalysis](scores.py) uses archived arrays, with one variant per numbered annotation in [the original order](../report1/ANNOTATIONS.md). The four CSVs use the idea as the row label and three numeric fields. Predictability in the CSV is a fraction. The synthetic and original news runs use Report 1 arrays. The single and grouped news runs use Report 2. These are descriptive comparisons. No new model training was performed for the tables.

- **01–02.** For news, score each A position by the surprise at the closest B prefix, or the cosine at that prefix. Use all candidate B tokens in the specified update. In the toy run 01 uses the same slot of the paired B answer as in Report 1. The new toy 02 analysis searches all 512 incoming slots per seed, since the entire B dataset was learned. The original full-news reanalysis searches 1,024 B slots per checkpoint with the reconstructed frozen model.
- **03A–05B.** Rank product of base perplexity and its drop after one A update, mean absolute NLL change under four added words, pre-B entropy, earliest error during B (65 when never wrong), and NLL under a different cue. The 05A row is a retrospective localization diagnostic derived from the error times. It does not measure correlation with forgetting order.
- **06–10.** Score the first five positions with three successors. Include only answers whose full KL peak is in that range. Results pool 122 cases, unlike Report 1’s unweighted average over seeds. The scores are current NLL minus mean subsequent NLL, mean subsequent NLL increase after replacing this token before or after B, mean absolute subsequent NLL change after replacing both cue IDs, and pre-B local cost minus that absolute cue effect. The last two use magnitude to avoid cancellation. Only 08 requires the updated model to score the tokens. The eligibility filter itself uses the outcome.
- **11–14.** Minimum pre-B entropy, maximum mean cosine to eight other nearest A states, mean absolute NLL change under embedding noise, and the count of distinct continuations at layer 12 with up to 128 clusters. Clustering is a proxy for a geometric branch.
- **15–18.** Last-layer top-64 unit Jaccard contrast (best different-token overlap minus best same-token overlap), KL after adding two B demonstrations, largest correct-token probability drop over single-head ablations, and absolute NLL change after a token split. The [annotated experiments](../report1/IDEAS.md) describe variants, controls and intervention details.

## Design

Pythia-160M, CNN/DailyMail 3.0.0. Article and highlight tokens come from the same pool and splits as Report 1. Each of seeds 41–43 is run in both orders. Forward trains A on sport and politics, then uses health and crime as B. Reverse exchanges the roles. Labels are heuristic. We reused 64 old training examples per checkpoint so this measures disruption of learned highlights. The alternate orders share articles. No new validation articles enter these comparisons.

A used the exact joint training setup in Report 1, 160 steps of AdamW at 3e−5 on highlight cross entropy plus 0.15 × topic classification loss. We checked old NLL and the complete top-1 correctness mask against archived step-zero outputs. We saved frozen A and B representations, incoming surprise scores and position predictions before starting the independent B branches for each checkpoint. The snapshots and model live in memory. Each branch restores all model weights, with a fresh optimizer, no dropout or weight decay. We deliberately excluded the topic loss during B to isolate the proposed continuation mechanism. B training repeats the assigned example or fixed group for eight AdamW steps at 2e−5, gradient clip 1, BF16 autocast, with full FP32 evaluation. This differs from Report 1's joint B training over 80 steps. Do not attribute cross-report differences to changing the predictor alone.

**Pair** uses eight articles per topic selected without replacement via seed + 1000. Every single B article is paired with every A in its checkpoint. **Set** partitions all 64 candidate B articles into four topic-pure batches of 16 using that same permutation. Set and pair branches overlap in source material. Assignment does not depend on observed KL.

For slot i, encode the first 64 article tokens, newline plus Summary marker, then exactly i−1 true highlight tokens. Use the final normalized hidden state feeding the output head. Use the final logits over the entire 50,304-entry vocabulary. Each 16-by-16 cosine matrix indexes the next token to predict. For a group, concatenate B columns. Ties select the earliest row then earliest column. No agreement, positional or token filter. Full predictions are in predict.py. No held-out hyperparameter tuning.

## Scoring

Compute KL(P before B || P after B) at each true A prefix. An exact hit means predicted slot equals the argmax of the 16 values. Mean absolute error uses token slots. Within-one includes exact hits. Max KL measures distribution shift even when both predictions are wrong. The mastered subset requires all 16 top-1 choices correct before B. Restricting to changed peaks is retrospective and used only for diagnosis.

For one A and K branches, compare the score's prediction for branch b with the realized peaks under all K−1 other branches. Average over every ordered pair. The correct comparison takes the diagonal. Positive hit gain = matched hit minus alternate hit, in percentage points. Positive distance gain = alternate error minus matched error, in tokens. This exactly cancels a prediction constant across B. The alternative within-topic control compares only B branches in the same topic. For sets it has only one alternative. Outcomes sharing model, A or B are dependent. There are six checkpoints and three seeds. We show variation instead of treating thousands of cells as independent repetitions.

Two **exploratory** checks were added after inspecting the first checkpoint. Split credit uniformly over tied A maxima for linked surprise. Separately, measure how much matched-B gain remains after subtracting matched-B gain when replacing the A outcome with every other old item's outcome in the same checkpoint. This second difference discounts generic position shifts caused by B across old items. It is descriptive.

## Local checks

From this folder with the analysis dependencies in Report 1, run the following. Matplotlib is also needed for the figure. Calculations use the saved arrays without GPU access.

```bash
python analyze.py
python controls.py
python verify.py
python example.py
python tables.py
python scores.py
python report.py
```

To repeat training, supply the prepared directory containing pythia/ and pool.json from the [Report 1 instructions](../report1/REPRODUCE.md). Run in a fresh checkout to keep original measurements intact. Each checkpoint's frozen outputs must agree with the originals within the specified tolerance. Hardware or dependency differences can fail that check.

```bash
NEWS_DIR=/absolute/path/to/prepared/news python -u run.py 41 -41 42 -42 43 -43
```

## Data dictionary

- results/n41r0_before.npz and analogous files contain cos and same [64,16,64,16], old and incoming NLL, entropy and mastery flags. same tests true token equality, unused by prediction.
- *_pred.npz has branch IDs, predicted old slots and flattened B column IDs, zero-based. *_obs.npz has kl1, kl8, correct1, correct8 for A and B_nll and B_correct at each step. No raw news text is included.
- examples.csv has one row per checkpoint, branch, old item and step. Slots are one-based, article IDs and branch IDs zero-based within the split. link, reverse, cosine, old, entropy, first denote predicted A positions. Suffixes _B, _slot, _sim, _surprise and _same refer to the selected B article and pair. IDs refer to local row order in news.sets, not corpus IDs.
- branches.csv records B learning and A losses. matched.csv aggregates all, within_topic, moved and within_moved comparisons. Ordered pair counts are comparison counts, not independent samples. by_checkpoint.csv reports variation. controls.csv includes the exploratory checks.
