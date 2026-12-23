# Report 2 · Does the peak move with B?

[Illustrated report](Shallow-Forget-Report-2.pdf) · [Design](protocol.md) · [Methods and data dictionary](METHODS.md) · [All results](matched.csv) · [Per-checkpoint results](by_checkpoint.csv)

**Correction to Report 1.** The 27.3% news result measured the surprise of old A targets. That score is constant when B changes. The representation experiment compared hidden and logit cosines on synthetic data. Neither result tested the corresponding proposal below on news.

**Question.** Starting from exactly the same model and old highlight A, can we predict how the largest loss position changes depending on which B the model learns? A peak measures a change in the next-token distribution. It need not be a branching point or a causal retrieval key.

## Design

Reconstructed six Pythia-160M checkpoints on CNN/DailyMail using three seeds and two topic orders. The old token log losses matched the archived values exactly for every checkpoint. Each checkpoint had 64 old articles and 20 separate B runs. Every run started from the same A weights and fresh optimizer state. Predictions were saved before learning B.

- **Single article.** Train on each of 16 B articles separately for eight steps. Evaluate every A highlight against each B. That gives 6,144 A–B comparisons.
- **Group.** Train separately on four disjoint sets of 16 B articles per checkpoint, eight steps each. Each prediction searches the entire incoming group. That gives 1,536 comparisons. The group and single runs share source articles.
- **Truth.** The largest full-vocabulary KL from the pre-B model to the updated model over 16 old tokens, using the same correct prefix at every position. A prompt has 64 article tokens and the summary marker. A slot denotes the next token to predict.
- **Control.** Keep A, the checkpoint and the predicted position fixed. Compare against each other B outcome in that checkpoint. The difference in exact hits is the gain from using the right B in percentage points. An A-only rule scores zero gain by construction.

## 1 · Surprise computed on B

For every A slot, find its nearest B prefix by final-layer cosine. Attach the old model's negative log probability of the true B continuation at that prefix. Select the A slot with the largest attached surprise. This is one proposed link for unpaired articles. As a second test, start at the most surprising B continuation and select its nearest A prefix. Both use incoming labels and no updated parameters.

## 2 · Closest pair of prefixes

For a single pair, compare all 256 cells of the 16×16 prefix matrix, including off-diagonal pairs and identical next tokens. Predict the row of the maximum. For a group, take the maximum over all 4,096 comparisons. There were no ties at the global cosine maximum.

![One fixed old article and three B inputs. Gold marks the predicted cell. Red marks the actual maximum KL.](matrix.png)

**Worked example.** Seed 41 forward, old article index 52. It was exactly recalled before B. These are the first three B runs for this illustrative item. IDs are local to this checkpoint. The lower plots use separate y scales.

| B index | Idea 1 selected (A, B) | B surprise in nats | Idea 2 maximum (A, B) | Cosine | True A peak | Idea 2 absolute error |
|---|---|---:|---|---:|---:|---:|
| 11 | (8, 7) | 28.29 | (14, 15) | .785 | 14 | 0 |
| 31 | (14, 16) | 24.26 | (16, 5) | .821 | 14 | 2 |
| 25 | (5, 9) | 22.51 | (16, 16) | .834 | 13 | 3 |

The A-only baseline always predicts word 3. In the third comparison the winning pair has matching next tokens and was retained. The most similar pair can be wrong even when its cosine is higher.

## Eight-step results

| B | Prediction | Exact | Other B | Gain, pp | Mean error in tokens | Within one |
|---|---|---:|---:|---:|---:|---:|
| Single | 1 · Nearest B then surprise | 12.65% | 9.81% | +2.83 | 5.40 | 23.16% |
| Single | 1 · Surprise then nearest A | 11.38% | 10.11% | +1.26 | 6.07 | 19.78% |
| Single | 2 · Closest pair | 28.92% | 27.75% | +1.17 | 5.84 | 32.24% |
| Single | A surprise | 24.38% | 24.38% | 0 | 5.08 | 31.01% |
| Single | Always first | 30.40% | 30.40% | 0 | 5.89 | 33.15% |
| Group | 1 · Nearest B then surprise | 9.24% | 8.92% | +0.33 | 5.60 | 18.75% |
| Group | 1 · Surprise then nearest A | 5.79% | 6.66% | −0.87 | 5.78 | 17.06% |
| Group | 2 · Closest pair | 13.54% | 13.48% | +0.07 | 6.78 | 18.42% |
| Group | A surprise | 27.86% | 27.86% | 0 | 4.54 | 34.44% |
| Group | Always first | 15.43% | 15.43% | 0 | 6.89 | 19.21% |

**Is the rule following B?** Across distinct single-article updates, the actual peak changed 74.65% of the time. Linked surprise changed its prediction 89.10% of the time. The closest pair changed only 12.02%. It selected slot 1 in 5,578/6,144 cases. Of the 6,144 selected pairs, 490 were off diagonal and 115 had the same continuation token. Matched B reduced mean error by 0.25 tokens for linked surprise and 0.12 for cosine. In the group experiment, linked surprise increased mean error by 0.16.

**Is the result specific to A?** As an exploratory check, subtract the gain obtained when also using the wrong old article within the checkpoint. The single-article gains fall to +1.28 points for linked surprise and +0.86 for cosine. Linked surprise tied across A slots in 56.6% of single-article cases. Splitting credit instead of selecting the earliest tied slot gives +1.97 points before the wrong-A adjustment. [Sensitivity results](controls.csv)

**Limits.** The six models and repeated comparisons are dependent. Neither measure is a reliable locator of a moving peak. Holding the update count fixed does not match learning strength. After eight steps, B token accuracy was 94.3% singly and 56.9% in groups. B training used highlight loss alone, differing from Report 1. The data do not rule out all possible ways to link incoming surprise to old contexts.

## Review question

Can the shared prompt ending explain the high cosine at slot 1? A follow-up could vary only the formatting of the prompt ending, hold the article and training data fixed, and check whether a shifted cosine maximum is accompanied by a shifted KL peak. This is a proposed control, not a completed experiment.

[Prediction code](predict.py) · [Training](run.py) · [Individual predictions](examples.csv) · [Learning checks](branches.csv) · [Saved arrays](results/) · [Verification](verify.py)
