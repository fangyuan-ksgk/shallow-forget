# Report 2 · Which scores identify the loss key?

[Illustrated PDF](Shallow-Forget-Report-2.pdf) · [Score definitions](METHODS.md) · [Recompute the tables](scores.py) · [Original annotations](../report1/ANNOTATIONS.md)

**Predictability** is the exact top-1 hit rate. The key is the A position with the largest full-vocabulary KL after training on B. **Key token value** and **non-key token value** are the mean of each idea’s score at the true key and across all other eligible positions, including missed predictions. Compare the two means within a row because the units differ. Each row uses one specified variant. All means pool observations.

<!-- scores -->
### Pythia · One B article · [CSV](ideas_pair.csv)

| Idea | Predictability | Key token value | Non-key token value |
|---|---:|---:|---:|
| 01  Linked B surprise (nats) | 12.65% | 12.473 | 11.387 |
| 02  Closest B prefix (cosine) | 28.92% | 0.81697 | 0.76814 |

6,144 pairs, eight B steps. Idea 01 assigns each A prefix the surprise of the true continuation at its nearest B prefix. Idea 02 assigns its maximum cosine over B prefixes. The two rules hit 777 and 1,777 peaks respectively. Mean absolute errors were 5.40 and 5.84 tokens. Always predicting position 1 hit 30.40%.

### Pythia · Groups of 16 B articles · [CSV](ideas_set.csv)

| Idea | Predictability | Key token value | Non-key token value |
|---|---:|---:|---:|
| 01  Linked B surprise (nats) | 9.24% | 11.59 | 9.8863 |
| 02  Closest B prefix (cosine) | 13.54% | 0.83554 | 0.81285 |

1,536 comparisons, eight steps per group. Each A position has 256 candidate B prefixes. Mean absolute errors were 5.60 and 6.78 tokens respectively. The same checkpoints and some B articles recur across comparisons.

### GPT-2 · Synthetic facts · [CSV](ideas_toy.csv)

| Idea | Predictability | Key token value | Non-key token value |
|---|---:|---:|---:|
| 01  Paired B surprise (nats) | 14.58% | 12.585 | 11.727 |
| 02  Closest B prefix (cosine) | 14.06% | 0.95977 | 0.96151 |
| 03A  First A update (rank product) | 10.42% | 23.807 | 25.472 |
| 03B  Extra prompt word (\|ΔNLL\|) | 12.50% | 0.0023708 | 0.0037009 |
| 04  High entropy (nats) | 14.58% | 0.0019526 | 0.0015007 |
| 05A  First error step ↓ † | 32.12% | 39.984 | 57.08 |
| 05B  Other cue (NLL) | 11.98% | 2.3775 | 2.6921 |
| 06  NLL minus next three * | 25.41% | 0.00013503 | 1.0911e-05 |
| 07  Substitution cost (ΔNLL) * | 18.03% | 2.7703 | 2.7392 |
| 08  Post-B cost (ΔNLL) * † | 25.41% | 3.4001 | 3.2422 |
| 09  Cue effect (\|ΔNLL\|) ↓ * | 18.03% | 0.10015 | 0.15178 |
| 10  Local minus cue effect * | 18.85% | 2.6701 | 2.5874 |
| 11  Low entropy (nats) ↓ | 2.60% | 0.0019526 | 0.0015007 |
| 12  Density (mean cosine) | 8.33% | 0.94898 | 0.9512 |
| 13  Input noise (\|ΔNLL\|) | 13.02% | 4.2322e-05 | 4.0077e-05 |
| 14  Branches (token count) | 11.39% | 63.214 | 66.118 |
| 15  Unit overlap contrast | 23.18% | 0.15819 | 0.13447 |
| 16  In-context KL (nats) | 13.54% | 1.6733 | 1.5034 |
| 17  Head ablation (prob. drop) | 20.31% | 0.14541 | 0.092096 |
| 18  Token split (\|ΔNLL\|) | 9.90% | 39.972 | 39.986 |

192 answers, eight positions each. Rows marked * require three successors. They use 122 answers with a true peak in positions 1–5 and compare five candidates. † uses observations during or after B. ↓ picks the lowest value. All other rows pick the highest. NLL is negative log probability in nats. The two unnumbered questions about alternative cues and concentration have no proposed per-token predictor. [Their original results](../report1/IDEAS.md) are reported separately.

### Pythia · Original full B dataset · [CSV](ideas_news.csv)

| Idea | Predictability | Key token value | Non-key token value |
|---|---:|---:|---:|
| 01  Linked B surprise (nats) | 9.11% | 11.694 | 9.726 |
| 02  Closest B prefix (cosine) | 12.50% | 0.86162 | 0.83075 |
| 04  High entropy (nats) | 24.74% | 0.873 | 0.37261 |
| 11  Low entropy (nats) | 0.78% | 0.873 | 0.37261 |
| 15  Unit overlap contrast | 15.49% | 0.26698 | 0.20036 |
| 16  In-context KL (nats) | 20.83% | 2.2151 | 0.89476 |
| 17  Head ablation (prob. drop) | 6.25% | 0.33199 | 0.32923 |

384 highlights, 16 positions, 80 B steps with joint training. Ideas 01 and 02 are new analyses of archived values using all 64 incoming articles. The other rows reuse the available probes. Ideas 04 and 11 rank the same entropy in opposite directions. Unlisted ideas lack a matching score in this analysis.
<!-- end scores -->

## How to interpret the tables

For the news experiment with one article per B update, both scores are higher at keys on average. Neither rule beats always guessing the first token on exact hits. Group means and within-answer top-1 accuracy answer different questions.

**Correction to Report 1.** The 27.3% news result measured the surprise of old A targets. That score is constant when B changes. The representation experiment compared hidden and logit cosines on synthetic data. Neither result tested the corresponding proposal below on news.

**Question.** Starting from exactly the same model and old highlight A, can we predict how the largest loss position changes depending on which B the model learns? A peak measures a change in the next-token distribution. It need not be a branching point or a causal retrieval key.

## Design

Reconstructed six Pythia-160M checkpoints on CNN/DailyMail using three seeds and two topic orders. The old token log losses matched the archived values exactly for every checkpoint. Each checkpoint had 64 old articles and 20 separate B runs. Every run started from the same A weights and fresh optimizer state. Predictions were saved before learning B.

- **Single article.** Train on each of 16 B articles separately for eight steps. Evaluate every A highlight against each B. That gives 6,144 A–B comparisons.
- **Group.** Train separately on four disjoint sets of 16 B articles per checkpoint, eight steps each. Each prediction searches the entire incoming group. That gives 1,536 comparisons. The group and single runs share source articles.
- **Truth.** The largest full-vocabulary KL from the pre-B model to the updated model over 16 old tokens, using the same correct prefix at every position. A prompt has 64 article tokens and the summary marker. A slot denotes the next token to predict.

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

## Additional checks

The matching rule selected A position 1 in 5,578/6,144 cases. Of the 6,144 selected pairs, 490 were off diagonal and 115 had the same continuation token. The linked surprise score tied for highest at multiple A positions in 56.6% of cases. The news analysis of Ideas 01 and 02 always takes the earliest maximum. Other rows divide credit equally among tied predictions.

[One 16×16 example](MATRIX.md) · [Hits and token distances for all 6,144 pairs](idea2_pairs.csv) · [Additional controls](matched.csv) · [Design](protocol.md)

**Limits.** The six models and repeated comparisons are dependent. Neither measure is a reliable locator of a moving peak. Holding the update count fixed does not match learning strength. After eight steps, B token accuracy was 94.3% singly and 56.9% in groups. B training used highlight loss alone, differing from Report 1. The data do not rule out all possible ways to link incoming surprise to old contexts.

## Review question

Can the shared prompt ending explain the high cosine at slot 1? A follow-up could vary only the formatting of the prompt ending, hold the article and training data fixed, and check whether a shifted cosine maximum is accompanied by a shifted KL peak. This is a proposed control, not a completed experiment.

[Prediction code](predict.py) · [Training](run.py) · [Individual predictions](examples.csv) · [Learning checks](branches.csv) · [Saved arrays](results/) · [Verification](verify.py)
