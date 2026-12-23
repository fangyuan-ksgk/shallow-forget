# Coverage and supporting checks

[Main results](README.md) · [Scoring definitions](METHODS.md) · [Full run counts](data/by_run.csv)

## Run reconciliation

| Run | A expected | A observed | Independent repairs | Optimizer checks | B steps | Clipped KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| n41r0 | 64 | 64 | 1024 | 4 | 80 | 1 |
| n41r1 | 64 | 64 | 1024 | 4 | 80 | 0 |
| n42r0 | 64 | 64 | 1024 | 4 | 80 | 0 |
| n42r1 | 64 | 64 | 1024 | 4 | 80 | 3 |
| n43r0 | 64 | 64 | 1024 | 4 | 80 | 1 |
| n43r1 | 64 | 64 | 1024 | 4 | 80 | 0 |

Across 6,144 unrepaired positions the single-item fixed-shape decoder differed from the cached batch decoder at 18 generated tokens and 0 correctness flags. The two decoders disagreed on 0 exact highlights. Each repair uses the same decoder for its before and after scores. [Decoder checks](data/decoder_checks.csv) also record the comparison against the original sequential baseline.

Each run also has 64 incoming articles and 32 old-topic validation items. Zero labels changed under double-precision KL. The optimizer checks compare each token of greedy generation on four independently chosen test positions per run with library AdamW. All 6,144 independent interventions trained on one token each.

## Eligibility

| Idea | Eligible keys | Other tokens | Excluded keys | Excluded others |
| --- | ---: | ---: | ---: | ---: |
| 1 | 384 | 5760 | 0 | 0 |
| 2 | 384 | 5760 | 0 | 0 |
| 3A | 384 | 5760 | 0 | 0 |
| 3B | 384 | 5760 | 0 | 0 |
| 4 | 356 | 5404 | 28 | 356 |
| 5A | 219 | 2944 | 165 | 2816 |
| 5B | 384 | 5760 | 0 | 0 |
| 6 | 306 | 4686 | 78 | 1074 |
| 7 | 213 | 3627 | 171 | 2133 |
| 8 | 213 | 3627 | 171 | 2133 |
| 9 | 302 | 5074 | 82 | 686 |
| 10 | 213 | 3627 | 171 | 2133 |
| 11 | 384 | 5760 | 0 | 0 |
| 12 | 384 | 5760 | 0 | 0 |
| 13 | 384 | 5760 | 0 | 0 |
| 14 | 384 | 5760 | 0 | 0 |
| 15 | 384 | 5760 | 0 | 0 |
| 16 | 384 | 5760 | 0 | 0 |
| 17 | 384 | 5760 | 0 | 0 |
| 18 | 356 | 5404 | 28 | 356 |
| 19 | 365 | 5261 | 19 | 499 |
| 20 | 384 | 5760 | 0 | 0 |

The same ground truth applies to every row. Positions with insufficient successors or earlier context remain labeled but cannot receive that score. For Idea 5A only observed failures of initially correct tokens contribute to the negative-step mean. For Idea 19 only a valid split with identical decoded text qualifies. [Top-1 using all 384 highlights as denominator](data/baseline.csv) is shown alongside the conditional rate in the download.

## Idea 2 · Memory and search time

| Clusters | Finalists | Agreement | Top-1 | Distance | Seconds | Index KiB | Extra peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 16 | 100.00% | 12.50% | 6.95 | 0.268 | 0 | 23.4 |
| 32 | 2 | 84.11% | 12.24% | 6.82 | 0.940 | 97 | 23.5 |
| 32 | 8 | 93.75% | 10.68% | 6.94 | 0.932 | 97 | 23.7 |
| 128 | 2 | 88.28% | 12.24% | 6.91 | 0.942 | 385 | 23.8 |
| 128 | 8 | 97.14% | 12.24% | 6.96 | 0.962 | 385 | 23.8 |

Agreement is the fraction choosing the same A position as exhaustive search. Distances are absolute errors in tokens. Timings include A encoding and refinement. Index size covers the saved centroids and assignment map. Extra peak measures transient allocated GPU memory above the model and shared B vectors. The streaming reference retains no persistent A index.

## Perplexity tails

| Idea | Group | Mean | Median | 95th percentile | Largest absolute value | Share of absolute sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3A | key | -22351 | 0.0010074 | 34.189 | 3.3124e+06 | 38.53% |
| 3A | other | -2705.7 | 7.8321e-05 | 2.869 | 1.1936e+07 | 56.90% |
| 7 | key | 8.131e+16 | 1.2475e+07 | 4.9597e+13 | 1.4818e+19 | 85.56% |
| 7 | other | 4.338e+19 | 1.0049e+07 | 2.7781e+13 | 1.4941e+23 | 94.96% |
| 8 | key | 2.5577e+19 | 3.6777e+07 | 2.1583e+15 | 5.4355e+21 | 99.77% |
| 8 | other | 3.7238e+20 | 4.6098e+07 | 5.1294e+13 | 1.3356e+24 | 98.89% |
| 10 | key | 8.131e+16 | 1.2475e+07 | 4.9597e+13 | 1.4818e+19 | 85.56% |
| 10 | other | 4.338e+19 | 9.9081e+06 | 2.7781e+13 | 1.4941e+23 | 94.96% |

The last column is the largest absolute observation divided by the sum of absolute observations in its group. Very low correct-token probabilities can dominate a raw perplexity mean. The main table retains all observations without clipping these scores. [All distributions](data/distribution.csv).

## Additional measurements

[B-specific changes](data/competition.csv) · [One-step predictions](data/one_step.csv) · [Matched incoming tokens](data/rapid_matched.csv) · [Failure times](data/failure.csv) · [Matched interventions](data/matched.csv) · [Matched skip distances](data/skip_matched.csv) · [All edit variants](data/variants.csv) · [Raw diagnostics](data/summary.csv) · [Repair draws](data/repair.csv)
