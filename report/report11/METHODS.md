# Report 11 · Layer and projection audit

[Design notes and amendment](DESIGN.md) · [Original protocol, splits and definitions](../report10/METHODS.md)

Reuse the 96 post-A checkpoints and their 192 B outcomes from Report 10. Evaluations use A summaries that were exact before B. Prediction states see the document, summary marker and correct earlier response tokens. For 160M there are 12 residual block outputs and the final normalized readout. For 70M there are 6 block outputs and the readout. The last block is captured before final normalization. The extractor checks that applying the layer norm recovers the readout and that the baseline top-eight B neighbor indices, target matches and cosines agree with Report 10. This is nearest-neighbor scoring, without fitted cluster assignments.

Seven variants at each depth use the same eight-neighbor rule. Estimate all transforms on the 1,024 A prediction states separately in each old model. Apply them unchanged to A, B1 and B2. Divide each transformed vector by its norm before computing cosine. Raw leaves states unchanged. Center subtracts the global mean. Slot subtracts the A mean at that response position. Standard divides centered coordinates by the square root of the coordinate variance plus the ridge. Remove1 and remove8 subtract the projection of centered states onto the first one or eight principal axes. Whiten rotates centered states into the eigenbasis of the A covariance and divides each axis by the square root of its eigenvalue plus the ridge. The ridge is 10% of mean coordinate variance. A shared orthogonal change of basis preserves cosine in exact arithmetic. The signed reversal tests that identity.

For raw midpoint and readout scores, compare 1, 4, 8, 16 and 32 neighbors. Signed gives matching targets negative cosine instead of zero. Support is negative agreement mass. Similarity drops target filtering. Concat uses mean cosine from two normalized layers. In extended 160M, an exploratory supplement averages all 12 raw block similarities, removes the span of differences between A position means, removes each state's component along its own last input embedding, or whitens only retrieval or only weights. Whitening across all vectors is fitted without labels. The final baseline is evaluated in float64 from Report 10 neighbors, with other scores stored in float32. The CPU verifier checks exact aggregate baseline agreement.

The primary risk score is concordance on surviving pairs in the same run, slot and B arm. Equal scores receive half credit. First and later partition this measure. Token, freq and support additionally require matching target identity, B count and **original readout** neighbor support count, respectively. Absent and present restrict both targets. Top1 is earliest maximum on strict losses. Null retains the distributions of both choices and outcomes and reassigns labels within run. Late versions exclude position 1 from both true labels and candidates. Paired B compares at the earlier of two unequal first-error times, a diagnostic with an outcome-selected slot. Full definitions and training settings are in [Report 10](../report10/METHODS.md). Observation counts are not independent sample sizes.

Layer and projection selection uses pooled same-position concordance in seeds 101–104. The primary holdout uses 105–108. Parallel leave-one-source-out controls refit the selection rule using other sources. Intervals resample whole seed blocks from fixed choices with multinomial weights on all count vectors. There are only four holdout seeds. No correction for multiple comparisons. Full-sample results and failure slices are descriptive. Failure examples select the largest within-slot inversions. Geometry statistics average over entire training blocks, including items not perfectly recalled before B. RMS cosine is the mean of block-specific root mean squares.

## Reproduction

Use Python 3.12 with the fonts from [Report 10](../report10/METHODS.md). In a checkout with the four ZIPs here and ../report10/probes.zip run the following.

```bash
python -m pip install -r requirements.txt
bash reproduce.sh
```

The archives contain scores, aggregated geometry and diagnostic counts. To re-extract using a CUDA environment, set NIGHT_DIR and NEWS_DIR as in Report 10 and LAYER_DIR to a fresh output directory. With all 96 post-A snapshots present, run `python extract.py`, `python supplement.py`, `python package.py`, then the CPU replay. Original computation used a shared RTX 4090. The archive route avoids kernel differences. Input text, hidden vectors and weights are excluded.
