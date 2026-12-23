# Report 3 reproducibility

[Results](README.md) · [Token measurements](data/tokens.csv.gz) · [Raw arrays](data/) · [Scoring](measure.py)

## Population and model

Use the [Report 1 news setup](../report1/REPRODUCE.md) and its pinned Pythia-160M snapshot and CNN/DailyMail 3.0.0 files. The population is the original planned evaluation of old training examples. It contains 64 A highlights per run and six runs. Each order sees two new topics after the first two. Topic labels are heuristic keyword assignments. Reverse order exchanges the training sets. An initially incorrect highlight stays in the population. Article counts are per run and reused items are dependent.

The input consists of 64 article tokens and a newline plus the Summary marker. For slot i the model sees exactly i−1 true highlight tokens. Slot numbers in the tables start at 1. Array indices, item numbers and repair targets start at 0. A trains for 160 updates at 3×10⁻⁵, then B for 80 updates at 2×10⁻⁵. Both optimize highlight cross-entropy plus 0.15 times topic cross-entropy on 16 examples sampled without replacement per update. The optimizer is fresh AdamW with zero decay and gradient norm clipped to 1. Training uses BF16 autocast and evaluation uses FP32. The first B update contains B examples only.

## Verification

1. Reconstruct both checkpoints. Compare post-A, one-step and final A token losses and the available success masks against Report 1. Compute KL(pre-B ‖ post-B) on all 50,304 vocabulary entries. Independently use double-precision log-target KL on the same logits and confirm every argmax. Compare stored values after the same zero floor as Report 1. The first maximum defines the sole key, even when a particular score is unavailable there.
2. Rebuild the manifest from the recorded seeds. Check token IDs, split sizes, uniqueness and positions. [Audit](data/audit.csv) gives counts by run. [One-step forecasts](data/one_step.csv) retain token IDs, scores and actual peaks. [Rapid B learning](data/rapid.csv) covers the 16 incoming examples used in each first update.
3. Check prefix similarities against the archived FP32 eight-example batches. Recheck unit overlap against the maximum across both archived continuation partitions and reproduce in-context KL. Shorter-prefix calls showed a small numerical discrepancy in one diagnostic (0.00357 nats). To isolate alignment, validation reruns every position at the original batch size and length with the unavailable suffix replaced by zero IDs. The checked token loss must agree exactly on both checkpoints. Sequential greedy decodes test cached generation. [Aggregation](aggregate.py) reopens the compressed token table and independently ranks individual rows to verify accuracy and means.
4. In [coverage by run](data/by_run.csv), n counts eligible keys and other_n counts all eligible non-keys. From 64 and 960 per run respectively, exclusions follow the definitions below. No batch is dropped. [All scores](data/summary.csv) includes diagnostics and distances. [Baselines](data/baseline.csv) compare conditional hits with rates over all 384 examples, counting uncovered keys as misses in the latter. The reference is expected accuracy under a random permutation among eligible articles within each run.
5. [Validation](validate.py) cross-checks the single-step repair graph with library AdamW and sequential decoding. It tests four targets per run, including the fourth article’s key.

## Definition choices and limits

- **1–2.** For full B, search 16×1,024 pairs per article. The nearest B prefix supplies both its correct next-token NLL and the maximum cosine. Ties use earliest row then column. [Fixed-A comparisons](data/competition.csv) count each distinct pair of single-article updates once within an A item. Those supplementary Report 2 updates used eight highlight-only steps.
- **2, scaling.** Both searches share a precomputed bank of B vectors. Streaming uses normalized mini-batch centroid updates over eight articles at a time, a second pass for one-byte cluster IDs and a fresh pass for refinement. The index stores FP32 centroids and a position map. The longest shortlisted prefix in each eight-item batch sets its forward length. [Timings](data/streaming.csv) include encoding A, index building, lookup and refinement. They exclude loading weights and the common B bank. Extra peak GPU bytes exclude model and B storage. Wall times reflect shared GPU use. [Offline k-means](data/approximation.csv) uses all vectors with a different timing scope.
- **3A–3B.** Perplexity is exp(NLL), evaluated in float64 from FP32 losses. The one-step score is signed. Find the largest B decrease in its actual batch. Controls use the nearest initial log perplexity among other B token occurrences in that batch excluding all selected winners. Matching allows reuse. Prefix match is maximum cosine over the 64 actual A keys. The prompt baseline prepends a space followed by “cloud”.
- **4 and 18.** Exclude candidate 16. Supply every previous true highlight token and generate the remaining positions after the candidate. Score a fixed suffix length without stopping on EOS. Idea 4 measures drop in fraction correct. Idea 18 subtracts the drop in exact suffix recall after a different-topic article substitution from the drop after candidate substitution. Matching standardizes non-key means to the key distribution in strata containing both groups.
- **5A.** Initially incorrect positions are outside the risk set. Observed-failure means exclude right-censored positions. [Correlations](data/failure.csv) also use negative time restricted at 80 including censored tokens. Restricted times at step 80 tie with failures on step 80. A rehearsal uses a separate reset post-A model and a single joint-objective step on A at the B learning rate. **5B** uses the B article in the same local row for the unrelated cue. Same-topic controls cycle the 32 A articles in a class. Removal retains the summary marker.
- **6–10.** The trend requires three successors (positions 1–13). Local and skip costs require both predecessors and successors (4–13). Two replacement draws per site sample from the run’s empirical A highlight vocabulary excluding the original token. For 9, positions 2–15 allow an earlier edit and a nonempty suffix. Rank by low mean suffix accuracy loss across earlier distances without using key labels. [Matched results](data/skip_matched.csv) additionally require the earlier token to be a non-key. Match by run, position and distance. [Variants](data/variants.csv) include random substitutions at all distances, the highest-probability alternative at distances 1, 3 and 6, and two-token replacement or reversal ending 1 or 5 tokens before the candidate. The article edit uses the first numeric or capitalized piece shared with the highlight as a proxy for relevance. Exclude records without one from this variant. The 0.05 split is absolute probability change before supplying the candidate.
- **11–14.** Entropy is in nats. Crowding uses eight other A states. Each weight noise level uses four independent Gaussian directions normalized over all parameters. Every position sees the same perturbed model within a draw. Select the direction maximizing mean KL without labels. Input variants each use four draws. One adds noise of 1% of each embedding norm. The other substitutes the preceding token. A separate control pairs each replacement with a random direction of exactly the same L2 norm applied at the identical input position. The branch graph clusters normalized A and B states at two resolutions. Each state has an edge to the cluster of the state after its token. The terminal destination uses the nearest centroid. Occupancy bins use floor(log₂ count).
- **15–17.** Measure top-64 unit-set overlap at layers 4, 8 and 12. Layer 12 is primary. Controls pair each A slot with a random B prefix. At a layer, simultaneously mute shared units at the 16 predictor states, or equally many random top-64 units per position. The effect is layer-wide. The two in-context demonstrations match the original news assignments. Measure attention mass and total variation after renormalizing on the aligned original context. Muting one head zeros its output before the attention output projection at every input position. The head control averages all 144 single ablations.
- **19.** Try every internal vocabulary cut of the original piece and select the last valid split. Require identical decoded text and a nonempty span without a Unicode replacement character. Keep earlier input IDs fixed and compare the original token NLL with the sum of the two parts. Divide absolute change by character length. [Matched estimates](data/matched.csv) group by character count, number of valid cuts and within-run frequency bin of the original token. These are proxies. The pretrained tokenizer’s segmentation frequencies are unavailable.
- **20.** Repairs use a common reset AdamW state with zero moments, zero weight decay, default betas, epsilon 10⁻⁸ and learning rate 3×10⁻⁶. Only correct-token highlight loss contributes. Joint arms use one pass of four minibatches with BF16 autocast. Each random draw stays fixed. Selectors exclude descriptive rows and any requiring outcomes or labels at scoring. Compute standardized differences on eligible tokens in both orders of the other two seeds. The independent arm uses one FP32 step per target with a fresh copy of all weights. The first AdamW update subtracts learning rate times gradient divided by absolute gradient plus epsilon. The parallel greedy decoder repeatedly updates all 16 predictions using only earlier tokens. After k passes, the first k predictions are final by causality. Stop at a fixed point or after 16 passes. Compare the other 15 positions against unrepaired greedy outputs using the same fixed-shape decoder for both. Joint repair uses a KV cache in both conditions. [Decoder checks](data/decoder_checks.csv) record disagreements in generated IDs and correctness after changing decode kernels. Tied best positions divide one unit of credit.

## Saved data

The [token file](data/tokens.csv.gz) holds run, item, article ID, one-based position, token ID, KL in nats, a Boolean key flag and raw scores named after each idea. Blank cells are ineligible. Remaining columns correspond to the auxiliary measurements in [measure.py](measure.py). Each run has the following arrays.

| File suffix | Contents |
|---|---|
| replay | A and B target IDs, B batch, 80 correctness masks, peak labels and rehearsal NLL |
| probes | Prefix and cluster statistics, head effects, shared units, cue, noise and segmentation measurements |
| budget | Four draws with equal L2 changes, holding all earlier input positions fixed |
| edits | Teacher-forced edited losses and greedy suffix results. Each suffix triple gives candidate probability, token accuracy and exact recall |
| joint | Training and validation targets, predictions after each arm, schedule and supervised positions |
| solo | Independently repaired predictions, iteration counts and original sequential baseline |
| check | Matched fixed-shape baseline used for independent gains and four separately verified repair outputs |

## Reproduce

Use the [Report 1 training dependencies](../report1/requirements-training.txt). Restore the prepared news folder with its original pool.json and local pythia/ folder. Keep both earlier reports alongside this one. Use a fresh checkout and empty state directory for a new run.

~~~bash
export NEWS_DIR=/absolute/path/to/prepared/news
export STATE_DIR=/absolute/path/to/new/model-cache
export OPENBLAS_NUM_THREADS=2
bash next.sh
python streaming.py
python input_control.py
python validate.py
python aggregate.py
python comparison.py
python pdf.py
python checks.py
~~~

Public data exclude weights and full articles. The saved measurements and selections suffice to render the report with python pdf.py.
