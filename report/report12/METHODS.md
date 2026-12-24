# Report 12 · Protocol and reproduction

[Design chronology](DESIGN.md) · [Study report](README.md) · [Source-by-source results](cells.csv) · [Paired contrasts](contrasts.csv)

## Samples and language models

**New experiments.** Use the training partitions of [SAMSum](https://huggingface.co/datasets/knkarthick/samsum), [BillSum](https://huggingface.co/datasets/FiscalNote/billsum) and [PubMed summarization](https://huggingface.co/datasets/ccdv/pubmed-summarization). Use the dialogue and summary, bill and summary, and article and abstract respectively. Exact dataset revisions and files are in [download.py](download.py), with content hashes in [prepare12.py](prepare12.py). The papers are [SAMSum](https://aclanthology.org/D19-5409/), [BillSum](https://aclanthology.org/D19-5406/) and [long-document scientific summarization](https://aclanthology.org/N18-2097/).

Process the first eligible 2,048 rows per source in file order. Collapse whitespace and clip input and output to 1,400 and 500 characters. Take the first 64 input tokens and 16 answer tokens, adding a leading space to the answer. Skip short records and duplicate document prefixes or target spans across these pools. Permute each pool using seed 12027. Draw 16 A and 64 B items per source and seed 201–208. Every A arm shares its old checkpoint and each B batch is reused across A sources within seed. This yields 24 A training runs and 72 B branches. The [manifest](manifest.csv) identifies source rows and the hash of their little-endian int32 token arrays. Related stories can still occur across splits.

The follow-up was selected after looking at early development results. It uses the next eight disjoint draws, 209–216, with SAMSum A and either SAMSum or PubMed B. There are eight fresh A models, 16 new B branches and no pooling with the initial grid. The choice of direction makes the initial estimate optimistic. Reproduction does not require choosing a new direction based on reanalysis.

Pythia-160M uses the same snapshot and tokenizer as [Report 4](../report4/METHODS.md). Input is 64 tokens plus the fixed newline and Summary marker. Only the 16 target tokens are supervised. Fit each A at 3e-5, testing every 8 updates, stopping at 15/16 completely correct sequences or 128 steps. Use the last checkpoint even if the threshold is missed. Reset to those weights before each B. Use 32 updates at 2e-5, fresh fused AdamW with zero decay, BF16 autocast, 16 records per update split into two microbatches of 8, gradient norm clipping at 1. Sample without replacement within a step, resetting the same draw sequence for every donor. Check steps 1, 8 and 32. Earlier checkpoints share a trajectory. The A batch is small to enable many paired full-model runs. This is a memorization test with truncated outputs.

**Archived comparison.** Report 4 supplied Pythia 160M and 70M models trained on 64 A items in each of eight seeds for each of CNN/DailyMail, XSum, DialogSum and arXiv. Each old task received own-source B and three different-source B branches. The old A stage used 160 fixed steps. Evaluate B at 8, 32 and 80 updates. Steps, A cohort sizes and repair protocols differ across old and new studies. Infer exact one-cue rescue from reference-prefix argmax masks. The old archive does not contain every one-cue free continuation. Independent parameter repairs are available for 160M at step 32 on the four matched directed transitions CNN/DM → XSum → DialogSum → arXiv → CNN/DM, with their own-source controls.

**Format test.** A separate follow-up starts from Report 4's 32 extended 160M A models (1,855 fully recalled answers). Preserve all B1 documents. Move the same colon from the end of the first 15 summary tokens to the beginning. Each paired B sequence has the same length and exact token counts. The intervening prefix and shifted positions differ. Compare both to untouched 16-token B1 summaries. These 96 branches use B steps 8 and 32. The natural arm is checked against archived reference-prefix masks. This is an output-format stress test, not a semantic distance experiment.

## What counts as recovery

Include only A answers reproduced exactly before B. Report the fraction of wrong tokens in free greedy generation, over 16 fixed positions, and the fraction of answers with any first error. A shifted yet semantically correct paraphrase can score poorly. A high wrong-token fraction may arise from one early error plus downstream divergence.

For the reference answer, collect each position's next-token argmax under the correct prefix. Define **depth** as the count of incorrect argmax positions. A deterministic greedy decoder must be corrected at every one of these positions to exactly reproduce that reference, and needs no other corrections. This is an operational count of oracle interventions. It cannot identify how many facts were erased. Among lost answers, the fraction with depth one is the single-cue full rescue rate. A depth of two or more means at least one residual error. For a short example, if positions 1 and 9 are the only reference-prefix errors, supplying 1 yields the correct prefix through 8 and then fails at 9.

For the fresh and format runs, decode a second time with only the first wrong token forced to its reference value. Keep the full unforced and forced correctness masks. Subsequent tokens are free. Check the first mismatch after repair against the next reference-prefix error and resolve any first-position numerical discrepancy with consistent full-shape scoring. The exact identity between depth at most one and forced exact recovery is verified for every sequence. The budget curve in [curves.csv](curves.csv) uses that same identity for multiple corrections.

- **forced_loss** is the error fraction after supplying one token. **forced_gain** is uncorrected loss minus that residual. **forced_fraction** divides summed net gain by summed original loss. **forced_net** excludes the corrected slot and uses the other 15 positions. The last two measures address differences in room for recovery and direct credit for giving one answer.
- **Parameter repair** restarts each post-B model three times. Apply one FP32 first-step AdamW update at 3e-6, epsilon 1e-8, zero decay and no clipping, supervising all 16 A rows jointly. Use first error (slot 1 for already correct rows), a uniformly selected different position, or all 16 positions. Keep the identical row budget even for A rows omitted from retention scoring. Evaluate from the original prompt with no cue. The random comparison excludes both supervised positions, measuring the common 14. Dense supervision uses 16 times as many labels. B accuracy is measured under true prefixes. Old independent repairs instead restart for every individual example.
- **Distance.** The primary contrast is other-source B minus own-source B, equally weighting the alternative sources for every old answer. For the continuous-score check, compute each old position's maximum cosine to any B prediction state under the post-A model. Average across 16 positions. Compare the least versus most similar of all candidate B batches for each answer. This is a relative measure of pre-B representation similarity. It does not isolate semantic distance, familiarity, target frequency or optimization difficulty.
- **Other slices.** [Joint outcomes](joint.csv) count how often both directional criteria hold in the same pair. Contrasts also include pairs lost under both arms, pairs with the same first error and pairs with identical initial numbers of wrong tokens. These are post-treatment subsets. Selection may bias the comparisons and they cannot establish causal mechanisms. In the marker arm the comparison is front minus back or front minus untouched, never a distance label.

The primary endpoint is 32 updates. All means are item weighted. Near rows are repeated once per paired alternative in the contrast calculation. The unique old-item count and number of comparisons are both shown. A proportion of lost answers uses its own loss denominator in each arm. Percentile 95% intervals enumerate the multinomial count vectors of the eight resampled seeds, keeping sources, models within each analysis and paired branches together. Means and ratios are recomputed on each draw. Ignore empty resamples for undefined ratios. These are marginal exploratory intervals without correction for multiple comparisons. The design notes record the sequence of decisions, not an external preregistration.

## Replay

On Python 3.12 with DejaVu Sans and Droid Sans Fallback installed, run these commands from report12. CPU analysis uses the two measurement archives here plus ../report4/data/measurements.zip. Text and model weights are unnecessary.

```bash
python -m pip install -r requirements.txt
bash reproduce.sh
```

The archive for natural tasks is [outcomes.zip](outcomes.zip). [format.zip](format.zip) stores the controlled format experiment. All files use masks, summary statistics and scores without article text or raw IDs. See [items](items.csv.gz), [format items](style_items.csv.gz) and [seed sums](blocks.csv).

For GPU reproduction install Report 4 GPU requirements in addition to the packages above. Set NEWS_DIR to the parent of the pinned pythia/ snapshot. For format controls only, set NIGHT_DIR to the upstream work directory containing sets.npz and the 32 extended A checkpoints in state/. Set DEPTH_DIR to a fresh writable directory. Use a working copy, because packaging replaces the local archives. The original jobs used a shared RTX 4090. Different hardware or kernels can perturb greedy ties.

```bash
python download.py
python prepare12.py
python train.py
python confirm.py
python format_probe.py
python build.py --pack
python style.py --pack
bash reproduce.sh
```

## Additional slot-1 intervention

[first_token.py](first_token.py) reconstructs a fixed correct first token without parameter updates. If free decoding already has that token, use its entire free mask. Otherwise use the original first-error-corrected mask. Under deterministic decoding the two inputs agree exactly with the desired intervention in their respective cases. Check exact continuation against all 15 subsequent reference-context argmax positions. [first_token.csv](first_token.csv) includes every saved step of the three-source, follow-up and format arms. Rescue divides fully restored cases by post-B failures. Residual divides wrong tokens by 16 times all initially exact exposures. Restored is the relative net reduction in those errors. Common error pools positions outside the union of slot 1 and the original first error, dropping only slot 1 for intact answers. The final column scores exact slots 2 through 5 among losses, including any supplied token within that window for the first-error arm. It does not measure free-only recovery for that arm.

## Accuracy, cost, and unassisted replay

Run accuracy.py with outcomes.zip and relearn.zip to regenerate accuracy.csv, budget.csv, cost.csv and replay_trace.csv. Sequence accuracy uses the original 16 tokens with no edits other than those specified. For B and the replay arms the all-correct greedy event is computed exactly from true-history argmax agreement at all 16 slots. tf_B is reference-context token accuracy. The learned group selects A using only the pre-B checkpoint. The all group counts all 16 per A branch. Each B denominator includes all 64 examples per branch. All reported percentages weight examples, with repeated exposures. In each cue-only row B is unchanged by construction. For every-error correction the minimum count of immediate substitutions is exactly the number of wrong true-history argmax predictions. At every position the prior output must be correct, so each such substitution is necessary and together they suffice. This is a reference-dependent intervention. True-prefix length is a separate measure.

In opening.csv, share is the fraction of free errors contributed by first-position failures. Conditional recovery is the net fraction of errors restored within those failures. Their product equals overall fixed-first recovery. The contribution of each factor is its difference times the average of the other factor. This is descriptive accounting. The other metric removes the supplied first slot from numerator and denominator. Both_open conditions on paired failures at slot 1. Intervals use the same whole-seed paired bootstrap as above.

For the additional single-seed pilot, run relearn.py after prepare12.py in the GPU setup. It reproduces the first complete seed's nine post-B checkpoints, checking pre-B A, post-B A and B correctness against the archive. Starting separately from each post-B checkpoint, apply one fixed-first FP32 update at 3e-6 or relearn all 16 A summaries using fresh AdamW, batch 16, 1e-5 and the original clipping and BF16 setup. Stop at the first all-16 exact checkpoint, capped at 64 updates. Evaluate every step on A. Log B at baseline, every fourth step, at recovery of the originally learned set and at the stopping point. No B training occurs during repair. This pilot was added after the original findings. Its stopping times and measured cost are specific to this optimizer and dataset. The original full-grid parameter controls remain unchanged.
