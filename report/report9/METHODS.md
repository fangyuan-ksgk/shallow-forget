# Report 9 · Methods and reproducibility

[Findings](README.md) · [Design notes](DESIGN.md) · [Upstream protocol](../report4/METHODS.md) · [Original positional finding](../report5/)

## Question and scope

Do training examples that change only one member of an old prompt–answer pair increase damage to the first response token? Does the KL peak move when the first conflict moves? Does learning another cue for an answer compete with retrieving it from its original cue? We study verbatim recall over 16 tokens. A KL peak and a first greedy error are separate outcomes.

**Illustration, with words standing in for tokens.** Let P describe a port reopening and Y begin “The port reopened on Friday”. Let Q describe a vote and Z begin “Voters approved new rules yesterday”. The four cells train P with Y, P with Z, Q with Y, or Q with Z. The prefix arm trains P with “The port reopened on yesterday…”. This artificial splice moves the first disagreement to slot 5. We always test whether P still produces Y. Real inputs and edits use tokenizer IDs and preserve whitespace. Awkward or false summaries are possible by design. The example is illustrative and carries no empirical counts.

## Starting models and inputs

We reuse Report 4's [manifest](../report4/data/manifest.csv), model and [input revisions](../report4/data/inputs.json). Each source has 8 disjoint draws (101–108) of 64 old A pairs, 64 new B1 pairs and 64 unused B2 pairs. The sources are CNN/DailyMail, XSum, DialogSum and arXiv summarization. Hashes are checked before training. All 6,144 document prefixes and 6,144 target spans in these splits are unique within their respective pools. A shared news story or paraphrase could still occur.

Each prompt contains the first 64 document tokens and the fixed marker `\nSummary:`. Targets contain the first 16 summary tokens with leading space. Pair row i of A with row i of the independently drawn B1. P,Y denote A, Q,Z denote B1, and W is the B2 prompt at that index. Q and W are held constant as probes even in branches that train P. A and B index consecutive training phases.

- **fixed** (`p160`) reproduces the setup of Report 5. Starting from Pythia-160M, train A for 160 updates at 3e-5. The 488 pre-B exact answers form its retention sample.
- **extended** (`m160`) continues each fixed model on A with fresh AdamW at 1e-5. Check mastery every 16 steps, stopping at 58/64 exact or 400 additional updates. Include the run that missed threshold. The primary sample is 1,855 answers that were exact before B. This gives more power to examine lost memories, but changes both the weights and the eligible population. These training regimes share all 2,048 old examples. They are not independent replications.
- **all** keeps every A including examples never recalled perfectly. In this population a wrong token need not be newly lost. The 16/16 filter uses only pre-B performance. We never restrict a treatment comparison to examples forgotten by that treatment.

## Intervention and evaluation

Each B branch reloads the same post-A weights, resets fused AdamW with zero weight decay, and takes 32 updates at 2e-5. Per step it samples the same 16 of 64 indices without replacement using the seed plus 10, in two microbatches of 8. Sampling restarts at every step from the whole pool. We clip gradients at 1, use FP32 weights and BF16 autocast in training, disable dropout, and supervise only the 16 answer tokens. Evaluate at 1, 8 and 32 steps. The main endpoint is 32.

| Arm | B inputs | What the comparison measures |
| --- | --- | --- |
| replay | P,Y | Continued supervision of the exact original pairs. Pre-B without updates is a separate reference with zero KL and zero mistakes on learned items. |
| conflict | P,Z | New answer at the same cue. The first token may coincide. |
| alias | Q,Y | Full prompt replacement while training the very same answer. |
| fresh | Q,Z | Ordinary training on new data. The answer multiset is identical to conflict, and the prompt multiset is identical to alias. |
| rotated | Q and the previous row's Z, wrapping at 64 | Deliberately incoherent control with the same prompt and answer marginals as fresh. |
| keep4 | P with Y[1–4] followed by Z[5–16] | Force a shared prefix. Analyze first disagreements at 1 and 5 on exactly the same eligible pairs. |
| change32 | First half of Q, last half of P, and Y | Intermediate replacement preserving the part closest to generation. |
| mix0, mix1 | All Q with 32 Y and 32 Z, then complementary assignment | A seeded random permutation (seed + 9001) chooses indices. Each item supplies one exposed and one heldout outcome, in different runs. Other rows change too. This contrast measures exposure under this allocation policy and allows interference between rows. |
| foreign | Q from the next source with original Y | Fixed model only. Use CNN/DM → XSum → DialogSum → arXiv → CNN/DM. |
| crossfresh | That source's Q,Z | Matched natural control on the same four directed edges. |

The nine extended arms and the four newly trained fixed arms (replay, conflict, alias, foreign) yield 32 × 13 = 416 new training runs. Fixed fresh and crossfresh come from 64 [archived Report 4 runs](../report4/data/measurements.zip) with the same training procedure. The broader [Report 5 bridge](source_bridge.csv) uses all twelve edges, averaging three cross-source controls per old example. It cannot be directly substituted for the four-edge comparison. The [source gap contrast](source_contrast.csv) pairs (crossfresh − fresh) − (foreign − alias) on the same four edges. It changes answer identity, prior exposure and coherence together. It is an exploratory interaction, not a decomposition into causal shares. The earlier processing-speed pilot is excluded. Design notes are local, not an independent preregistration. Treat support, dose ordering, cue correlations and subgroup analyses as exploratory.

## Quantities and contrasts

- At position j, use P with the correct old prefix up to j−1. Compute full-vocabulary forward KL(post-A ‖ post-B) in nats with a zero floor. `kl1` is the position-1 value. `rest` sums positions 2–16. `share1` averages the per-example fraction of total KL at 1. `peak1` is the proportion whose earliest maximum is 1. A peak can move solely because other positions changed.
- `bad1` is the risk of an incorrect first greedy token among all eligible examples, including fully retained ones. `first` is the first index whose correct-prefix argmax is wrong, or 0 if none. This equals first greedy divergence because the prefixes agree until then. Later correct-prefix hits differ from later free generation. `bad5` denotes **first** error at 5. `target_rest` scores correct-prefix accuracy over 2–16. `exact` requires 16/16. `drop` is pre-B minus post-B probability of Y₁ under P. Positive values indicate damage. `b_learned` measures 16/16 recall of the assigned B pair, which can be low despite many B updates.
- `diverge` is the first token at which the two answer scripts actually differ, 0 if identical. At that position, matching the replacement under P is a stricter outcome than an error. [Replacement counts](replacement.csv) separate wrong-token alternatives. The `shift` sample requires divergence at 1 under conflict and at 5 under keep4. This selection uses tokens before training. The prefix intervention alters the first four labels and subsequent training contexts together.
- `q_gain` and `w_gain` are increases in p(Y₁) under Q and W. `q_over_w` subtracts the latter from the former. `cue_loss` is shrinkage of the P−Q probability gap, equal to drop + q_gain. It mixes loss and generalization. [Routing](routing.csv) counts P and Q hits after B. For foreign only, Q is from the other source and W is from A's source. Only within-source contrasts use W as a matched negative control.
- [Within-item ordering](dose.csv) tests whether the outcome increases strictly at both prompt edits. [Cue specificity](specificity.csv) correlates Q minus W learning with damage under P, excluding P entirely from the cue-learning score. Compute Spearman within each source × seed and average by eligible item count. Constant blocks are excluded from correlations only. For contrasts, take item-level differences on both axes before ranking. Correlations cannot identify an internal memory mechanism. A token can be easy under several prompts.
- [Paired contrasts](paired.csv) are left minus right. The interaction is (conflict − replay) − (fresh − alias), the extra effect of changing answers when the prompt is held fixed at P instead of Q. [Relative KL](relative.csv) divides item-weighted means for the two arms, separately at position 1 and across the other 15. [Support](support.csv) counts appearances of Y₁ among each B pool's 64 openings. Its unit is an A–donor comparison, with separate unique-item counts. Prompt overlap is multiset token intersection divided by 64, excluding the marker.
- Use item-weighted means with paired percentile bootstrap intervals. Resample eight seed IDs as whole blocks, retaining all their sources, examples, training arms and doses. Enumerate all 6,435 count vectors and weight by their multinomial probabilities. For a subset with zero selected items in a resample, condition the interval on nonempty resamples. Only eight seeds are available. Intervals are descriptive 95% marginal intervals without multiple-testing adjustment. They quantify sampling variability here, not uncertainty across architectures, hyperparameters, or datasets.

## Replay

In a checkout containing Reports 4 and 9, run these commands from this directory with Python 3.12. Install DejaVu Sans and Droid Sans Fallback in the Linux paths given in [figures.py](figures.py). The included offline bundle has both input archives. Once Python dependencies and fonts are installed, CPU analysis needs no network, model files or raw articles.

```bash
python -m pip install -r requirements.txt
bash reproduce.sh
```

[measurements.zip](measurements.zip) stores one NPZ per new training branch. Each file contains reference and post-B correctness masks and negative log probabilities, positional KL, alternative-token scores, input change masks, B accuracy and cue tests. [overlap.csv.gz](overlap.csv.gz) holds design counts and masks. [items.csv.gz](items.csv.gz) has 92,160 item × arm × time rows. The unique key is model, source, seed, item, arm, step. Missing fields reflect unmeasured combinations, particularly cue and B probes for archived controls. [summary.csv](summary.csv) and [blocks.csv](blocks.csv) give pooled and per-seed means. [verify.py](verify.py) checks edits against design masks, reproduces outcomes and contrasts, and compares the 32 new fresh branches against the archive. [audit.csv](audit.csv) also checks FP32 first-position KL against a separate FP64 summation.

For GPU reconstruction use a new path in a full checkout. This downloads the sources used in Report 4, verifies hashes, regenerates both post-A checkpoint families, trains the new branches and compares them against the same archive. Allow space for 64 FP32 checkpoints plus source files. The original device was a shared RTX 4090. Numerical equivalence on other kernels or hardware is not assured. The checks stop on mismatched reference masks or differences beyond tolerance. Use the archived CPU route for the reported numbers.

```bash
python -m pip install -r ../report4/requirements-gpu.txt -r requirements.txt
bash rebuild.sh /path/to/new-run
```

With existing Report 4 model snapshots and raw reference NPZs, set NIGHT_DIR to the folder with state/ and sets.npz, NEWS_DIR to the parent of pythia/, and TEST_OUT to a fresh directory for branches. Run `bash launch.sh`, `python overlap.py --prepare`, `OPENBLAS_NUM_THREADS=1 python analyze.py --pack`, then `bash reproduce.sh` in a working copy. The launcher resumes from completed NPZ files. Narrative text describes the archived run.
