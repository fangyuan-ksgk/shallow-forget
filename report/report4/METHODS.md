# Report 4 · Reproduction and interpretation

## CPU-only replay

Use Python 3.12 with the packages in [requirements.txt](requirements.txt). Run the following from this directory. Analysis reads the published archive of correctness masks and numerical scores. No weights, article text, GPU or network are needed once dependencies are installed.

```bash
python -m pip install -r requirements.txt
python reproduce.py --no-pdf
python report_pdf.py
```

For the PDF, install the DejaVu Sans and Droid Sans Fallback fonts at the paths in [report_pdf.py](report_pdf.py). The scripts regenerate the per-block CSVs inside `tables/`, the summary tables and the PDF. A copy of the [previous table](previous.csv) supports the historical appendix. The upstream Report 3 files are needed only to refit the already-frozen weights or to replay the historical analysis using [frozen.py](frozen.py) and [evidence.py](evidence.py).

## Training from scratch

Use a separate empty destination with room for approximately 210 GB of local checkpoints plus input files. Install a CUDA-compatible PyTorch build, then the remaining packages in [requirements-gpu.txt](requirements-gpu.txt). These jobs used a shared RTX 4090. The training scripts limit a process to 24.5% of visible device memory. Set `PAGE=1` if the larger optimizer buffers need staging on the host.

```bash
python reproduce.py --train /path/to/fresh-directory --dry-run
python reproduce.py --train /path/to/fresh-directory
```

The runner copies source files and sampling metadata into a new directory and runs [the completed jobs](completed.txt). It keeps the published evidence unchanged. The original jobs used this sequence of training scripts in a resumable queue. Numerical equivalence across devices, kernels and package versions is not guaranteed. The selection of rank arms is recomputed from the new training outputs. The PDF contains narrative about the archived findings and should be regenerated only for those findings. The training option therefore produces numerical tables only.

## Samples and task

- The four sources are [CNN/DailyMail 3.0.0](https://huggingface.co/datasets/abisee/cnn_dailymail), [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum), [DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) and [arXiv summarization](https://huggingface.co/datasets/ccdv/arxiv-summarization). The dialogue benchmark is described in the [DialogSum paper](https://aclanthology.org/2021.findings-acl.449/). Use the first training shard in each source. [Input hashes](data/sources.json), [source revisions](sources.py), [160M inputs](data/inputs.json) and [70M inputs](data/pythia70.json) identify the extracts and snapshots.
- [prepare.py](prepare.py) considered the first 6,000 records per source, normalizing whitespace, truncating input text at 1,200 characters and target text at 500, and taking 64 input tokens and 16 target tokens with a leading space. It excluded short examples, duplicate prompts, duplicate targets, duplicate IDs within a source and the original CNN/DailyMail pool. See [exclusion counts](data/coverage.json). The draw uses a deterministic random permutation of each eligible pool. Prefixes and targets are unique across the 7,168 selected examples. Similar underlying articles or stories may remain. [rebuild.py](rebuild.py) reproduced the token hashes from the [row manifest](data/manifest.csv) without the old pool.
- Draws 101–108 each contain four domains. Each domain has 64 A, 64 B1, 64 B2 and 32 held-out V examples. V is another sample from the training shard. A, B1 and B2 are disjoint. A refers to the original task. B refers to the incoming task. B1 and B2 start from the same post-A weights. For a cross-domain test, the incoming B1 set comes from another source. Arms and doses share data. Repeated branches do not increase the number of independent A examples beyond 2,048.
- The model receives the 64 input tokens, a newline and the Summary marker followed by the true preceding target tokens during scoring. Greedy evaluation starts at the end of the marker and generates exactly 16 tokens without stopping early. Exact recall requires all 16 to match. Free-token accuracy scores matches at the corresponding fixed positions. Correct-prefix accuracy supplies all earlier reference tokens. These outcomes measure verbatim training recall and are sensitive to shifts and paraphrases. The setup is sequential summarization with no topic head. The class-incremental CNN/DailyMail experiment remains in [Report 3](../report3/).

## Model sequence and endpoint

Both Pythia sizes use the same tokenizer. Training uses summary-only cross-entropy with BF16 autocast, FP32 parameters, fresh fused AdamW at each phase, zero decay, a batch of 16 sampled without replacement per step in two microbatches of eight and gradient clipping at 1 during A and B. Dropout stays disabled. The fixed run has 160 A updates at 3e-5, then 80 B updates at 2e-5. Scores at steps 8, 32 and 80 are endpoints. Step 1 supplies early forecasts. In the extra-A study, continue each 160M A run at 1e-5 with fresh AdamW. Stop at 58/64 exact A summaries or 400 extra updates, checking every 16. All runs including the one below threshold are retained. Extra training changes the weights as well as recall, so it is a sensitivity test.

Compute full-vocabulary KL(post-A ‖ post-B) at each of 16 identical correct prefixes in FP32 with a zero floor. Use the earliest maximum. A top-1 hit means that the largest score within that summary selected this position. The uniform reference is 6.25%. The position reference is the inner product of the empirical candidate and peak position histograms within the same draw and corpus. For B specificity, score both A–B1 and A–B2 pairs, then exchange the forecasts while retaining the actual peaks. Report the paired difference averaged over both directions. Cross-domain specificity compares each own-source B1 with each of the other three sources. Correct and exchanged pairings use exactly the same answers.

## Replicated annotation scores

| ID | Score and timing |
| --- | --- |
| 1 | Initial B token NLL at the most similar prefix among 1,024 B predictor states by final-layer cosine. |
| 2 | Maximum of the same cosines before B. |
| 3A | Per-token exp(NLL) after one B step minus before, in float64. Extreme values make means unstable. |
| 3B | Absolute change in A NLL from prepending a space and cloud. No B data. |
| 11 | Entropy after one B step minus initial entropy in nats. |
| 12 | Mean cosine of the eight nearest other A predictor states. Both high and low are reported, using the original positive means. |
| 16 | KL from the original A distribution to the distribution with two B demonstrations prefixed. Demonstrations are consecutive B rows, starting at the A item index with wraparound. The wrong-answer control rotates answers by one. |
| 20 | One independent update per candidate. The mean change on the other 15 generated positions is a fraction. N/A denotes a retrospective outcome. |

The historical [22-row table](previous.csv) is kept separate. Old NLL, old entropy, the first slot, the earliest old mistake, four neutral prompt words, variants of the demonstrations, sampling-error mass and frozen predictors are extra controls. The probability mass of a first sampling error at position j is the product of all previous true-token probabilities times one minus the current probability. Frozen linear scores use within-summary ranks and ridge-regularized conditional softmax. [Coefficients](data/frozen.json) were learned only on Report 3. They forecast three distinct labels, the peak, first error and best repair. A-only variants remove incoming features. The first-error label uses the first wrong greedy token. On an exact answer, fixed-budget repair defaults to slot 1. Predicting first-error locations is evaluated only on failed answers.

## Intervention and cost

1. Independent repair restarts the original B checkpoint and empty optimizer state for every position. One FP32 step at 3e-6 uses the first-step AdamW formula with epsilon 1e-8 and zero decay. Each repaired model decodes one answer. The original 15-token score excludes the supervised token. For a head-to-head comparison drop both selected positions, score the same 14 tokens, and use zero difference when selectors agree. Peak versus random averages over all 15 non-peaks. Best-repair ties give fractional credit. A causal decoder can recover the exact greedy sequence by updating every position in parallel until stable or 16 iterations. Each iteration fixes at least the next position after the already stable prefix.
2. For a no-update intervention, keep the generated prefix, force one reference token and greedily continue. When only one correct-prefix prediction fails, forcing that token suffices for exact recovery. With multiple such errors a single forced token cannot recover the entire sequence. This is a deterministic property of this metric.
3. Joint repair uses one model for 64 A examples, four updates per pass, optimizer reset between arms, AdamW at 3e-6 with BF16 autocast, identical schedules and no clipping during repair. One and four passes are reported. All arms re-evaluate A, B1 and V. Full replay supervises 1,024 target occurrences per pass. Sparse replay supervises 64. The equal-label whole-summary control chooses one of each batch of 16 examples and uses all 16 targets only on that row. Its remaining rows have zero loss. It covers fewer distinct articles. Each random non-peak position is fixed across passes. The three selections are averaged before block resampling. A separate approximate t interval over the three draws uses 4.303 times the sample standard deviation divided by √3.
4. Four fixed arms come from the [held-out rankings](data/selection.csv). Each draw is excluded across all domains while the other seven determine absolute pooled standardized differences and directions on the seven replicated localization scores. In the main run the order was 16, 3B, 1 and 11 in every fold. The final one uses one B step. The original broader candidate pool is preserved in Report 3.
5. Adaptive replay refreshes the largest KL, earliest wrong prediction or largest target NLL before each pass. The first pass is checked against the static rule. A diversity baseline uses four different random slots per summary. The matched budget counts target occurrences entering the gradient and optimization steps. It does not match stored data, access to full reference tokens, forward passes or time. Peak-based targeting also needs the A model or cached reference distributions. Adaptive NLL needs the current model and true answer. The cyclic transfer test uses CNN/DailyMail → XSum → DialogSum → arXiv → CNN/DailyMail.

## Checks and uncertainty

Use [verify.py](verify.py), [check_replay.py](check_replay.py) and [unit_tests.py](unit_tests.py) for independent checks. The archive stores correctness masks instead of generated token IDs or text. Recompute lexical metrics from the source inputs if required. A loss spike alone is insufficient to prove a discrete memory mechanism. The selected endpoints and later additions are dated in the [protocol and updates](PROTOCOL.md).

The eight whole draws are the resampling units. Within a draw, all four sources, checkpoints, arms and B branches remain paired. The block bootstrap enumerates all 6,435 possible count vectors with their multinomial weights and uses the 2.5th and 97.5th percentiles. All-answer estimates weight sources equally. Conditional effects pool eligible answers within the resampled draws. Only eight draws are available. Intervals are descriptive, with no multiple-comparison adjustment. The original protocol's primary independent contrast is peak versus uniform non-peak at 32 B steps on fixed 160M. All refreshed targeting results are exploratory.

## Retrospective error distribution

[concentration.csv](concentration.csv) ranks the 16 positions within each answer by descending forward KL. The all-answer share is the mean of each position's fraction of that answer's total KL, computed before averaging over items. The error analysis restricts to answers that were exactly correct after A, including those retained after B. Each correct-prefix error in that population represents a newly wrong prediction. The gap contrasts rank one with the rank named on each row, on the same examples. The old-difficulty control selects the highest original NLL on each example. [concentration.py](concentration.py) verifies the sums of the new error counts against the separate failure analysis. This additional diagnostic was added after inspecting the primary outcomes and uses the same post-B logits for ranking and correctness. The ranked profile alone cannot establish causation.
