# Report 13 · Measuring memory after an exact prefix

[Chinese report](README.md) · [PDF](Shallow-Forget-Prefix.pdf) · [Upstream training, four sources](../report4/METHODS.md) · [Three sources, follow-up and format](../report12/METHODS.md)

## Sequence of work

The prefix question followed Report 12. All training data, greedy baselines and reference-context masks already existed. This study computes new endpoints and runs new inference on saved checkpoints. There were no optimization steps. The time interaction, prefix control and rollout KL are exploratory. The follow-up was selected in Report 12 before these endpoints were examined. Its data are disjoint from the original grid but have been analyzed previously.

A is an old set of documents and summaries. B consists of new documents with their own summaries. The input is 64 document tokens and a fixed newline and Summary marker. Score the 16 target tokens, excluding the prompt and any supplied prefix. Prompts remain unchanged at test time. Each sequence must be completely correct under greedy generation before B. Greedy here means fixed-length argmax decoding without sampling, stopping or alignment edits.

| Study | A per seed and source | A optimization | B sources per A | Seeds | Pre-B exact |
|---|---:|---|---|---|---:|
| grid, 160M | 16 | up to 128 steps, check 15/16 every 8 | SAMSum, BillSum, PubMed | 201–208 | 356/384 |
| follow, 160M | 16 SAMSum | same | SAMSum and PubMed | 209–216 | 110/128 |
| p160 | 64 | 160 steps | CNN/DailyMail, XSum, DialogSum, arXiv | 101–108 | 488/2,048 |
| p70 | 64 | 160 steps | same four | 101–108 | 532/2,048 |
| format, 160M | 64 | 160 then up to 400 extra at 1e-5 | same source, final vs initial colon, natural reference | 101–108 | 1,855/2,048 |

All Pythia runs use summary cross-entropy, fresh AdamW per stage, batch 16, clipping at 1 and learning rates 3e-5 on A and 2e-5 on B. B contains 64 records. The main endpoint is 32 B updates. Other checkpoints share the same runs. Two A runs missing the early stopping threshold remain eligible on a per-answer basis. Format moves a colon across the same 15 B tokens. Changing source mixes semantics, style and difficulty. The cosine sensitivity picks the closest and farthest B set per A using mean position-wise maximum hidden cosine before B, as in Report 12.

## Three questions

1. **Is the entire suffix exact?** Let e(j) indicate a wrong post-B argmax given the correct old history through j−1. Set L equal to the largest j with e(j)=1, or zero if none. After supplying k true tokens, the whole continuation is correct iff L ≤ k. Induction gives this equivalence since the histories agree up to the first deviation. L=16 has no successful nonempty suffix. For example, errors at 1 and 9 require k=9 even if two targeted substitutions would suffice. We report all k from 0 to 15. The reference masks identify exact success but cannot determine partial free accuracy after a deviation.
2. **How much does the model generate correctly?** On 32 matched pairs of 160M post-B checkpoints, rerun all k. Compare own-source B with CNN/DM → XSum → DialogSum → arXiv → CNN/DM, one outgoing donor per source. Of 488 originally exact targets, 475 and 481 became inexact. For k ≤ 8 always score slots 9–16, including cases where generation went wrong before slot 9. Compare same-length prefixes from the preceding A row with wrap-around, including duplicates and separately excluding accidental exact matches. This control changes plausibility as well as content. Cached inference uses batches of 32. Three first-divergence mismatches across 65,536 trials triggered a recomputation of the corresponding microbatch of eight with the original reference scoring shape. All first-divergence and exact outcomes then agreed. All k=0 masks agree with the original free runs. The 65,536 includes unlearned rows for verification only.
3. **Does the distribution stay close?** All KL values are in nats, pre-B distribution first. Reference KL uses the original prefix for both models at every position j. Average over j > k. Changing k only changes which terms are included. Rollout KL instead compares pre-B given true history against post-B given the supplied prefix and its own continuation through j−1. Average over fixed slots 9–16 at k=0,1,4,8 on the matched pairs. This includes context drift after deviations and can change causally with prompting. It is an average of next-token divergences along one path, not sequence-level KL. Independent rollout replays on the learned rows check agreement with archived reference KL up to divergence. Low-KL thresholds are illustrative, with no universal cutoff.

## Reading the tables

- [contrasts.csv](contrasts.csv) contains seed-paired estimates. Left/right are own/cross for source, closest/farthest for cosine and back/front for marker. Delta is right minus left. Values are fractions except positions and KL. k of −1 denotes a baseline. exact, free_acc, tf, kl, at1, last and opening_kl use all eligible memories. rescue and single use only cases lost under that arm, with single indicating exactly one wrong reference argmax. both_lost restricts to pairs that failed in both arms. first1 restricts to those failing at position 1. low and joint denote suffix KL below or equal to the threshold and its intersection with exact suffix success, conditional on initial loss after B.
- Own-source A is repeated once per cross-source donor for pairing. Hence grid left counts are doubled and four-source left counts tripled in contrasts. [distribution.csv](distribution.csv) gives raw unduplicated arm counts at 32 steps. last_at_k and first_at_k at 0 count intact cases. [cells.csv](cells.csv) separates each source and donor. [items.csv.gz](items.csv.gz) holds only aggregate measures per answer and branch.
- [rollout.csv](rollout.csv) contains partial and exact generation. acc scores the free suffix, next the first unsupplied position, tail the last eight tokens, gain the paired improvement over k=0 and control the difference from a transplanted prefix. [drift.csv](drift.csv) reports fixed-tail KL on those checkpoints. [transitions.csv](transitions.csv) tracks cases that needed 1 to k tokens at step 8. [interaction.csv](interaction.csv) compares changes in the cross-minus-own rescue rate between 8 and 32 steps.
- Recompute pooled ratios for every bootstrap sample of the eight whole seed blocks with replacement. Weight all 6,435 count vectors by multinomial probability and take percentile bounds. Keep donors, times and repeated A rows together. Exclude undefined ratios. Eight seeds give limited precision. Intervals are unadjusted for multiple comparisons. Conditioning on loss can change the case mix. The comparison restricted to joint failures is descriptive. Exact 16-token recall is sensitive to paraphrases, positional shifts and truncation.

## Reproduction

Use Python 3.12, DejaVu Sans and Droid Sans Fallback as configured in figures.py. From this directory in the repository or extracted bundle, run

```bash
python -m pip install -r requirements.txt
bash reproduce.sh
```

CPU replay reads decoded.zip and drift.zip plus report4/data/measurements.zip and report12/{outcomes,format}.zip from sibling folders. The new archives contain correctness indicators, row indices and KL values without raw text, token IDs or weights.

To repeat the optional GPU inference, use the Report 4 training environment with NEWS_DIR and NIGHT_DIR defined as upstream. Restore the 32 fixed Pythia-160M A states, their own and cyclic B checkpoints at step 32, and sets.npz. Use fresh prefix13 and drift13 cache directories under NIGHT_DIR. The GPU scripts replace local copies of their respective archives. Different kernels can change near ties.

```bash
python decode.py
python drift.py --gpu
bash reproduce.sh
```

On replay, all 3,904 learned-row trajectories in drift.zip agreed with decoded.zip. Across 6,317 tail predictions with identical conditioning histories, mean absolute KL difference from the original full-pass computation was 0.000128 nats and maximum 0.00606. One original check using 0.0005 absolute plus 0.001 relative tolerance failed. The replay reports the differences and uses empirical regression guards of 0.001 mean and 0.01 maximum. The measured KL values are unchanged.
