# Ordered corrections under greedy decoding

## What is new

This is exploratory. The question arose from Reports 12–14, after seeing their results. The geometry analysis reuses archived training outcomes. The equations motivated new single-position interventions. After comparing those to existing prefix trajectories we ran a second set of direct paired interventions. The fixed-window and matching checks followed the first positive interaction. No selectors were tuned or fitted. The earlier annotated ideas remain in their [original comparison](../report14/comparison.csv).

## Exact statements

Let a fixed prompt and deterministic model define one greedy token for every history. Write the reference as y of length L. Define a fault at j if argmax given the **true** history through j−1 differs from the reference. Sort these positions into F, with D elements. Let the sentinel be L+1. For a set T of positions where we supply exactly the correct token, let C(T) count the leading run of matches, including supplied positions. Write the spacings as

$$g_i=f_{i+1}-f_i,\qquad f_{D+1}=L+1.$$

As long as the generated history matches the reference, every unforced, nonfault position is correct. The first unforced fault ends that run. Induction gives

$$ C(T)=f_1-1+\sum_{i=1}^D g_i\prod_{k=1}^{i}\mathbf{1}\{f_k\in T\}. $$

For D=0 use C=L. This is a monotone supermodular set function since every term pays a nonnegative reward for including an entire set. For any budget r, taking the earliest r faults is optimal for prefix length. Full exact recovery requires and suffices to include all D. No independence assumptions enter. This is an oracle bound for a specific intervention, with no charge for locating errors. It says nothing about the fewest weight updates or changed prompt tokens. Exact recovery by fixing slot 1 alone among losses requires D=1 and the fault to be at 1.

With only two supplied positions, the mixed difference for the first two faults is exactly the second spacing. For the first and third, omitting the second, it is zero. Prefix length mechanically imposes this result. We therefore test a different outcome, the count of correct tokens **after** the later position. That score can recover after a deviation and is neither necessarily monotone nor supermodular.

## Model for means and diagnostic decomposition

Condition on the first fault and D. The sum of the spacings is S = L+1−f₁. If their conditional means agree, the expected prefix gain with r successive corrections is S min(1,r/D). Randomly permuting the observed spacings is one sufficient model. In particular the mean gain G from always supplying slot 1 is approximately the mean of H = L times the indicator that slot 1 is a fault, divided by D **per item**. Subtract the opening indicator to count autonomous gains. The assumption is testable and fails in some strata. For instance faults {1,2,3,4} and {1,13,14,15} both give H=4, but actual gains 1 and 12.

A separate exact null chooses a uniform cyclic origin of the fault mask. Only D origins begin at a fault. At each such origin the gain is the distance to the next fault on the circle, with a full circuit for D=1. These distances sum to L, so mean G is 1. Mean autonomous gain is 1−D/L. This rotates a mask, not the words of a real prompt. The audit enumerates all 65,535 nonempty length-16 masks and every rotation.

Let N be the net change in all matches including the forced slot, and W the number of matches after the leading run. Then N = G + change in W. This gives an exact accounting identity

$$N-1=(H-1)+(G-H)+(N-G).$$

The three columns in [geometry.csv](geometry.csv) record opening incidence weighted by inverse D relative to uniform rotation, spacing residual and changes in matches after deviation. At B mastery, the cross-minus-same difference of +0.852 in N splits into about +0.879, +0.011 and −0.039. This is descriptive. The rotation null of 1 applies to G only. See [contrasts.csv](contrasts.csv) for paired intervals and fixed-depth checks.

## Data and chronology

All outcomes are on old training examples. A is a document-to-summary set learned first. B has new documents and their answers. Score 16 summary tokens by fixed-length argmax without stopping. The eligibility rule requires all 16 to be correct immediately before B and at least one error afterwards. The denominator is branch exposures. Multiple B arms and training times reuse A. The same model family and truncated outputs limit generalization.

* [Report 12](../report12/METHODS.md) supplies the grid of SAMSum, BillSum and PubMed, 16 old and 64 new records, seeds 201–208. Pythia-160M trains on A up to 128 steps at 3e-5, checking for 15/16 complete every eight. Each B starts independently from A with fresh AdamW at 2e-5, batch 16, clipping 1. Evaluate B updates 1, 8, 32 and first measured ≥58/64 B exact, every eight updates. The follow-up uses disjoint draws 209–216 for SAMSum to SAMSum or PubMed, chosen after development. The format arms move a colon across 15 identical B target tokens, with the natural 16 as control. All other positions move too. The natural arm overlaps m160. Report 12 also supplies [training and intervention accuracies](../report12/).
* [Four-source models](../report4/METHODS.md) use the first 64 document tokens, a fixed Summary marker and the leading 16 summary tokens. Each source has 64 A and a disjoint B of 64 per seed 101–108. Fixed A trains 160 steps at 3e-5. Extended A continues at 1e-5 up to 400 more, checking for 58/64 each 16 steps. B trains 32 steps at 2e-5 with fresh AdamW, batch 16. The 32 extended branches use same-source B1. The 64 fixed branches use same source and the next source in the cycle CNN/DailyMail → XSum → DialogSum → arXiv → CNN/DailyMail. There are 1,796, 475 and 481 losses respectively. The cycle samples just four cross-source directions. These are checks across settings, not untouched test data.
* [News](../report3/METHODS.md) adds 125 losses over six CNN/DailyMail branches with both topic orders, seeds 41–43. Train 160 A steps then 80 B steps, learning rates 3e-5 and 2e-5, batch 16 and additional topic loss weighted 0.15. Articles can recur.

## Intervention and uncertainty

Each mask archive contains 102 named NPZs, including empty branches. For each lost example, solo.zip stores one free continuation and 16 runs forcing only position j. pairs.zip repeats the arms with the first fault also forced. Even before the later intervention the model generates all other tokens freely. Each archive has hit with shape (losses,17,16), item giving zero-based A row, and pre and ok with correct-history correctness on all rows. No source text, token IDs or weights. There are 2,877 × 34 = 97,818 trajectories including duplicate controls. The direct factorial score for later position j uses exactly the same scoring window in all four conditions.

$$\Delta_{1,j}= [M(\{f_1,j\})-M(\{f_1\})]-[M(\{j\})-M(\varnothing)].$$

M counts correct positions strictly after j through the end, or the next one or four in sensitivity analyses. Full-tail tests include j=16 with zero remaining. Fixed windows require sufficient length. [skip.csv](skip.csv) compares rank 2 and rank 3 within answers. The bothwrong subset requires each candidate to be wrong before intervention both with and without the first correction. [matched.csv](matched.csv) instead compares different answers in shared strata, weighting each stratum by the smaller rank count. The positions can be matched exactly this way, but the two answers still differ. Shared-history effects under greedy decoding do not establish an internal memory mechanism.

Intervals are percentile 95% intervals from exact multinomial enumeration of draws with replacement of the original training seeds. Keep sources and arms together, recompute pooled ratios per draw and drop draws with an empty denominator. Contrasts resample the same seeds on both sides. Three news seeds give poor resolution. No correction for multiple comparisons. The common and common_depth subsets pair losses by source, seed and A item, optionally equal D. Conditioning on post-training outcomes limits causal interpretation.

## Numerical checks and reproduction

The free and first-correction masks agree with the archived prefix runs on all 2,877 cases. Direct paired interventions are primary. [One trajectory](exceptions.csv) has a prefix length inconsistent with the archived mask on the arXiv branch. A [GPU recheck](numerical.csv) of the next token showed a sign change in target logit minus best competitor across batching and cache modes. Two of 2,595 second-fault joint counts differ from [prefilling the identical history](prefill_diff.csv). Dropping both changes the extended interaction from 1.279 to 1.277. An additional difference when prefilling redundant correct tokens is flagged in faults.csv.gz. No observations were removed from the main estimates.

Run from this folder with Python 3.12, requirements.txt, fonts-droid-fallback and fonts-dejavu-core.

```bash
bash reproduce.sh
```

This runs on CPU with the two local archives plus report12/{outcomes,mastery,format}.zip, report13/decoded.zip and report14/greedy.zip in sibling folders. The portable download includes all seven. geometry.py reads old results. solo.py checks the first interventions and later sequential corrections. audit.py checks identities, budgets and contrasts. factorial.py measures direct pairs. figures.py renders the report. Item archives use one-based positions and zero-based row indices. Bit 0 of err_mask marks slot 1. [interaction.csv](interaction.csv) conditions on *all* earlier corrections, while [factorial.csv](factorial.csv) conditions on only the first. At rank 2 they differ only by numerical issues.

Optional GPU reruns require the full repository, the original Report 3 and 4 checkpoints and sets, plus Report 14 inputs.zip. Use NEWS_DIR and NIGHT_DIR from those reports. The scripts resume saved branches under NIGHT_DIR/solo15 and pairs15. To rerun from scratch use fresh output folders. The separate numerical check writes the local machine's margins.

```bash
python intervention.py
python intervention.py --pairs
python numerical.py
bash reproduce.sh
```
