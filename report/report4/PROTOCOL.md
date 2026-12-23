# Overnight extension · Locked before seeing new model outputs

Singapore, 23–24 December 2026. Report 3 is the discovery dataset. This is a focused external replication of the user's loss-key and repair hypotheses. The [full ordered table](../report3/) remains the reference. All runs including negative results stay in scope. Raw values and denominators take priority over ranking.

## What would count as evidence?

1. **Does the measured key actually help?** Primary contrast is repair at maximum KL versus a uniformly chosen non-key on the same item, averaged over all 15 possible choices. For each comparison score only the same 14 other tokens, after one independent update and greedy generation. Primary endpoint is 32 incoming updates on B1, Pythia-160M. Also retain the original 15-token metric, exact recall, first failure, matched position, initially exact and actually lost subsets, and dose 80 if complete. A label chosen with knowledge of the endpoint is an oracle.
2. **Can we locate it before updating?** Compare Idea 3B (prepend cloud), Idea 16 (two B demonstrations), Ideas 1–2 and old NLL. Report exact top-1 and distance, the within-run position reference, and token means in original units. Changing B1 to B2 within the same corpus is the primary specificity test. Compare matched and crossed peak hits for the same A. One-step forecasts are separate.
3. **Is there a simple retrieval explanation?** A single forced correct token during greedy generation changes no weights. Compare the KL peak with the first greedy error and all same-length alternatives. Re-evaluate weight repair against choosing the first error and the most surprising post-B target. Examine performance when these controls disagree with the KL peak. These are diagnostics requiring post-B information.
4. **Can one supervision token per item work jointly?** Compare dose, update budget and supervision choices with the same starting point, including #20, random non-key, pre-B predictions and full replay. Score old recall and damage to the new material separately. The label budget differs by 16× between sparse and full replay for equal passes.

## Sampling and timing

- Use distinct draws 101–108, with no repeated 64-token input or 16-token target across the sampled material. Exclude prior CNN/DailyMail prompts, targets and IDs. Each block and corpus has 64 A, 64 B1, 64 B2 and 32 V examples. V is a reserved sample of the same source split. No task classifier is added for these external datasets. This tests sequential summarization, a change from the class-incremental setting in Report 3.
- For each A restore exactly the same weights before B1, B2 and alternative incoming domains. The full crossing of four A sources and four B1 sources is a secondary test. Neither cross-domain nor B2 reuses an A item. Pythia-70M supplies a secondary size replication on the same inputs. The common marker is newline plus Summary and colon. Train 160 updates on A, up to 80 on B, summary-only cross entropy. Evaluate at 1, 8, 32 and 80 incoming updates. Use the post-A model's full-vocabulary forward KL to each post-B model on identical true prefixes. First maximum wins.
- Primary summaries cover all 64 items in each complete block. Show each domain, the unweighted mean across domains, and uncertainty from resampling seed blocks with all domains in a block kept together. Report differences and sample sizes. Avoid treating repeated tokens, branches or doses as independent trials. Additional diagnostic variants are exploratory. Missing or failed blocks remain pending. A result on this sampled population is not a universal claim.

## Follow-up motivated by Report 3 only

The paired 14-position reanalysis of the old data (evidence.py) found that selecting the first wrong free-running token beat selecting the largest KL by roughly ten percentage points. This was measured before inspecting fresh repair results. The first error is available only after B. On exact decodes our fixed-budget fallback is slot 1, and we also isolate failed decodes. We therefore test the following additional **exploratory** predictions before B.

- For each slot form the mass of a first sampling error under the original model, product of previous true-token probabilities times one minus the current true-token probability. Compare with old NLL, always first, and the earliest maximum change under an irrelevant prompt.
- Apply the same calculation to distributions with two incoming demonstrations and to a control with identical articles and permuted demonstration answers. Compare the ability to find the first error, the KL peak, and a useful supervision target separately. A pseudo-error under sampling is a heuristic for greedy failure after training.
- During repair compare gains upstream and downstream of the targeted position, and changing one token in the generated sequence without a weight update. This separates correcting the input to subsequent predictions from recovering the entire stored answer.

## Stress test for initial mastery and frozen transfer rule

One fresh CNN/DailyMail block had no exactly correct 16-token answers after the fixed A budget. We retain it and all other fixed-budget blocks. As a separate sensitivity analysis, continue every 160M A checkpoint on its own A examples until at least 58/64 are exact. Check every 16 steps at a lower learning rate, with a maximum of 400 additional updates. The decision sees no B outcomes. Keep all blocks at the cap even if they miss the target. Use the same incoming data streams. This tests whether results reflect weak initial learning. The cohorts are paired with the fixed-budget runs and are not extra independent samples.

Fit a simple ranking rule to Report 3 alone. Use within-highlight ranks of the old surprise, entropy, prompt sensitivity, prefix crowding, B surprise, cosine and demonstration KL, plus a first-error probability under the initial distribution and relative position. Predict the largest KL, the first wrong free-running token or the best repair location. Freeze all weights before testing out of sample. No transfer labels may be used to select settings. These are exploratory follow-ups with one fixed regularization level and no tuning.

## Additional position controls

In the first pilot block with weak initial learning, simply choosing slot 1 appeared useful. Before starting joint repair, add an always-first arm, a within-block permutation of first-error positions, the initial-model sampling hazard, and the frozen A-only repair ranker. Include the post-A greedy error as a separate pre-B baseline in the single-item analysis. These are exploratory. Record how often the error rule and the KL peak choose the same slot. When comparing them exclude both targeted positions and score ties between selectors as zero difference.

## Ordered replication and budget priorities

For the primary 160M / 32-update extension, repeat the original four-rank joint comparison with the seven localization metrics replicated here (1, 2, 3A, 3B, 11, 12, 16). Hold out a whole draw across all four sources. Rank by the absolute standardized key versus non-key difference using only the seven other draws, with its sign fixing the selection direction. Freeze before starting these four arms. The ranking is restricted to the replicated subset and includes two one-step forecasts. This leaves the full CNN/DailyMail table and its original ranking in Report 3 unchanged. Show each random draw, its approximate three-draw Student interval and the separate block-level uncertainty.

If capacity permits, extend the lower-dose test to the additional-A cohort. Use the cyclic order CNN/DailyMail → XSum → DialogSum → arXiv → CNN/DailyMail for the single cross-domain independent repair replication. Coverage takes priority over adding further conditions. Only complete eight-draw cohorts count as replications.
