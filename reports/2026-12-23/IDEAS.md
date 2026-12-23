# Shallow Forget · 22 questions in annotation order

[Progress and review questions](README.md) · [Original notes](../../study/ANNOTATIONS.md) · [Illustrated report](../../study/Shallow-Forget-Idea-by-Idea.pdf) · [Data and code](../../study/experiments/)

These are the 18 numbered ideas, two extra uses of numbers 3 and 5, and two opening proposals. Every section gives the page in the PDF. The test of a geometric trie is partial. We retain the negative results.

## Reading the experiment

**A** is the old training set. **B** is the new one. Compute next-token KL from the old model to the updated one on the same ground-truth old prefix. A *loss key* is the slot with the largest KL. Its share is that maximum divided by the sum over the answer. This is a measurement on a fixed path. A *repair key* would be the slot whose supervision best restores memory. One does not imply the other.

**GPT-2.** Three seeds, 64 synthetic facts each. Each has two identifiers X and Y and the same eight-word answer. B shares X’s first identifier token. The worked example is seed 41, zero-based item 2. X is `Code stores rule:`, Y is `Code provision agric:` and B is `Code stores includes:`. X and Y both lead to `unclear usual losing usually headed resolved suspicious lect`. B leads to `several usual several Syrian Houston node opin define`. Slot 5, **headed**, has the highest final loss. Slot 6 first failed earlier. Y still works. The tables show slots 1–8 in order.

**Pythia-160M.** Two orders per seed, each with 64 old and 64 new training examples. Sport and politics versus health and crime, with keyword-derived labels. The model predicts either the topic or 16 highlight tokens given 64 tokens of the article. News hit rates generally cover all 384 old article–run observations. Only 128 were initially exact. See [the review brief](README.md) for the subset and budget controls.

**Hit** is the fraction of selected slots matching the loss peak. Ties split credit. **Shuffle** is expected hit rate after breaking item correspondence within a run while retaining position frequencies. **Rank ρ** is Spearman correlation across tokens, averaged over runs. A dash marks missing or ineligible slots. Examples illustrate one item, while comparisons use the stated sample. Sign and timing matter. Pre-B scores can be computed without updated weights, although these analyses are exploratory.


## IDEA 01 · When the new word is unexpected (p. 5)

If the old model strongly expects a different word in B, does that tell us where A will be forgotten?

**Test.** Before learning B, score every correct B word by its surprise. Test the most surprising position against the largest change on B itself, then against the same position in the paired old X and Y answers.

**Example.** Columns use X’s words. The B row scores its own words at those slots. At slot 5, B’s “Houston” was most surprising, and X’s “headed” suffered most.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B surprise | 9.502 | 10.339 | 6.012 | 10.857 | 24.867 | 8.553 | 20.524 | 17.119 |
| Final KL | 0.043 | 0.026 | 6.9e−4 | 0.054 | 2.111 | 0.055 | 5.3e−5 | 9.2e−4 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| B surprise → B change | 24.5% | 12.8% | 0.21 |
| B surprise → X loss | 14.6% | 13.2% | 0.01 |
| B surprise → Y loss | 11.5% | 12.8% | 0.00 |
| Old surprise → news loss | 27.3% | 8.5% | 0.72 |

The example is a hit. Across the toy data, new-token surprise was better at locating B’s own learning. On news, the old target’s surprise gave a strong baseline.

**Open question.** Old-target surprise requires the original answer. It tests a different prediction from scoring the incoming examples alone.

Evidence in `study/experiments/` · prior_results.csv / news/localization.csv / study.py

## OPENING PROPOSAL · Two routes to the same memory (p. 6)

If one cue stops working, can a different cue still retrieve the exact answer? Here B shares one identifier with X. Its answer is sampled independently.

Compare X and Y recall after B shares one X identifier token or neither. With overlap, both routes worked in 56 cases, only X in 33, only Y in 41, and neither in 62. The worked example lost X but retained Y.

| B cue | X exact | Y exact | Y advantage |
| --- | --- | --- | --- |
| Overlapping | 46.4% | 50.5% | 4.17 points |
| Unrelated | 50.0% | 51.6% | 1.56 points |

The additional 2.60 points are small. Cue dependence is compatible with two separately stored answers. [Paired results](../../study/experiments/paths.csv)

## OPENING PROPOSAL · How concentrated is memory loss? (p. 7)

Your next proposal asks how much loss falls on a few positions and whether repairing those positions gives more retention per supervised token.

Mean largest-token shares were 62.8% after synthetic B and 50.7% after a separate FineWeb continuation on GPT-2. The two training budgets differ. On Pythia news the share was 32.6% overall and 43.8% among initially memorized items. Flat profiles give 12.5% for eight slots or 6.25% for sixteen. Any unequal profile exceeds its flat reference by construction. Equal-label peak repair recovered 68/96 held-out old toy answers versus 66/96 with full replay. [Repair records](../../study/experiments/repair.csv)

## IDEA 02 · Do similar states predict similar words? (p. 8)

Can the similarity of two internal representations stand in for the similarity of their predicted logits?

**Test.** For every X prefix and every B prefix, compare the last hidden states by cosine similarity. Repeat for mean-centered logits and vocabulary probabilities. Measure how well the rankings agree.

**Example.** Each column compares X with B at the same slot in the paired fact. Slots 1 and 5 have almost equal hidden similarity, but their output similarities differ.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| State | 0.905 | 0.869 | 0.958 | 0.904 | 0.905 | 0.913 | 0.837 | 0.862 |
| Logits | 0.624 | 0.545 | 0.783 | 0.492 | 0.515 | 0.53 | 0.547 | 0.5 |

| Hidden cosine vs. | Pairs | Logit ρ | Prob. ρ |
| --- | --- | --- | --- |
| Seed 41 | 262,144 | 0.129 | 0.074 |
| Seed 42 | 262,144 | 0.098 | 0.050 |
| Seed 43 | 262,144 | 0.131 | 0.050 |
| Mean across seeds | — | 0.120 | 0.058 |

Hidden similarity gave little information about output similarity. Logits are the scores before softmax, and turning those scores into probabilities weakened agreement further.

**Open question.** This tests a particular final-layer cosine. Prefix pairs reuse the same examples, so the pair count overstates independent evidence.

Evidence in `study/experiments/` · early.py / geometry41–43.npz / 512 old prefixes × 512 new prefixes per seed

## IDEA 03A · Hard at first, then learned quickly (p. 9)

Does a high initial perplexity combined with a large drop after just one update identify a key?

**Test.** Rank positions twice within each answer by initial perplexity and by its drop in perplexity units. Multiply ranks. Separately test one full-batch update on A from base GPT-2, rehearsal after A, and an update on B.

**Example.** The base model gave “lect” the highest initial surprise. Its rapid improvement kept it first in the joint ranking. The eventual peak was “headed.”

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial NLL | 11.861 | 13.326 | 12.258 | 10.477 | 11.334 | 13.544 | 12.048 | 16.91 |
| Rank product | 9 | 36 | 20 | 1 | 4 | 49 | 20 | 64 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| Initial A surprise only | 9.4% | 12.7% | -0.01 |
| First exposure to A | 10.4% | 12.8% | -0.01 |
| Rehearse A once | 13.8% | 13.1% | 0.24 |
| Train on B once | 14.6% | 13.2% | 0.02 |

The joint score changed with the starting model. After A was mastered, one more rehearsal put the score less than one percentage point above shuffle.

**Open question.** A simulated update on B requires the new labels and a training step. It is an early test, separate from a frozen-model forecast.

Evidence in `study/experiments/` · prompt.py / early.py / signals.py / probes.csv and temporal.csv

## IDEA 03B · Does a stray word give the key away? (p. 10)

Would a harmless change to the prompt affect the key differently from other answer tokens?

**Test.** Add a leading space, or prepend one of four words: cloud, paper, green, music. Rank each token by the absolute change in correct-token log loss. Average the four word effects. Repeat before and after B.

**Example.** Compare “Code stores rule:” with the same query preceded by a space. Before B, word 1 moved most. After B, word 5 moved slightly more.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Space before | 0.085 | 1.7e−5 | 2.0e−5 | 7.9e−5 | 1.4e−4 | 8.5e−6 | 1.1e−6 | 8.3e−7 |
| Space after | 1.071 | 0.43 | 0.008 | 0.041 | 1.11 | 0.029 | 2.6e−4 | 5.4e−4 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| Space before B | 14.6% | 11.4% | 0.16 |
| Word before B | 12.5% | 11.5% | 0.17 |
| Space after B | 49.0% | 12.8% | 0.79 |
| Word after B | 52.1% | 13.0% | 0.83 |

The large sensitivity appears after training on B. A perturbation can help diagnose existing damage even when the same test gave little advance warning.

**Open question.** Adding text also shifts positions. The test combines sensitivity to the added content with sensitivity to where the prompt starts.

Evidence in `study/experiments/` · prompt.py / pre_space, post_space, pre_words, post_words

## IDEA 04 · Where does uncertainty rise or fall? (p. 11)

Does the key have unusual entropy? Does uncertainty jump when we reach it or fall as we move beyond it?

**Test.** Compute entropy on the full vocabulary at each slot. Compare levels, the rise from the preceding slot and the change to the following slot. With differences we restrict both the candidate and KL search to seven eligible slots.

**Example.** At “headed,” the model was initially quite confident. After B, uncertainty rose from 0.365 to 2.646 nats and fell to 0.298 at “resolved.”

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Before B | 0.003 | 6.3e−4 | 5.3e−4 | 0.001 | 7.3e−4 | 7.1e−4 | 2.6e−5 | 8.9e−4 |
| After B | 0.262 | 0.179 | 0.008 | 0.365 | 2.646 | 0.298 | 8.0e−4 | 0.012 |

| Select highest value | Before B | After B | Slots |
| --- | --- | --- | --- |
| Entropy level | 14.6% | 71.4% | 1–8 |
| Rise from previous | 15.6% | 66.7% | 2–8 |
| Rise to next | 10.9% | 4.2% | 1–7 |
| News entropy level | 24.7% | 15.9% | 1–16 |

A rise and a fall encode different directions. Selecting the largest fall to the next word, instead of the largest rise, hit 69.8% after B in the toy task.

**Open question.** The reverse-direction check is exploratory. Entropy after B behaved differently on news. Page 19 tests your specific low-entropy prediction.

Evidence in `study/experiments/` · signals.py / temporal.csv / news/probes.csv • percentages are localization hit rates

## IDEA 05A · Which word is forgotten first? (p. 12)

Does initial perplexity or its change predict when a correct token stops being the model’s first choice?

**Test.** At every update, record the first error for each old token. Correlate scores with negative step number so positive ρ means earlier failure. Of 1,536 tokens, 382 failed at least once. Others receive step 65 in the all-token column.

**Example.** “Resolved” first failed at step 10. “Headed” failed at step 22 but ended with the largest KL. A dash in the timing row means no observed failure.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| First miss | — | — | — | 23 | 22 | 10 | — | — |
| Final KL | 0.043 | 0.026 | 6.9e−4 | 0.054 | 2.111 | 0.055 | 5.3e−5 | 9.2e−4 |

| Score | Failed ρ | All ρ | Peak hit |
| --- | --- | --- | --- |
| Initial perplexity | 0.069 | 0.122 | 14.6% |
| Initial entropy | 0.075 | 0.127 | 14.6% |
| A rehearsal PPL drop | 0.090 | 0.123 | 12.5% |
| Log-loss rise at B step 1 | 0.290 | 0.222 | 21.9% |

The first B update gave a stronger timing signal than initial perplexity among words that eventually failed. A token can recover after its first error.

**Open question.** Step 65 is a censoring convention. A single first miss cannot distinguish brief errors from permanent loss.

Evidence in `study/experiments/` · study.py / after*.npz[first] / temporal.csv • PPL = perplexity

## IDEA 05B · Does the spike survive a different cue? (p. 13)

If a key is intrinsically surprising, could we spot it even after removing the original task-specific query?

**Test.** Replace both identifiers with another fact’s pair, or remove them entirely. Keep the true earlier answer tokens. Select the word with the largest correct-token negative log probability under the altered context.

**Example.** Replace “stores rule” with “evaluate Peter.” The unrelated cue made the first word very surprising. By “headed,” the earlier answer words gave the model context.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Other cue | 17.049 | 0.287 | 0.003 | 7.7e−4 | 1.7e−4 | 3.6e−5 | 2.3e−6 | 5.0e−4 |
| No IDs | 3.96 | 0.084 | 0.041 | 5.2e−4 | 6.2e−4 | 6.6e−5 | 4.5e−6 | 4.3e−4 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| Other cue before B | 12.0% | 11.0% | 0.06 |
| No identifiers before B | 10.9% | 11.3% | 0.08 |
| Other cue after B | 12.5% | 11.2% | 0.39 |
| No identifiers after B | 15.6% | 11.5% | 0.44 |

Removing the identifiers gave little advance separation. After B, missing identifiers produced a moderate rank correlation, yet the largest spike hit only 15.6%.

**Open question.** The substitute was another learned cue. Partial semantic similarity and raw-logit changes remain untested. The score uses normalized log probabilities.

Evidence in `study/experiments/` · prompt.py / pre_rough, pre_blank, post_rough, post_blank

## IDEA 06 · Is the key the start of an easier block? (p. 14)

Do the words immediately after the key become easier to predict?

**Test.** For each eligible word subtract the next three words’ mean log loss from its own. Also count the number of downward steps. Only 122 answers had their actual peak in slots 1–5, leaving three successors.

**Example.** After B, “headed” had a log loss of 2.111. Its next three words averaged about 0.019. This made slot 5 the largest downward contrast.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Post-B NLL | 0.043 | 0.027 | 7.2e−4 | 0.054 | 2.111 | 0.056 | 5.6e−5 | 0.001 |
| Contrast | 0.016 | -0.695 | -0.74 | -0.668 | 2.092 | — | — | — |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| Contrast before B | 25.2% | 21.6% | 0.26 |
| Down steps before B | 24.5% | 21.0% | 0.11 |
| Contrast after B | 97.6% | 23.1% | 0.63 |
| Down steps after B | 43.6% | 20.5% | 0.37 |

The after-B contrast is striking, but it directly includes the damaged word. Counting only downward steps reduced the hit rate to 43.6%.

**Open question.** The eligible subset uses the eventual peak. The 97.6% result cannot be interpreted as advance prediction or as performance on all eight slots.

Evidence in `study/experiments/` · prompt.py and analyze.py / 122 eligible answers / unweighted average of three seed scores

## IDEA 07 · Does removing the key hurt more? (p. 15)

If a future key already unlocks the rest of the answer, replacing it should damage its successors more than replacing another word.

**Test.** With A learned and B still unseen, substitute a question mark for one answer word. Measure the average increase in log loss on the next three true words. Compare peak and non-peak sites among the 122 eligible answers.

**Example.** Change “usually headed resolved suspicious lect” to “usually ? resolved suspicious lect.” The last three words cost an extra 2.402 nats per word.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local cost | 2.912 | 2.198 | 2.212 | 2.19 | 2.402 | — | — | — |
| Final KL | 0.043 | 0.026 | 6.9e−4 | 0.054 | 2.111 | 0.055 | 5.3e−5 | 9.2e−4 |

| Eligible position | At peak | Elsewhere | Hit rate |
| --- | --- | --- | --- |
| Remove answer word | 2.765 | 2.744 | 17.9% |
| Change both identifiers | 0.098 | 0.151 | 18.3% |
| Local minus query cost | 2.667 | 2.593 | 18.8% |

The future peak mattered, but so did other words. The mean local cost was 2.765 versus 2.744 nats. The hit rate was below the 19.2% shuffled expectation.

**Open question.** A question mark can disrupt any continuation. This intervention tests local dependence and does not isolate a unique retrieval function.

Evidence in `study/experiments/` · prompt.py / pre_flip / analyze.py / average costs in nats per successor

## IDEA 08 · After B, does that dependency change? (p. 16)

Repeat the same substitution after interference. Is the rest of the memory now especially dependent on the damaged word?

**Test.** Keep the same candidate positions, replacement, and three successor words as in #7. Recompute the substitution cost using the model after all 64 B updates. Compare the change at the peak with other sites.

**Example.** Replacing “headed” became less harmful in this example. Word 3 now produced the largest disruption. The full sample moved differently.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Before B | 2.912 | 2.198 | 2.212 | 2.19 | 2.402 | — | — | — |
| After B | 2.428 | 1.02 | 4.276 | 3.202 | 1.066 | — | — | — |

| Eligible position | At peak | Elsewhere | Hit rate |
| --- | --- | --- | --- |
| Before B | 2.765 | 2.744 | 17.9% |
| After B | 3.397 | 3.250 | 25.3% |
| After, subtract cue cost | 2.830 | 2.607 | 25.4% |

Across seeds the peak’s excess cost grew from 0.021 to 0.148 nats. After B, local cost hit 25.3% against 20.5% shuffled. That is modest separation.

**Open question.** The model has already learned B when this signal is measured. These differences do not identify the mechanism behind the increase.

Evidence in `study/experiments/` · prompt.py / post_flip / same 122 answers as #7

## IDEA 09 · Can the answer ignore a changed query? (p. 17)

Once the key is supplied, do the next words remain stable if a different part of the prompt is corrupted?

**Test.** Change the first identifier alone or both identifiers, keeping the entire correct answer prefix through the key. Measure absolute log-loss movement over the next three positions. Magnitudes prevent positive and negative changes from canceling.

**Example.** Replace “stores” but leave “rule” and the true words through “headed.” Here the following words hardly change. Larger movements are visible earlier in the answer.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| One ID after | 3.052 | 0.743 | 0.012 | 0.155 | 1.608 | 0.048 | 2.9e−5 | 0.002 |
| Both after | 10.58 | 3.284 | 0.003 | 2.458 | 1.72 | 0.023 | 5.6e−6 | 0.009 |

| Change after the key | Mean pre | Mean post | Post median |
| --- | --- | --- | --- |
| Change one identifier | 0.019 | 0.292 | 0.159 |
| Change both identifiers | 0.100 | 0.629 | 0.298 |
| Replace the key itself | 2.770 | 3.419 | 3.356 |

Mean absolute movement was much smaller for the query than for the key. Some sensitivity to the distant cue remained, and it increased after B.

**Open question.** These pooled magnitudes use all 122 eligible cases. The signed seed averages on adjacent pages answer a different question about net harm.

Evidence in `study/experiments/` · Additional calculation from prompt*.npz / absolute movement in nats / example shows all slots

## IDEA 10 · Is the key special, or simply closer? (p. 18)

Do later words depend on a local key while remaining relatively insensitive to a more distant cue?

**Test.** Compare changing the peak with changing its immediate predecessor. Score exactly the same three future words for both interventions. The peak must be in slots 2–5. That leaves 101 answers.

**Example.** After B, replacing “usually” cost 1.320 nats on the three words after “headed.” Replacing “headed” cost 1.066. This fact goes against the average.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local cost | 2.428 | 1.02 | 4.276 | 3.202 | 1.066 | — | — | — |
| Query cost | 1.915 | 1.394 | 1.385 | 0.566 | -0.004 | — | — | — |

| Mean signed increase | Before B | After B | Cases |
| --- | --- | --- | --- |
| Replace the peak | 2.797 | 3.454 | 101 |
| Replace its predecessor | 0.617 | 1.359 | 101 |
| Replace both cue IDs¹ | 0.098 | 0.567 | 122 |

Moving the perturbation just one word earlier reduced harm substantially. The larger local effect is consistent with dependence on nearby context.

**Open question.** Distance differs even in the predecessor comparison. The result supports locality more clearly than a special causal role for the peak.

Evidence in `study/experiments/` · ¹ Cue comparison uses slots 1–5. Chart compares local and distant edits. Source: prompt*.npz

## IDEA 11 · Could the key be unusually predictable? (p. 19)

Your directional hypothesis was that a key might have lower next-token entropy. Here we explicitly test the lowest-entropy word against the highest.

**Test.** Use the entire predicted vocabulary distribution. Choose the lowest-entropy slot in each old answer. Then choose the highest as the opposite-direction control, both before and after B.

**Example.** The most certain prediction before B was “suspicious,” slot 7. The most uncertain prediction after B was “headed,” slot 5.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Before B | 0.003 | 6.3e−4 | 5.3e−4 | 0.001 | 7.3e−4 | 7.1e−4 | 2.6e−5 | 8.9e−4 |
| After B | 0.262 | 0.179 | 0.008 | 0.365 | 2.646 | 0.298 | 8.0e−4 | 0.012 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| Lowest before B | 2.6% | 12.4% | -0.27 |
| Highest before B | 14.6% | 13.1% | 0.27 |
| Lowest after B | 0.0% | 11.9% | -0.99 |
| Highest after B | 71.4% | 13.7% | 0.99 |

The proposed direction was reversed in this task. Before B, mean entropy at the eventual peak was 0.00195 nats versus 0.00150 elsewhere. The difference was tiny.

**Open question.** Most old toy predictions were extremely confident. The entropy floor makes small before-training differences difficult to interpret.

Evidence in `study/experiments/` · Additional low-entropy test from prior*.npz and after*.npz / same scores as #4, with reversed sign

## IDEA 12 · Do keys sit in crowded neighborhoods? (p. 20)

Are the hidden states used to predict a key surrounded by similar states, or do those states sit farther apart?

**Test.** Collect all 512 final-layer predictor states for the old X answers in each seed. Exclude the state itself, average cosine similarity to its eight closest neighbors, and test both high and low density.

**Example.** The state after “usually” predicts “headed.” Its mean neighbor cosine is 0.960. The most crowded state predicts “suspicious,” and the least crowded predicts “lect.”

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Crowding | 0.946 | 0.949 | 0.943 | 0.959 | 0.96 | 0.953 | 0.97 | 0.938 |
| Final KL | 0.043 | 0.026 | 6.9e−4 | 0.054 | 2.111 | 0.055 | 5.3e−5 | 9.2e−4 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| Most crowded | 8.3% | 13.5% | -0.05 |
| Least crowded | 15.6% | 12.8% | 0.05 |

Lower density did a little better. The least-crowded rule gained 2.8 points over shuffle. Peak states averaged 0.949 cosine versus 0.951 elsewhere.

**Open question.** The direction check is exploratory. Density here concerns old X prefixes only. It does not measure how many competing B prefixes fall nearby.

Evidence in `study/experiments/` · internals.py / crowd / cosine over the state immediately preceding the predicted token

## IDEA 13 · What if the model’s inputs are disturbed? (p. 21)

Do future keys react more strongly to small changes in embeddings or to substitutions of the preceding token?

**Test.** Add independent noise of length 10% of each input embedding norm, averaging four draws. Separately, replace the preceding token using another row. For slot 1 replace the colon with an exclamation mark. Rank absolute log-loss change.

**Example.** To test “headed,” change the preceding word “usually.” The noise experiment instead perturbs all earlier input vectors. The two interventions probe different kinds of sensitivity.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Noise pre | 3.8e−5 | 6.8e−6 | 1.7e−6 | 2.3e−6 | 5.0e−6 | 5.8e−6 | 1.8e−7 | 2.3e−5 |
| Noise post | 0.005 | 0.007 | 7.4e−5 | 0.009 | 0.081 | 0.009 | 1.8e−5 | 0.004 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| Noise before B | 13.0% | 13.0% | 0.26 |
| Token before B | 13.0% | 13.5% | 0.09 |
| Noise after B | 79.7% | 14.0% | 0.98 |
| Token after B | 13.0% | 12.7% | 0.12 |

The size of the effect depended on timing and perturbation. Embedding noise exposed existing damage after B. Replacing a token did much less to distinguish peaks.

**Open question.** The noise touched the whole prefix, and substitution changed only one token. Their magnitudes and locations were not matched.

Evidence in `study/experiments/` · prompt.py / noise and replace arrays / noise is resampled four times with the same initial seed

## IDEA 14 · Do keys fall at geometric branches? (p. 22)

You proposed merging prefixes by what they represent, even when their literal tokens differ. Would the key sit at a point with many possible next words?

**Test.** Pool X and B predictor states. Cluster by average-linkage cosine distance at layers 4, 8 and 12. For each cluster count distinct true continuations. Try two cuts of the tree. Rank the position with most branches highest.

**Example.** At layer 8 with the finer cut, the prefix predicting “headed” shared its cluster with 11 possible next tokens in total. The first position’s cluster had 60.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 groups | 73 | 27 | 29 | 14 | 29 | 19 | 31 | 9 |
| 128 groups | 60 | 11 | 13 | 7 | 11 | 7 | 3 | 9 |

| Representation | 64 groups | 128 groups | ρ at 128 |
| --- | --- | --- | --- |
| Layer 4 | 10.7% | 10.7% | 0.070 |
| Layer 8 | 10.9% | 13.1% | 0.097 |
| Layer 12 | 11.9% | 11.4% | -0.001 |

Hit rates ran from 10.7% to 13.1%. This implementation gave little separation across layers. The count also grows with cluster size.

**Open question.** This is a partial test. Clustering states approximates a single branch point. It never enforces the parent–child structure of your proposed geometric trie.

Evidence in `study/experiments/` · internals.py / branch{layer}_{cut} • labels 64 and 128 denote maximum cluster counts

## IDEA 15 · Do different words compete for units? (p. 23)

Your arrow points to atlas item 082. If an old and a new prefix recruit the same feed-forward units for different words, is the old word more exposed?

**Test.** At each layer, take the 64 largest feed-forward activations. Compare sets by intersection divided by union. Subtract the best same-token B match from the best different-token match. A missing same-token match scores zero.

**Example.** For “headed,” different-token overlap is 0.293 and same-token overlap is 0.094. Their difference is 0.199. The largest difference here occurs at slot 4.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Different | 0.267 | 0.376 | 0.362 | 0.422 | 0.293 | 0.267 | 0.255 | 0.255 |
| Difference | 0.048 | 0.146 | 0.209 | 0.203 | 0.199 | 0.135 | 0.161 | 0.122 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| GPT-2 contrast · layer 4 | 21.4% | 13.9% | 0.19 |
| GPT-2 contrast · layer 8 | 18.5% | 14.1% | 0.18 |
| GPT-2 contrast · layer 12 | 23.2% | 13.4% | 0.20 |
| News · last layer | 15.5% | 11.7% | 0.22 |

The last-layer contrast gained 9.7 points over shuffle on GPT-2 and 3.8 on news. On news, raw different-token overlap hit 16.3% against its own higher 13.1% baseline.

**Open question.** Overlap can reflect shared words or frequency. The experiment did not manipulate individual units to establish their role in forgetting.

Evidence in `study/experiments/` · internals.py / analyze.py / news/validate.py • pre-B states and known B labels

## IDEA 16 · Can examples preview weight updates? (p. 24)

If the model sees B in its prompt without training, does the resulting KL predict how B will change the model after training? Do attention patterns shift too?

**Test.** Prepend two B demonstrations and compare the frozen model’s distributions with its original predictions. Repeat with swapped B answers and with old examples. On GPT-2 also measure changes in attention over the original context.

**Example.** Two new examples moved the first word most. The real update affected “headed” most. The second row measures attention change after renormalizing over old positions.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Preview KL | 5.383 | 0.238 | 3.731 | 3.938 | 1.61 | 0.18 | 9.9e−5 | 0.003 |
| Attention | 0.497 | 0.503 | 0.557 | 0.511 | 0.551 | 0.492 | 0.527 | 0.478 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| GPT-2 · B examples | 13.5% | 12.7% | 0.06 |
| GPT-2 · attention pattern | 16.1% | 12.4% | 0.08 |
| News · B examples | 20.8% | 10.3% | 0.62 |
| News · swapped answers | 20.8% | 10.3% | 0.62 |

News rank correlation reached 0.62. Swapped demonstrations also reached 0.62 and matched the hit rate. Old examples alone hit 19.0%. Attention including mass on the added examples hit 11.5% on GPT-2.

**Open question.** This probes prompt sensitivity. The swapped control makes it difficult to attribute the news correlation to learning the correct B associations.

Evidence in `study/experiments/` · internals.py / news/validate.py • attention change uses total variation, averaged over heads and layers

## IDEA 17 · Can one attention head hold the key? (p. 25)

Your second arrow on this page points to atlas item 088. Is one attention head unusually important for the token that later suffers most?

**Test.** Before B, zero the output of one attention head at a time, just before the output projection. For each correct word, record the largest probability drop over all 144 heads. Compare it with the average drop on GPT-2.

**Example.** For “headed,” muting the most influential head lowered the probability of the correct token by 30.6 percentage points. No other word in this example lost as much.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prob. drop | 0.002 | 0.017 | 7.0e−4 | 0.003 | 0.306 | 0.004 | 0.006 | 0.042 |
| Final KL | 0.043 | 0.026 | 6.9e−4 | 0.054 | 2.111 | 0.055 | 5.3e−5 | 9.2e−4 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| GPT-2 · largest drop | 20.3% | 12.3% | 0.20 |
| GPT-2 · average drop | 19.3% | 12.5% | 0.23 |
| News · largest drop | 6.2% | 6.6% | 0.22 |

On GPT-2 the peak’s mean maximum drop was 14.5 points versus 9.2 elsewhere. On news the values were 33.2 and 32.9 points. The strong toy distinction did not carry over.

**Open question.** The most influential head may differ for every token. A probability change under ablation does not show that training on B altered that head.

Evidence in `study/experiments/` · internals.py and news/validate.py • 12 layers × 12 heads / GPT-2 and Pythia-160M

## IDEA 18 · Does a different tokenization reveal it? (p. 26)

For a pretrained language model, is a future key unusually sensitive to a different tokenization of exactly the same text?

**Test.** Keep the preceding context fixed. Split a single GPT-2 answer token into two legal vocabulary pieces using the last valid cut. Verify identical decoded text. Rank the absolute change in total word log probability.

**Example.** The token “ headed” can be written as “ head” followed by “ed.” Its change was 43.51 nats. “suspicious” moved more, at 51.20 nats.

| Score | unclear | usual | losing | usually | headed | resolved | suspicious | lect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Split cost | 41.11 | 40.152 | 39.729 | 34.825 | 43.509 | 49.598 | 51.196 | 41.719 |
| Final KL | 0.043 | 0.026 | 6.9e−4 | 0.054 | 2.111 | 0.055 | 5.3e−5 | 9.2e−4 |

| Scoring rule | Hit rate | Shuffle | Rank ρ |
| --- | --- | --- | --- |
| Most sensitive | 9.9% | 12.6% | -0.05 |
| Least sensitive | 14.6% | 12.7% | 0.05 |

The response to the split was large for nearly every token. Mean absolute change was 39.972 nats at the peak and 39.986 elsewhere. A large intervention effect did not distinguish key words.

**Open question.** Only one alternative split per token was tested on pretrained GPT-2 after A. Natural tokenizer variation and alternative splits on news remain untested.

Evidence in `study/experiments/` · internals.py / alt() • sum of log probabilities across two pieces, compared with canonical token
