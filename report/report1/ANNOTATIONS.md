# Original user annotations by atlas page

Only typed annotations are transcribed. Freehand arrows and highlights are omitted. The report labels repeated idea numbers by topic.

## Page 5

In a new dataset, what we are interested is model’s prior belief. When model strongly expect sth else on a specific position compared to the new dataset’s continuation, perhaps that position is the key?

Interesting hypothesis, but to prove this, we need a synthetic dataset where each content has two “path” (e.g. xxxx content, yyyy content) and we need to train on xxzz another content to see if aa yyyy content is still retained?

If memory loss is un-evenly distributed, we’ve validated the existence of key loss already, and this works on ANY (!) forgetting scenario, post train, continuous pretrain, you name it. If we show that fixing the key gives much higher retention efficiency than other tricks, all the better.

Did not understand, what does this mean?

## Page 6

Idea #2. We can try “representation similarity” as a proxy for predicted logit similarity

## Page 7

Idea #3. A key token might be (a) high perplexity before training AND (b) have big drop in perplexity after one-step training, since key loss is a type of shallow forgetting, and that often occur very early on.

This is honestly different from my definition of “key loss” (one need to memorize the key, fast)

## Page 8

Idea #3. “robustness to prompt conditioning” For instance, if we put a random prompt to the query (e.g. whitespace, or other irrelevant word), I wonder what property the key token exhibit that differs from the other tokens?

Idea #4. A basic metric is entropy (of logit prediction), how does key token differ from other token before / after training on new dataset. How does entropy gradient (from prev token or towards next token) differ between key token and other?

Idea #5. not directly related, but I wonder if there is correlation between perplexity, delta perplexity and order of “forgetting” (e.g. move out of argmax choice as training proceeds) and other terms proposed

## Page 9

Idea #5. Interesting, the “key” word might in general admit high perplexity spike regardless of context, so we can remove the task-specific query and just put some rough, similar stuff as prompt to measure its logit’s change.

## Page 10

Idea #6. Check whether key token tends to be the start of block that has dropping perplexity

Idea #7. Check whether ablating key token (versus ablating other token) lead to heavier spike in perplexity of future 3 tokens.

## Page 11

There are heavy “local” dependency from content to key and weak “skip” dependency between content to query.

Idea #8. Similar to idea #7 but test on model after trained on B, and validate above claim.

Idea #9. Those memory after key, are they stable against prompt perturbation on non-key position?

Idea #10. Token appears after key token might have major “local dependency” on the key token (e.g. with the key ablated, it’d spike heavily in perplexity) whilst being rather immune to perturbation on non-key token in its prompt (low “global dependency”).

## Page 12

Idea #11. the next token prediction logit entropy for key token might be smaller

## Page 15

Idea #12. Does key’s representation (or rather the penultimate token’s representation which is used to predict key token) reside in a more crowded place or a less crowded place compared to other tokens?

Idea #13. Is key token less robust to perturbation (input embedding, token level perturbation e.g. replace with other token) than non-key token or vice versa?

## Page 18

Idea #14. I believe in prefix trie but not in token space, but in geometric space, similar representation should collapse prefixes into one, check if key token reside more often on branching node

## Page 21

Idea #15. I like this idea, but not sure how to test it exactly. Can you help figure it out and see if this help differentiates key token from other tokens?

## Page 22

Idea #16. Interesting, use ICL to approximate forgetting from learning. Let’s see if ICL based KL divergence has any correlation with actual forgetting after training on B, this might be very promising. Besides KL divergence, attention pattern change should also be considered.

Idea #17. worth testing, whether this differentiate key token from other tokens

## Page 23

This is not relevant unless we use pre-trained LLM.

Idea #18. On a pre-trained LLM, it might be useful to check if key token behave differently under different tokenization, compared to other token etc.
