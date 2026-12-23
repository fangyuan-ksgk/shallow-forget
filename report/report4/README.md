# Report 4 · Does a loss key transfer across datasets?

**Overnight run in progress, Singapore time, 23–24 December 2026.** [Locked protocol](PROTOCOL.md) · [Discovery data](data/discovery.csv) · [Sampling checks](data/coverage.json) · [Report 3](../report3/)

An earlier result motivates this test. On the 384 old items in Report 3, independently supervising the first incorrect greedy token instead of the maximum-KL token improved accuracy by 9.99 percentage points on the same 14 other tokens. When a sequence was already correct, the error rule defaulted to slot 1. When both methods chose the same token, the difference was zero. This is an exploratory comparison after B. It cannot predict a key before B.

We are testing this result on disjoint CNN/DailyMail articles, XSum, DialogSum and arXiv. Pythia-160M is the primary model and Pythia-70M is the size replication. The primary experiment uses eight disjoint data draws and 32 B updates. Every article contributes all 16 single-token interventions. The data and models are local. No results from unfinished cohorts are included here.
