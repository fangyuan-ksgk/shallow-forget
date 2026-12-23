# How to use this package

Open Shallow-Forget-Idea-by-Idea.pdf first. Page 2 is a clickable index. Pages 3–4 define the setup and worked example. Pages 5–26 follow the annotations in order. Pages 27–30 cover the extensions and interpretation. The original 14-page edition is included for comparison. The text-only companion outside the archive combines the guide, report text, selected results and complete Python sources. The ZIP adds full result tables, saved arrays and logs. The original user annotations are transcribed in ANNOTATIONS.md. The older 100-item atlas is outside this study.

## Offline verification

Run these in the extracted folder. Use a Python 3.12 environment. The simple audit only needs NumPy. No analysis step needs a GPU, internet after dependency installation, or access to the original training machine.

    python -m pip install numpy
    python audit.py
    python -m pip install -r requirements-analysis.txt
    python replay.py
    python replay.py --pdf

Each replay creates a fresh replay-* directory. Tabular analyses regenerate 11 CSVs from the retained observations, then compare against the originals. The per-arm repair measurements themselves are raw CSV inputs. The PDF option needs the DejaVu font files under /usr/share/fonts/truetype/dejavu/ (Linux fonts-dejavu-core). The report is a curated snapshot. Much of its prose and several displayed percentages are hardcoded. Use the raw tables for any new analysis. The replay wrapper substitutes the ID-only manifest for the one ID check, disables a lookup for legacy Qwen files, and redirects the contact sheet. The original scripts stay intact.

## Optional GPU training

The training wrapper creates a new train-* folder, compiles copies of the original scripts and redirects project-specific input paths and temporary checkpoints. It runs sequentially. A dry run checks the invocation order, without downloading or training. Original research ran on one RTX 4090 with CUDA, BF16, fused AdamW, model.eval() during updates, gradients enabled and dropout disabled. Versions are a record of that environment. Install a compatible PyTorch CUDA build for your hardware, then the remaining training requirements. Cross-machine equivalence is not guaranteed.

    python train.py both --dry-run
    python train.py news
    python train.py toy --gpt2 /path/to/gpt2 --fineweb /path/to/fineweb_train_000001.bin
    python train.py both --gpt2 /path/to/gpt2 --fineweb /path/to/fineweb_train_000001.bin

News downloads Pythia and two parquet shards and rebuilds pool.json. To reuse local assets pass --assets /path/to/news/ with a pythia/ model directory and the two parquet shards. INPUTS.txt records original hashes including the re-created pool. The wrapper pins the news dataset and model revisions and checks hashes. The exact original GPT-2 folder and custom FineWeb shard are external prerequisites for the toy wrapper. The latter is a GPT-2-tokenized uint16 file with a 1,024-byte header, needed only for the continued-pretraining comparison in retention.py. Pretrained weights, intermediate checkpoints, full news articles, tokenized news inputs and the FineWeb shard are excluded. The old GPU scripts in experiments/ are archival and use local paths. Use train.py instead. Never substitute article_ids.json as training examples. The new training wrapper was dry-run tested, not trained end to end as part of the export.

## Files and conventions

- Toy pipeline in experiments/. core.py builds the two-route data and old models. study.py measures B learning. paths.py runs the unrelated-identifier control. depth.py, shift.py, single.py manipulate conflict position. retention.py covers repair and FineWeb. early.py, prompt.py, internals.py run the annotation probes. File suffixes 41–43 denote seeds.
- Toy arrays prior*, after*, control*, depth*, shift*, single* use x or a for the first old route, y for the alternate, b for new data. a64_kl is the 64 by 8 old KL after step 64. first is the first incorrect step, 65 means never and 0 indicates initially wrong. Arrays are zero-based. divergence.csv uses one-based answer positions. In it pos is manipulated conflict, pred is B surprise, peak is observed old KL maximum, and mass is the fraction of old KL at pos.
- paths.csv contains paired recovery. concentration.csv includes historical Qwen rows named out and out_lr2p6e-6 for provenance only. Their original files are unavailable in this bundle. Use SFT and CPT for this report. prior_results.csv uses B-side predictors. temporal.csv includes both early and late predictors, with order measured against negative first failure step. probes.csv reports hit rates, expected shuffle, rank correlation and means at peak/other positions. Restricted-window probes use different eligible rows. Distinguish pre_ from post_.
- experiments/news/ holds Pythia data. n41r0.npz means seed 41 forward. r1 reverses order. a,b are trained A,B and v,w are validation A,B. Step -1 means pretrained, 0 after A, then 1,8,32,80 B updates. _ok is correct token, _topic is correct class, _kl is vocabulary KL, _nll and _entropy use natural logs. For example, a0_ok.all(1) is the mastery filter on a80_kl. Each run has 64 old training rows and 32 old validation rows. checkn*.npz are the replayed probes. pilot/ is excluded from reported results.
- news/results.csv contains per-run evaluation. items.csv has one old article per run and row index. news/localization.csv has the prospective score comparisons by subset. Within each run the expected shuffled hit is the dot product of marginal position frequencies. To pool the exact subset weight by n, excluding empty runs. For rank correlations, distinguish the mean of within-run correlations from a pooled statistic. news/combined.csv concatenates raw repair.csv, prospective.csv and compute.csv. Filter group=a, part=held, metric=token for the main comparison. Do not sum duplicated base measurements. full_compute denotes same batches, more labels. actual compute time was not measured.
- In the earlier 14-page edition, report pages 1–8 cover findings and controls, page 9 shows individual examples, pages 10–12 map annotation IDs to experiments, page 13 covers toy repair and page 14 describes methods. The initial GPT-2 setup extends the user's idea. The old Claude/Qwen benchmark is a separate project history. Use the report's definitions when comparing.
- General caution. Original toy X and Y labels were sampled with replacement. “Fresh” does not guarantee every suffix token differs from A. Single-edit guarantees exactly one changed answer token. Diagnostic peaks are computed on forced prefixes. They are not validated causal repair keys.
