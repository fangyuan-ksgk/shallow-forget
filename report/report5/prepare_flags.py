"""Optional. Rebuild anonymized prefix features from Report 4 inputs and its tokenizer."""

from pathlib import Path
from collections import Counter
import csv, hashlib, sys
import numpy as np
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
sets = np.load(sys.argv[1])
tok = Tokenizer.from_file(sys.argv[2])
manifest = list(csv.DictReader((root.parent / "report4/data/manifest.csv").open()))
rows = []
tags = {tuple(tok.encode(f" #Person{i}#").ids) for i in [1, 2, 3]}
assert all(len(z) == 4 for z in tags)
for domain in ("cnn", "xsum", "dialog", "arxiv"):
    for seed in range(101, 109):
        z = sets[f"{domain}{seed}_A"]
        g = [
            row
            for row in manifest
            if row["corpus"] == domain and int(row["seed"]) == seed and row["split"] == "A"
        ]
        assert z.shape == (64, 80) and len(g) == 64
        y = z[:, 64:]
        freq = Counter(y[:, 0])
        for i, x in enumerate(y):
            assert (
                int(g[i]["item"]) == i
                and hashlib.sha256(z[i].astype("<i4").tobytes()).hexdigest() == g[i]["tokens_sha256"]
            )
            unique = next(j for j in range(1, 17) if (y[:, :j] == x[:j]).all(1).sum() == 1)
            rows.append(
                [domain, seed, i, freq[x[0]], unique, int(domain == "dialog" and tuple(x[:4]) in tags)]
            )
with (root / "prefix_flags.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["source", "seed", "item", "first_token_count", "unique_at", "speaker_tag"])
    w.writerows(rows)
