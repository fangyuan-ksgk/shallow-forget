"""Convert the fixed 2026-12-23 report layout into an agent-readable notebook."""
from pathlib import Path
import pymupdf

root = Path(__file__).resolve().parents[1]
pdf = pymupdf.open(root / 'study/Shallow-Forget-Idea-by-Idea.pdf')
out = root / 'reports/2026-12-23/IDEAS.md'
assert len(pdf) == 30
parts = ["""# Shallow Forget · 22 questions in annotation order

[Progress and review questions](README.md) · [Original notes](../../study/ANNOTATIONS.md) · [Illustrated report](../../study/Shallow-Forget-Idea-by-Idea.pdf) · [Data and code](../../study/experiments/)

These are the 18 numbered ideas, two extra uses of numbers 3 and 5, and two opening proposals. Every section gives the page in the PDF. The test of a geometric trie is partial. We retain the negative results.

## Reading the experiment

**A** is the old training set. **B** is the new one. Compute next-token KL from the old model to the updated one on the same ground-truth old prefix. A *loss key* is the slot with the largest KL. Its share is that maximum divided by the sum over the answer. This is a measurement on a fixed path. A *repair key* would be the slot whose supervision best restores memory. One does not imply the other.

**GPT-2.** Three seeds, 64 synthetic facts each. Each has two identifiers X and Y and the same eight-word answer. B shares X’s first identifier token. The worked example is seed 41, zero-based item 2. X is `Code stores rule:`, Y is `Code provision agric:` and B is `Code stores includes:`. X and Y both lead to `unclear usual losing usually headed resolved suspicious lect`. B leads to `several usual several Syrian Houston node opin define`. Slot 5, **headed**, has the highest final loss. Slot 6 first failed earlier. Y still works. The tables show slots 1–8 in order.

**Pythia-160M.** Two orders per seed, each with 64 old and 64 new training examples. Sport and politics versus health and crime, with keyword-derived labels. The model predicts either the topic or 16 highlight tokens given 64 tokens of the article. News hit rates generally cover all 384 old article–run observations. Only 128 were initially exact. See [the review brief](README.md) for the subset and budget controls.

**Hit** is the fraction of selected slots matching the loss peak. Ties split credit. **Shuffle** is expected hit rate after breaking item correspondence within a run while retaining position frequencies. **Rank ρ** is Spearman correlation across tokens, averaged over runs. A dash marks missing or ineligible slots. Examples illustrate one item, while comparisons use the stated sample. Sign and timing matter. Pre-B scores can be computed without updated weights, although these analyses are exploratory.
"""]

def table(rows):
    assert all(len(r) == len(rows[0]) for r in rows), rows
    lines = ['| ' + ' | '.join(r) + ' |' for r in rows]
    lines.insert(1, '| ' + ' | '.join(['---'] * len(rows[0])) + ' |')
    return '\n'.join(lines)

for n in range(5, 27):
    blocks = [(round(b[1]), b[4].strip()) for b in pdf[n-1].get_text('blocks')]
    def extract(lo, hi):
        return ' '.join(' '.join(s.split()) for y,s in blocks if lo <= y < hi)
    num = extract(20,40).split('/')[1].strip()
    parts += [f'## {num} · {extract(65,95)} (p. {n})', extract(100,150)]
    if n == 6:
        parts.append("""Compare X and Y recall after B shares one X identifier token or neither. With overlap, both routes worked in 56 cases, only X in 33, only Y in 41, and neither in 62. The worked example lost X but retained Y.

| B cue | X exact | Y exact | Y advantage |
| --- | --- | --- | --- |
| Overlapping | 46.4% | 50.5% | 4.17 points |
| Unrelated | 50.0% | 51.6% | 1.56 points |

The additional 2.60 points are small. Cue dependence is compatible with two separately stored answers. [Paired results](../../study/experiments/paths.csv)""")
        continue
    if n == 7:
        parts.append("""Mean largest-token shares were 62.8% after synthetic B and 50.7% after a separate FineWeb continuation on GPT-2. The two training budgets differ. On Pythia news the share was 32.6% overall and 43.8% among initially memorized items. Flat profiles give 12.5% for eight slots or 6.25% for sixteen. Any unequal profile exceeds its flat reference by construction. Equal-label peak repair recovered 68/96 held-out old toy answers versus 66/96 with full replay. [Repair records](../../study/experiments/repair.csv)""")
        continue
    parts.extend(['**Test.** '+extract(180,252), '**Example.** '+extract(289,340)])
    example=[s.splitlines() for y,s in blocks if 342<=y<=410]
    example[0].insert(0,'Score')
    assert len(example)==3 and len(example[0])==9
    data=[s.splitlines() for y,s in blocks if 480<y<620]
    assert 3<=len(data)<=5
    parts.extend([table(example), table(data), extract(625,705),
                  '**Open question.** '+extract(738,785), 'Evidence in `study/experiments/` · '+extract(786,800)])
out.write_text('\n\n'.join(parts)+'\n')
