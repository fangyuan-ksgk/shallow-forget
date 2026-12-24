"""Render the rank-share brief and the two standalone figures."""

import re
from pathlib import Path
import numpy as np, pandas as pd, pymupdf
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

D = Path(__file__).resolve().parent
t = pd.read_csv(D / "ranks.csv")


def get(mode="class", group="all", src=None):
    if not src:
        src = "cnn" if mode == "class" else "all"
    step = 80 if mode == "class" else 32
    v = t.query(
        "task==@mode and model=='160M' and steps==@step and source==@src and group==@group"
    ).sort_values("rank")
    assert len(v) == 16
    return v.reset_index(drop=True)


for f, path in [
    ("Z", "droid/DroidSansFallbackFull"),
    ("R", "dejavu/DejaVuSans"),
    ("B", "dejavu/DejaVuSans-Bold"),
]:
    fm.registerFont(TTFont(f, "/usr/share/fonts/truetype/" + path + ".ttf"))
W, H = 990, 708
file = D / "Shallow-Forget-KL-Top3.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 07 | KL 最高的三个位置合计占多少？")
ink = "102D43"
slate = "475D70"
grey = "E0E8ED"
blue = "17598D"
green = "007868"
amber = "FAC46B"
light = "F1F6F8"
white = "FFFFFF"


def box(x, y, w, h, c):
    p.setFillColor(HexColor("#" + c))
    p.rect(x, H - y - h, w, h, fill=1, stroke=0)


def line(x, y, u, v, c=grey, w=1):
    p.setStrokeColor(HexColor("#" + c))
    p.setLineWidth(w)
    p.line(x, H - y, u, H - v)


def txt(x, y, s, sz=12, c=ink, b=False, a="l"):
    spans = [
        ("B" if b else "R", z) if z[0] in "·—" or z[0].isascii() else ("Z", z)
        for z in re.findall(r"[\x00-\x7f·—]+|[^\x00-\x7f·—]+", str(s))
    ]
    width = sum(fm.stringWidth(z, f, sz) for f, z in spans)
    x -= {"l": 0, "r": 1, "c": 0.5}[a] * width
    assert x >= 0 and x + width <= W, (x, width, s)
    p.setFillColor(HexColor("#" + c))
    for f, z in spans:
        p.setFont(f, sz)
        p.drawString(x, H - y, z)
        x += fm.stringWidth(z, f, sz)


def head(n, title, sub):
    box(0, 0, W, 6, green)
    txt(35, 34, "SHALLOW FORGET     /     07      +      KL CONCENTRATION", 11, green, True)
    txt(955, 34, "PYTHIA-160M     /     24 DEC 2026", 11, slate, True, "r")
    txt(35, 77, title, 27, ink, True)
    txt(35, 107, sub, 13.3, slate)
    line(35, 673, 955, 673)
    txt(
        35,
        694,
        (
            "各位置按 KL 从高到低排序    /    每条摘要 16 个目标词元    /    汇总前先逐条归一化"
            if n != 3
            else "Report 6    /    384 条摘要观测    /    各项指标保留原单位"
        ),
        11,
        slate,
    )
    txt(955, 694, f"0{n}   /   03", 11, green, True, "r")


def key(x, y, col, n):
    box(x, y - 11, 14, 11, col)
    txt(x + 21, y, n, 12, slate)


def notes(y, a, b):
    box(35, y, 920, 62, light)
    box(35, y, 4, 62, green)
    txt(50, y + 24, a, 13.5, ink, True)
    txt(50, y + 47, b, 12, slate)


def stack(x, y, w, h, v, n=4, sz=12):
    shares = [*v.share[:3], 1 - v.cumulative[2]]
    for val, c in zip(shares[:n], [blue, green, amber, grey]):
        box(x, y, w * val, h, c)
        txt(
            x + w * val / 2,
            y + h / 2 + 4.5,
            f"{val:.2%}",
            sz,
            white if c in [blue, green] else ink,
            True,
            "c",
        )
        x += w * val


def legend(y):
    for x, c, name in zip(
        [504, 608, 712, 818], [blue, green, amber, grey], ["第 1 名", "第 2 名", "第 3 名", "其余 13 位"]
    ):
        key(x, y, c, name)


a = get()
b = get("summary")
lost = get("class", "lost")
other = get("summary", "lost")
head(
    1,
    "原始新闻实验中，三个位置合计占 KL 的三分之二",
    "CNN/DailyMail 类别增量实验，384 条摘要观测。每条先按 KL 从大到小排序。第 1 名可以出现在摘要的任意位置。",
)
txt(35, 149, "每增加一个位置，能覆盖多少 KL？", 16, ink, True)
legend(149)
for i in range(3):
    y = 174 + 53 * i
    txt(36, y + 23, f"Top {i+1}", 15, ink, True)
    box(108, y, 744, 35, light)
    stack(108, y, 744, 35, a, i + 1, 13)
    txt(953, y + 24, f"{a.cumulative[i]:.2%}", 17, ink, True, "r")
for tick in range(0, 101, 20):
    txt(108 + 7.44 * tick, 340, f"{tick}%", 11, slate, False, "c")
txt(35, 373, "举例", 13, green, True)
txt(
    86,
    373,
    "第 41 组正序样本 0，排名前三的是第 6、1、7 位，分别占 38.29%、17.86%、15.81%，合计 71.95%。",
    13,
    slate,
)
line(35, 392, 955, 392)
txt(35, 422, "只看原本全对、后来答错的摘要，KL 更集中", 16, ink, True)
txt(953, 422, "前三名合计", 12, slate, False, "r")
for j, (label, v) in enumerate(
    [
        ("新闻类别增量 · 全部", a),
        ("新闻类别增量 · 遗忘", lost),
        ("四来源摘要 · 全部", b),
        ("四来源摘要 · 遗忘", other),
    ]
):
    y = 439 + j * 39
    txt(35, y + 19, label, 13, ink)
    txt(242, y + 19, f"n = {v.n[0]:,}", 11, slate, False, "r")
    stack(258, y, 604, 28, v, 4, 11)
    txt(953, y + 20, f"{v.cumulative[2]:.2%}", 14, green, True, "r")
notes(
    599,
    "新闻实验中，301/384 条的前三名合计至少占一半。只看遗忘样本，达到这一比例的有 123/125 条。",
    "两项实验的训练目标和步数不同。占比反映正确前缀下的分布变化，不能直接当作修复这三个位置可挽回的记忆比例。",
)
p.showPage()
head(
    2,
    "前三名的占比在不同摘要之间相差多大？",
    "每行横线表示中间 50% 的摘要，圆点是中位数。右侧列出逐条等权平均和前三名合计至少占一半的样本比例。",
)
txt(35, 148, "实验与样本", 13, slate)
txt(246, 148, "观测数", 12, slate, False, "r")
txt(825, 148, "均值", 13, slate, False, "r")
txt(952, 148, "至少一半", 13, slate, False, "r")
for k in range(0, 101, 20):
    x = 268 + k * 4.68
    line(x, 166, x, 415)
    txt(x, 148, str(k) + "%", 11, slate, False, "c")
for i, (label, v) in enumerate(
    [
        ("新闻类别增量 · 全部", a),
        ("新闻类别增量 · 遗忘", lost),
        ("四来源摘要 · 全部", b),
        ("四来源摘要 · 遗忘", other),
    ]
    + [
        (n, get("summary", src=s))
        for n, s in zip(
            ["CNN/DailyMail", "XSum", "DialogSum", "arXiv"], ["cnn", "xsum", "dialog", "arxiv"]
        )
    ]
):
    y = 177 + i * 31 + (10 if i >= 4 else 0)
    r = v.iloc[2]
    c = green if i in (1, 3) else blue
    txt(35 if i < 4 else 52, y + 4, label, 12.5, c, i >= 4)
    txt(246, y + 4, f"{r.n:,}", 12, slate, False, "r")
    x1, x2, mid = [268 + 468 * v for v in (r.q25, r.q75, r["median"])]
    line(x1, y, x2, y, c, 4)
    p.setFillColor(HexColor("#" + c))
    p.circle(mid, H - y, 5.2, stroke=0, fill=1)
    txt(x1 - 8, y + 4, f"{r.q25:.1%}", 11, slate, False, "r")
    txt(x2 + 8, y + 4, f"{r.q75:.1%}", 11, slate)
    txt(825, y + 4, f"{r.cumulative:.2%}", 13, c, True, "r")
    txt(952, y + 4, f"{r.at_least_half/r.n:.1%}", 13, ink, False, "r")
line(35, 432, 955, 432)
txt(35, 459, "计算时，给每条摘要相同的权重", 16, ink, True)
for i, s in enumerate(
    [
        "每条摘要在相同的正确前缀下，对学完 A 和再学 B 后的全词表分布计算 KL。将最大的 k 个 KL 相加，除以这条摘要的 16 位 KL 总和。",
        "若先跨摘要加总，再相除，KL 总量大的样本权重更高。按此口径，前三名在新闻实验中占 55.30%，在四来源实验中占 54.88%。",
        "新闻实验先后学习两组主题，A 训练 160 步、B 训练 80 步。3 个种子各跑两种顺序，按种子合并后前三名占比在 64.07% 至 69.56% 之间。",
        "四来源实验只训练摘要，A 训练 160 步、同来源 B 训练 32 步。按 8 个种子整组重抽，前三名平均占比的 95% 区间为 56.08% 至 61.93%。",
    ]
):
    txt(35, 488 + i * 26, s, 12.5, slate)
notes(
    599,
    "注意样本选择。新闻实验原本全对的 128 条里有 125 条后来答错，四来源实验则有 475/488 条。",
    "两项实验中，原本答对且保留的样本都很少。仅凭遗忘子集的占比更高，无法判断 KL 集中能否区分遗忘与保留。",
)
p.showPage()
head(
    3,
    "附录    /    CNN/DailyMail 类别增量实验的 22 项结果",
    "保留 Report 6 原表。这里的 Top-1 指各方法命中 KL 最大位置的频率。前两页衡量该位置在 KL 总量中所占的比例。",
)
import csv

with (D.parent / "report6/results.csv").open() as f:
    rows = list(csv.reader(f))[1:]
assert len(rows) == 22
box(35, 126, 920, 26, green)
for i, row in enumerate(
    [["想法与指标", "1. 可预测性 Top-1", "2. Key 词元均值", "3. 非 Key 词元均值"]] + rows
):
    y = 144 + i * 21
    if i and i % 2 == 0:
        box(35, y - 15, 920, 21, light)
    for j, (x, val) in enumerate(zip([44, 662, 801, 944], row)):
        txt(x, y, val, 11.6, white if not i else blue if j == 1 else ink, i == 0, "r" if j else "l")
txt(
    35,
    638,
    "每项按合格位置计算均值，N/A 只表示不适用预测。3A 和 11 已看过 B 的一步更新，A-only 只用旧模型与旧任务数据。",
    12,
    slate,
)
txt(
    35,
    658,
    "第 20 项在独立修复一个位置后，计算其余 15 位的准确率增益。表中两组均值分别对应 5.50 和 1.38 个百分点。",
    12,
    slate,
)
p.showPage()
p.save()
with pymupdf.open(file) as doc:
    for i, k in enumerate(["top3", "spread"]):
        doc[i].get_pixmap(matrix=pymupdf.Matrix(2, 2)).save(D / (k + ".png"))
