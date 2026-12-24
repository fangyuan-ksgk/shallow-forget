"""Render the Chinese KL position brief from the published Report 5 tables."""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pymupdf

D = Path(__file__).resolve().parent
for f, name in [
    ("Z", "droid/DroidSansFallbackFull"),
    ("R", "dejavu/DejaVuSans"),
    ("B", "dejavu/DejaVuSans-Bold"),
]:
    fm.registerFont(TTFont(f, "/usr/share/fonts/truetype/" + name + ".ttf"))


def read(n):
    return pd.read_csv(D / n)


pos = read("positions.csv")
pairs = read("paired.csv").query("source=='all' & group=='all' & metric=='p1'")
direction = read("direction.csv")
peaks = read("peaks.csv.gz").query("model=='160M' & step==32 & branch=='own'")
lost = peaks[peaks.lost]
names = ["CNN/DM", "XSum", "DialogSum", "arXiv"]
sources = ["cnn", "xsum", "dialog", "arxiv"]


def vector(group="B1", s="all", m="160M", t=32):
    v = (
        pos.query("model==@m & step==@t & source==@s & cohort==@group")
        .sort_values("position")
        .rate.to_numpy()
    )
    assert len(v) == 16 and np.isclose(v.sum(), 1)
    return v * 100


def hist(x):
    return np.bincount(x, minlength=17)[1:] * 100 / len(x)


W, H = 980, 700
file = D / "Shallow-Forget-KL-Positions.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 05 | KL 峰值在摘要中的位置")
p.setAuthor("Shallow Forget")
ink = "#122F44"
muted = "#475F70"
line = "#D9E4EA"
blue = "#226DA7"
orange = "#C95417"
green = "#007970"
white = "#FFFFFF"
pale = "#F1F6F9"


def box(x, y, w, h, c, stroke=None, sw=1):
    p.setFillColor(HexColor(c))
    p.setLineWidth(sw)
    if stroke:
        p.setStrokeColor(HexColor(stroke))
    p.rect(x, H - y - h, w, h, fill=1, stroke=int(bool(stroke)))


def rule(x, y, x2, y2, c=line, w=1, dash=()):
    p.setLineWidth(w)
    p.setStrokeColor(HexColor(c))
    p.setDash(list(dash))
    p.line(x, H - y, x2, H - y2)
    p.setDash([])


def txt(x, y, s, size=13, c=ink, b=False, a="l"):
    spans = [
        ("B" if b else "R", v) if v.isascii() else ("Z", v)
        for v in re.findall(r"[\x00-\x7f]+|[^\x00-\x7f]+", str(s))
    ]
    width = sum(fm.stringWidth(v, f, size) for f, v in spans)
    x -= {"l": 0, "c": 0.5, "r": 1}[a] * width
    assert x >= 0 and x + width <= W, (x, width, s)
    p.setFillColor(HexColor(c))
    for f, v in spans:
        p.setFont(f, size)
        p.drawString(x, H - y, v)
        x += fm.stringWidth(v, f, size)


def mix(q, c="#12517C", low="#F0F6FA"):
    q = max(0, min(1, q))
    return "#" + "".join(
        "%02x" % round(int(low[i : i + 2], 16) * (1 - q) + int(c[i : i + 2], 16) * q) for i in (1, 3, 5)
    )


def page(n, subject, title, subtitle):
    box(0, 0, W, H, white)
    box(0, 0, W, 6, green)
    txt(40, 33, "SHALLOW FORGET    /    05     +     " + subject, 11, green, True)
    txt(940, 33, "PYTHIA     /     24 DEC 2026", 11, muted, True, "r")
    txt(40, 78, title, 28, ink, True)
    txt(40, 108, subtitle, 14, muted)
    rule(40, 662, 940, 662)
    txt(
        40,
        683,
        "KL 峰值位置     /     Report 4 逐样本测量复核     ·     16 个目标 token     ·     8 组配对抽样",
        11,
        muted,
    )
    txt(940, 683, f"{n:02d}   /   05", 11, green, True, "r")


def legend(x, y, c, label):
    box(x, y - 10, 13, 10, c)
    txt(x + 19, y, label, 12, muted)


def bars(y, h, left, right, ma, step, labels, ref=True):
    x0 = 95
    dx = 52
    legend(660, y - 18, blue, labels[0])
    legend(805, y - 18, orange, labels[1])
    for tick in range(0, ma + 1, step):
        top = y + h - tick / ma * h
        rule(x0, top, x0 + 16 * dx, top)
        txt(84, top + 4, str(tick) + "%", 11, muted, False, "r")
    for i, (v, w) in enumerate(zip(left, right)):
        x = x0 + dx * (i + 0.5)
        for k, (u, c) in enumerate([(v, blue), (w, orange)]):
            xx = x - 17 + 18 * k
            ht = h * u / ma
            box(xx, y + h - ht, 16, ht, c)
            if i == 0:
                txt(xx + 8 + (k * 2 - 1) * 7, y + h - ht - 6, f"{u:.1f}%", 12, c, True, "c")
        txt(x, y + h + 18, i + 1, 12, ink, i == 0, "c")
    if ref:
        at = y + h - 6.25 / ma * h
        rule(x0, at, x0 + 16 * dx, at, ink, 0.85, [3, 3])


def band(y, a, b):
    box(40, y, 900, 63, pale)
    box(40, y, 4, 63, green)
    txt(56, y + 24, a, 14, ink, True)
    txt(56, y + 47, b, 12, muted)


def heat(y, labels, arr, dh=32, x0=143, dx=49, cap=12):
    for i in range(16):
        txt(x0 + dx * (i + 0.5), y - 8, i + 1, 11, muted, True, "c")
    for r, (label, v) in enumerate(zip(labels, arr)):
        top = y + r * dh
        txt(x0 - 12, top + dh / 2 + 4, label, 12, ink, True, "r")
        for i, z in enumerate(v):
            q = z / cap
            x = x0 + dx * i
            box(x, top, dx - 2, dh - 2, mix(q))
            txt(
                x + dx / 2 - 1,
                top + dh / 2 + 3.5,
                f"{z:.1f}",
                12,
                white if q > 0.585 else ink,
                z == max(v),
                "c",
            )
            if z == max(v):
                box(x, top + dh - 4, dx - 2, 3, "#F4A52C")


page(
    1,
    "POSITION",
    "换到其他来源继续训练，KL 峰值更常落在第 1 位",
    "Pythia-160M 每组学 64 条旧摘要 A，再学 32 步新摘要 B。共 2,048 条 A，每条在各分支取一个 KL 最大的位置。",
)
txt(40, 149, "每个位置成为峰值的比例", 16, ink, True)
bars(168, 168, vector(), vector("cross"), 40, 10, ["同来源 B", "跨来源 B"])
txt(
    40,
    378,
    "横轴是摘要内的位置。虚线为 1/16 = 6.25% 的均匀参考。跨来源时，每条 A 对应的三个 B 来源等权平均。",
    12,
    muted,
)
txt(40, 418, "同来源训练时，各数据集的峰值分布不同", 16, ink, True)
txt(940, 418, "每行 512 条  /  单位 %  /  橙线标出行内最大值", 12, muted, False, "r")
heat(449, names, [vector(s=s) for s in sources])
band(
    588,
    "第 1 位占比从 8.40% 升到 33.50%，增加 25.10 个百分点，8 组抽样的方向一致。",
    "同来源第 1 位的 95% 区间为 5.71% 至 10.99%，覆盖均匀参考值。前 4 位合计 22.36%，后 4 位合计 26.27%。",
)
p.showPage()
page(
    2,
    "TRANSFER",
    "从 XSum 换到 arXiv，近三分之二的峰值落在开头",
    "每格表示第 1 位成为峰值的比例。行是旧摘要 A 的来源，列是新摘要 B 的来源。每格用 512 条 A，方框表示同来源。",
)
for panel, m in enumerate(["160M", "70M"]):
    x0 = 131 + 455 * panel
    txt(x0 - 90, 151, "Pythia-" + m + "    /    B 训练 32 步", 16, ink, True)
    for i, s in enumerate(sources):
        txt(x0 + (i + 0.5) * 87, 182, names[i], 11, muted, True, "c")
        txt(x0 - 8, 213 + i * 40, names[i], 11, muted, True, "r")
        for j, t in enumerate(sources):
            val = direction.query("model==@m & step==32 & source==@s & incoming==@t").rate.item() * 100
            q = val / 70
            x = x0 + j * 87
            y = 191 + i * 40
            box(x, y, 83, 36, mix(q, "#005A56"), ink if i == j else None, 1.6)
            txt(x + 41.5, y + 23, f"{val:.1f}%", 13, white if q > 0.57 else ink, True, "c")
txt(
    40,
    375,
    "方向很重要。160M 从 CNN/DM 换到 XSum 时，第 1 位占比为 8.20%，低于继续学 CNN/DM 的 10.55%。",
    13,
    muted,
)
rule(40, 394, 940, 394)
txt(40, 422, "跨来源与同来源的差距随训练步数增大", 16, ink, True)
legend(660, 421, blue, "同来源 B")
legend(805, 421, orange, "跨来源 B")
for k, m in enumerate(["160M", "70M"]):
    x = 40 + k * 455
    txt(x, 452, m, 13, muted, True)
    for j, t in enumerate([8, 32, 80]):
        row = pairs.query("model==@m & step==@t").iloc[0]
        y = 476 + 34 * j
        txt(x, y + 4, f"{t} 步", 12, ink)
        x1 = x + 52 + row.same * 830
        x2 = x + 52 + row.cross * 830
        rule(x + 52, y, x + 384, y, line)
        rule(x1, y, x2, y, "#A4B9C7", 3)
        for xx, rate, color, align, off in [
            (x1, row.same, blue, "r", -9),
            (x2, row.cross, orange, "l", 9),
        ]:
            p.setFillColor(HexColor(color))
            p.circle(xx, H - y, 5, fill=1, stroke=0)
            txt(xx + off, y + 4, f"{rate:.1%}", 12, color, True, align)
band(
    582,
    "32 步时，160M 的配对差为 +25.10 个百分点 [22.09, 28.21]，70M 为 +15.36 [11.43, 18.67]。",
    "括号内为配对抽样的 95% 区间。两种模型使用相同样本，8、32、80 步是同一条训练轨迹上的三个观测点。",
)
p.showPage()
page(
    3,
    "FIRST ERROR",
    "KL 峰值与首错有关，但只有约三分之一落在同一位",
    "160M 同来源训练 32 步。2,048 条 A 中有 488 条原本能逐字复现，其中 475 条后来答错。下图只统计这 475 条。",
)
arr = (
    pd.crosstab(lost.first_error, lost.peak)
    .reindex(index=range(1, 17), columns=range(1, 17), fill_value=0)
    .values
)
txt(40, 150, "行是首错位置，列是 KL 峰值位置", 16, ink, True)
txt(578, 150, "格内为条数，空白为 0", 11, muted, False, "r")
for i in range(16):
    txt(81 + i * 32, 181, i + 1, 11, muted, True, "c")
    txt(51, 202 + i * 24, i + 1, 11, muted, True, "c")
    for j, n in enumerate(arr[i]):
        q = np.log1p(n) / np.log(71)
        color = green if i == j else blue
        box(
            66 + 32 * j,
            187 + i * 24,
            30,
            22,
            mix(q, color) if n else ("#D9EEE8" if i == j else "#F4F7F9"),
        )
        if n:
            txt(81 + 32 * j, 202 + 24 * i, n, 11, white if q > 0.64 else ink, True, "c")
txt(612, 181, "峰值相对首错的位置", 15, ink, True)
txt(929, 181, "实际占比", 12, muted, False, "r")
delta = lost.peak - lost.first_error
expected = np.zeros(3)
for _, g in lost.groupby(["source", "seed"]):
    d = g.peak.to_numpy()[:, None] - g.first_error.to_numpy()
    expected += np.array([(d < 0).sum(), (d == 0).sum(), (d > 0).sum()]) / len(g) / len(lost)
for i, (label, n, c) in enumerate(
    [
        ("更早", (delta < 0).sum(), blue),
        ("同一位", (delta == 0).sum(), green),
        ("更晚", (delta > 0).sum(), blue),
    ]
):
    y = 214 + 64 * i
    txt(612, y, label, 14, c, True)
    txt(929, y, f"{n} 条    {n/len(lost):.2%}", 14, c, True, "r")
    box(612, y + 10, 317, 11, pale)
    box(612, y + 10, 317 * n / len(lost), 11, c)
    tick = 612 + 317 * expected[i]
    rule(tick, y + 6, tick, y + 25, ink, 2)
txt(612, 397, "竖线表示保留位置分布、打乱样本配对后的期望。", 12, muted)
txt(612, 419, "在同来源、同一抽样组内重配，预计有 11.40% 重合。", 12, muted)
rule(612, 438, 929, 438)
txt(612, 465, "第 1 位尤其容易混淆", 15, ink, True)
txt(612, 493, "229 条在第 1 位就答错，只有 73 条峰值在第 1 位。", 12, muted)
txt(612, 517, "其中 70 条两者都在第 1 位。若只看开头的峰值，", 12, muted)
txt(612, 541, "会漏掉 159 条从开头就答错的摘要。", 12, muted)
band(
    585,
    "例如 CNN/DM 第 102 组的样本 29，第 1 位答错，最大 KL 却在第 12 位。",
    "KL 始终使用正确前缀。即使模型自由生成时从开头就偏离，我们仍把正确的前 11 个 token 喂给模型，再测第 12 位。",
)
p.showPage()
page(
    4,
    "PREFIX",
    "DialogSum 的第 5 位，恰好在常见说话人标签之后",
    "同来源训练 32 步，512 条对话摘要中有 371 条以四个 token 的说话人标签开头。按是否含标签拆开，可检验格式线索。",
)
txt(40, 151, "示例开头", 14, muted)
for i, t in enumerate([" #", "Person", "1", "#", "后续 token"]):
    x = 146 + 115 * i
    box(x, 130, 110, 38, "#DFF2ED" if i < 4 else "#FCEDDF")
    txt(x + 55, 155, t, 15, green if i < 4 else orange, True, "c")
    txt(x + 55, 186, f"第 {i+1} 位", 11, muted, False, "c")
txt(754, 155, "同样统计 Person2 和 Person3", 12, muted)
txt(40, 227, "两组的峰值位置分布", 16, ink, True)
txt(940, 227, "行内占比 %  /  橙线标出行内最大值", 12, muted, False, "r")
dialog = peaks[peaks.source == "dialog"]
heat(
    262,
    ["有标签  371", "其他  141"],
    [hist(dialog[dialog.speaker_tag == v].peak) for v in [1, 0]],
    40,
    cap=19,
)
txt(
    40,
    369,
    "比较无标签和有标签的摘要，第 1 位占比从 18.44% 降到 3.23%。第 5 位从 5.67% 升到 13.48%，差值区间为 [-2.47, 16.94] 个百分点。",
    13,
    ink,
)
txt(
    40,
    395,
    "第 5 位的差值区间包含 0。标签和摘要内容同时变化，这个观察还不能证明标签把峰值推到了后面。",
    13,
    muted,
)
rule(40, 417, 940, 417)
txt(40, 446, "看全部 2,048 条，首 token 的重复程度与峰值位置也有关", 16, ink, True)
txt(
    40,
    472,
    "在每组 64 条旧摘要中，948 条的首 token 只出现一次，另有 1,100 条与其他摘要共享首 token。下方比较第 1 位占比。",
    12,
    muted,
)
for j, (name, u, v) in enumerate([("同来源 B", 12.55, 4.82), ("跨来源 B", 26.79, 39.27)]):
    x = 40 + 455 * j
    txt(x, 515, name, 14, ink, True)
    for k, (val, label, c) in enumerate([(u, "唯一", blue), (v, "共享", orange)]):
        y = 501 + 32 * k
        txt(x + 95, y + 10, label, 12, muted)
        box(x + 137, y, 5.6 * val, 11, c)
        txt(x + 145 + 5.6 * val, y + 10, f"{val:.2f}%", 12, c, True)
band(
    585,
    "首 token 唯一时，同来源训练下更常在开头出现峰值，跨来源训练下这个关系反转。",
    "下一步可对相同内容随机插入不同长度的固定标签，再看峰值是否随标签末端移动。这能区分绝对位置与内容起点两种解释。",
)
p.showPage()
page(
    5,
    "STABILITY",
    "同一条摘要有一定的位置稳定性，单靠位置仍难预测",
    "同来源训练。每行是 2,048 条旧摘要的分布。B2 从同一份 A 权重开始，换用同来源另一批新摘要。加训 A 表示旧任务多练了几轮。",
)
txt(40, 147, "按模型、训练步数和新批次复核", 16, ink, True)
txt(940, 147, "行内占比 %  /  橙线标出行内最大值", 12, muted, False, "r")
heat(
    182,
    [
        "160M  ·  8 步",
        "160M  ·  32 步",
        "160M  ·  80 步",
        "160M  ·  B2  ·  32 步",
        "加训 A  ·  32 步",
        "70M  ·  32 步",
    ],
    [vector(t=8), vector(), vector(t=80), vector("B2"), vector(m="160M+A"), vector(m="70M")],
    29,
    x0=184,
    dx=47,
    cap=16,
)
txt(40, 389, "固定同一条 A，峰值会留在原位吗？", 16, ink, True)
txt(40, 415, "以 160M 的 B1 第 32 步为参照，灰线为组内重配的期望，换 B2 时为 7.36%。", 12, muted)
mov = (
    read("movement.csv").query("model=='160M' & step==32").groupby("alternative").mean(numeric_only=True)
)
for i, (alt, label) in enumerate(
    [("B2", "换成 B2，仍训练 32 步"), ("8", "同一 B1，第 8 步"), ("80", "同一 B1，第 80 步")]
):
    row = mov.loc[alt]
    y = 436 + 32 * i
    txt(40, y + 12, label, 12, ink)
    box(210, y, 300, 13, pale)
    box(210, y, 600 * row.same, 13, green)
    a = 210 + 600 * row.position_reference
    rule(a, y - 3, a, y + 16, "#9CAEBB", 3)
    txt(522, y + 12, f"{row.same:.2%}", 13, green, True)
rule(608, 378, 608, 530)
txt(630, 389, "只用数据集和位置来预测", 16, ink, True)
txt(630, 418, "用七组的最常见位置预测第八组，轮换八次。", 12, muted)
for i, (label, r) in enumerate(
    [
        ("按来源分别选位置", "178 / 2,048     8.69%"),
        ("固定选第 1 位", "172 / 2,048     8.40%"),
        ("均匀随机的期望", "128 / 2,048     6.25%"),
    ]
):
    txt(630, 449 + i * 32, label, 12, ink)
    txt(940, 449 + i * 32, r, 12, blue, True, "r")
rule(40, 548, 940, 548)
txt(40, 575, "测量方法与边界", 15, ink, True)
for i, s in enumerate(
    [
        "用 64 个输入 token 和摘要提示，比较学完 A 与继续学 B 后，在相同正确前缀下的全词表 KL 散度 KL(A || B)。每条取前 16 位的最大值。",
        "每个来源 8 组，每组 64 条 A。A 训练 160 步，B 从相同起点分支。区间按 8 个配对组做百分位 bootstrap，未对多位置比较作校正。",
        "第 16 位是截断边界。结果描述这四种摘要数据的逐字回忆，不能据此推断完整文本的结尾效应，或断言修复峰值一定能恢复答案。",
    ]
):
    txt(40, 598 + i * 21, s, 12, muted)
p.showPage()
p.save()
with pymupdf.open(file) as pdf:
    for i, name in enumerate(["positions", "transfer", "errors", "prefix", "stability"]):
        pdf[i].get_pixmap(matrix=pymupdf.Matrix(2, 2)).save(D / (name + ".png"))
