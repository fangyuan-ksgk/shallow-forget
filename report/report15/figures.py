from pathlib import Path
import re, pandas as pd, numpy as np, pymupdf
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

D = Path(__file__).resolve().parent
for key, name in [
    ("Z", "droid/DroidSansFallbackFull"),
    ("R", "dejavu/DejaVuSans"),
    ("B", "dejavu/DejaVuSans-Bold"),
]:
    fm.registerFont(TTFont(key, "/usr/share/fonts/truetype/" + name + ".ttf"))
W, H = 1030, 752
file = D / "Shallow-Forget-Gaps.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 15 | 为什么先补第一处？")
ink = "122F43"
grey = "495F70"
navy = "184F78"
teal = "007568"
rust = "B84D1A"
muted = "6B7F90"
gold = "F1AA49"
pale = "EFF5F7"
linec = "D2E0E6"
white = "FFFFFF"


def box(x, y, w, h, c):
    p.setFillColor(HexColor("#" + c))
    p.rect(x, H - y - h, w, h, fill=1, stroke=0)


def rule(x, y, x2, y2, c=linec, width=1):
    p.setLineWidth(width)
    p.setStrokeColor(HexColor("#" + c))
    p.line(x, H - y, x2, H - y2)


def dot(x, y, c, r=4):
    p.setFillColor(HexColor("#" + c))
    p.circle(x, H - y, r, fill=1, stroke=0)


def txt(x, y, s, sz=13, c=ink, b=False, a="l", maxw=962):
    spans = [
        ("B" if b else "R", z) if z[0] in "·—–→≈×−" or z[0].isascii() else ("Z", z)
        for z in re.findall(r"[\x00-\x7f·—–→≈×−]+|[^\x00-\x7f·—–→≈×−]+", str(s))
    ]
    width = sum(fm.stringWidth(t, f, sz) for f, t in spans)
    x -= {"l": 0, "r": 1, "c": 0.5}[a] * width
    assert x >= 0 and x + width <= W and width <= maxw, (x, width, s)
    p.setFillColor(HexColor("#" + c))
    for f, t in spans:
        p.setFont(f, sz)
        p.drawString(x, H - y, t)
        x += fm.stringWidth(t, f, sz)


def head(i, s, title, sub):
    box(0, 0, W, 6, teal)
    txt(36, 34, "SHALLOW FORGET     /     15       +       " + s, 11, teal, True)
    txt(994, 34, "PYTHIA      /      24 DEC 2026", 11, grey, True, "r")
    txt(36, 76, title, 26, ink, True)
    txt(36, 106, sub, 13.4, grey)
    rule(36, 712, 994, 712)
    txt(
        36,
        734,
        "每条答案 16 个 token     ·     仅纳入训练 B 前逐字答对的旧答案     ·     首错为贪心生成首次偏离旧答案的位置",
        11,
        grey,
    )
    txt(994, 734, f"{i:02d}    /    06", 11, teal, True, "r")


def band(title, desc):
    box(36, 634, 958, 63, pale)
    box(36, 634, 4, 63, teal)
    txt(52, 659, title, 14, ink, True)
    txt(52, 683, desc, 12, grey)


def legend(x, y, c, t):
    box(x, y - 11, 13, 11, c)
    txt(x + 19, y, t, 12, grey)


def row(y, xs, cells, title=False, i=0):
    if title or i % 2 == 0:
        box(36, y - 22, 958, 32, navy if title else pale)
    for j, (x, s) in enumerate(zip(xs, cells)):
        txt(x, y, s, 13, white if title else ink, title or j == 0, "r" if j else "l")


def pc(v):
    return f"{v:.1%}"


def title(y, s, x=36):
    txt(x, y, s, 16, ink, True)


def bars(x, y, width, values, labels, lim, fmt, colors=(navy, teal), gap=38):
    for i, (v, label, c) in enumerate(zip(values, labels, colors)):
        h = y + gap * i
        txt(x, h, label, 13, grey)
        box(x + 78, h - 14, width, 16, pale)
        box(x + 78, h - 14, width * v / lim, 16, c)
        txt(x + 88 + width * v / lim, h, fmt(v), 14, c, True)


def para(y, lines, x=36, step=26):
    for j, s in enumerate(lines):
        txt(x, y + j * step, s, 13, grey)


def get(file):
    return pd.read_csv(D / (file + ".csv"), dtype={"step": str})


cells = get("cells")
fac = get("factorial")
slot = get("skip")
samecross = ["同来源 B", "跨来源 B"]


def seq(u):
    return u.set_index("arm").loc[["same", "cross"]]


g = seq(cells.query('study=="grid" and step=="target" and source=="all"'))
head(
    1,
    "THE QUESTION",
    "补首位更有效，是否说明遗忘更浅？",
    "把旧答案 A 学会，再学新答案 B。只看训练 B 后无法逐字写回的旧答案，比较同来源与跨来源两种训练。",
)
title(152, "跨来源更常错在开头")
title(152, "给回首位后，后面多答对多少？", 532)
bars(36, 201, 276, g.opening, samecross, 1, pc)
bars(532, 201, 272, g.downstream, samecross, 1.65, lambda x: f"{x:.2f} 位")
rule(36, 275, 994, 275)
title(314, "但整段恢复需要纠正多少处？")
title(314, "只需纠正一处就能整段恢复的比例", 532)
bars(36, 361, 276, g.depth, samecross, 8.5, lambda x: f"{x:.2f} 处")
bars(532, 361, 272, g.adaptive_exact, samecross, 0.055, pc)
box(36, 442, 958, 88, pale)
txt(53, 470, "固定补首位，跨来源多恢复 0.595 位，95% 区间为 [0.329, 0.945]。", 16, navy, True)
txt(
    53,
    503,
    "改为补实际首错，组间差缩到 0.128 位，区间为 [−0.043, 0.305]。两种算法均扣除提示的直接得分。".replace(
        "−", "-"
    ),
    14,
)
para(
    564,
    [
        "Pythia-160M  ·  SAMSum、BillSum、PubMed 交叉配对，8 个种子。B 首次达到 58/64 条整段答对时测量。",
        "同来源遗忘 341 条，跨来源 712 条。每条 A 对应一个同来源 B、两个跨来源 B。按训练分支计次，按种子成组重采样。",
    ],
)
band(
    "把两个问题分开",
    "错误落在哪里，决定固定提示有没有用。要改多少处才能恢复整段，取决于给对历史后仍会出错的位置数 D。",
)
p.showPage()
head(
    2,
    "IDENTITY",
    "一条答案的连续恢复长度，可以精确写出来",
    "反复给模型正确历史，逐位检查下一位。记仍会答错的 D 个位置为 f1、f2、…，并在末尾加一个虚拟位置 17。",
)
title(150, "例子   /   只有第 2、6、11 位在正确历史下仍会出错")
for j in range(16):
    x = 222 + 47 * j
    txt(x + 19, 183, str(j + 1), 12, rust if j in [1, 5, 10] else grey, True, "c")
for i, (label, fixed, stop) in enumerate(
    [
        ("完全自由", [], 1),
        ("只补第 6 位", [5], 1),
        ("只补第 2 位", [1], 5),
        ("补第 2 和 6 位", [1, 5], 10),
        ("三处都补", [1, 5, 10], 16),
    ]
):
    y = 196 + i * 44
    txt(36, y + 20, label, 14, ink, True)
    for j in range(16):
        x = 222 + 47 * j
        c = navy if j in fixed else teal if j < stop else rust if j == stop else "E9EFF1"
        box(x, y, 39, 27, c)
        if c != "E9EFF1":
            txt(x + 19, y + 19, "给" if c == navy else "错" if c == rust else "对", 11, white, True, "c")
    txt(994, y + 20, str(stop), 14, ink, True, "r")
txt(
    36,
    432,
    "右端为从头连续正确的长度。灰色位置已经越过首错，仍可能偶然写对。这里的“给”只替换指定位置。",
    12,
    grey,
)
box(36, 457, 958, 75, pale)
txt(54, 486, "C = 1  +  4 × I1  +  5 × I1 I2  +  6 × I1 I2 I3", 20, navy, True)
txt(
    54,
    515,
    "第 i 个指标取 1 表示补了第 i 处错误，取 0 表示没补。每一项的系数是这处错误与下一处之间的距离。",
    13,
)
para(
    562,
    [
        "证明很短。只要历史仍正确，贪心模型就会一直答对，直到遇到第一处未补的错误。之后答对也无法延长正确前缀。",
        "因此要恢复整段，恰好需要 D 次指定位置的替换。这一结论假设确定性解码、固定提示，且不改权重。",
    ],
)
band(
    "由此得到一个可检验的推论",
    "对连续正确长度，先补第一处才能发挥第二处的作用。但对后文逐位得分，模型可以自行回到正确轨道，需要实验验证。",
)
p.showPage()
head(
    3,
    "PREDICTION",
    "补一次能走多远？从间距推一个平均值",
    "只看首位出错的答案。D 个间距从第 1 位接到第 17 位，和恰好为 16。如果这些间距的条件均值相等，第一段平均长 16 / D。",
)
title(150, "实测与 16 / D   ·   首位出错的 744 条", 36)
legend(62, 186, teal, "实测，竖线为 95% 区间")
legend(282, 186, navy, "理论均值")
cal = get("calibration").query('study=="m160" and depth<=9')
for j in range(0, 17, 4):
    y = 497 - 17 * j
    rule(72, y, 495, y)
    txt(60, y + 5, str(j), 11, grey, False, "r")


def xx(d):
    return 86 + 49 * (d - 1)


for d in np.arange(1, 8.99, 0.05):
    rule(xx(d), 497 - 272 / d, xx(d + 0.05), 497 - 272 / (d + 0.05), navy, 2)
for t in cal.itertuples():
    x = xx(t.depth)
    rule(x, 497 - 17 * t.lo, x, 497 - 17 * t.hi, teal, 2)
    dot(x, 497 - 17 * t.observed, teal, 4.5)
    txt(x, 518, str(t.depth), 12, ink, True, "c")
    txt(x, 539, str(t.n), 11, grey, False, "c")
txt(49, 518, "D", 11, ink, True)
txt(49, 539, "n", 11, grey)
title(150, "固定补首位，所有遗忘样本一起算", 540)
para(
    189, ["首位没错，增益为 0。首位错了才用 16 / D。", "对每条先算，再取平均。结果含给出的那一位。"], 540
)
box(540, 248, 454, 62, pale)
txt(555, 286, "E[G]  ≈  16 × E[ I(首位错) / D ]", 20, navy, True)
for i, (s, a, name) in enumerate(
    [
        ("m160", "same", "延长训练"),
        ("p160", "same", "固定步数，同来源"),
        ("p160", "cross", "固定步数，跨来源"),
        ("news", "class", "新闻类别切换"),
    ]
):
    t = cells.query("study==@s and arm==@a and source=='all'").iloc[0]
    for x, k, val in zip(
        [540, 782, 886, 986],
        ["验证组", "遗忘数", "预测", "实测"],
        [name, str(t.n), f"{t.random_gap:.3f}", f"{t.contiguous:.3f}"],
    ):
        align = "l" if x == 540 else "r"
        if i == 0:
            txt(x, 348, k, 12, grey, False, align)
        txt(x, 389 + i * 44, val, 14, teal if x == 986 else ink, True, align)
    rule(540, 401 + i * 44, 988, 401 + i * 44)
para(
    578,
    [
        "图中展示 D 为 1 到 9 的组，横轴下方是样本数。四个验证组的组均值绝对误差平均为 0.116 位。",
        "D = 2 时预测 8 位，实测 7.13 位，单条平均绝对误差达 3.13 位。间距均值相等只是近似假设。",
    ],
)
band(
    "另一个严格基准   /   将一条答案的错误位置循环平移，平均增益恰好为 1",
    "只有把错误移到首位时才有收益。所有这样的收益正好绕了一圈，和为 16，除以 16 个起点即得 1。此处基准只适用于连续长度。",
)
p.showPage()

head(
    4,
    "TWO INTERVENTIONS",
    "先补第一处，第二处会变得更有用吗？",
    "同一条旧答案，同一个第二处错误。独立控制是否给回第一处、第二处的正确值，其余全由模型自由生成。只计第二处之后的正确位数。",
)
title(152, "四种干预   /   同一批 1,579 条答案")
m = fac.query("study=='m160' and source=='all' and rank==2 and min_future==0").iloc[0]
for x, s in [(241, "不补第二处"), (437, "补第二处"), (658, "补第二处的增益")]:
    txt(x, 201, s, 14, grey, True, "c")
for i, (lab, l, r) in enumerate([("不补第一处", m.none, m.current), ("补第一处", m.first_only, m.both)]):
    y = 218 + 88 * i
    txt(36, y + 47, lab, 14, ink, True)
    for x, v in [(151, l), (347, r)]:
        box(x, y, 180, 74, pale)
        txt(x + 90, y + 46, f"{v:.3f}", 23, navy, True, "c")
    txt(658, y + 47, f"+{r-l:.3f}", 24, teal if i else navy, True, "c")
box(788, 218, 206, 162, teal)
txt(891, 254, "两次修复的交互", 14, white, True, "c")
txt(891, 309, f"+{m.interaction:.3f}", 31, white, True, "c")
txt(891, 350, f"[{m.interaction_lo:.3f}, {m.interaction_hi:.3f}]", 14, white, False, "c")
title(426, "四个来源分别计算，方向一致")
for i, (s, n) in enumerate(
    [("cnn", "CNN/DailyMail"), ("xsum", "XSum"), ("dialog", "DialogSum"), ("arxiv", "arXiv")]
):
    z = fac.query("study=='m160' and source==@s and rank==2 and min_future==0").iloc[0]
    y = 464 + i * 34
    txt(36, y, n, 13, ink, True)
    txt(260, y, f"n = {z.n}", 12, grey, False, "r")
    box(290, y - 13, 565, 15, pale)
    box(290, y - 13, 350 * z.interaction, 15, teal)
    txt(891, y, f"+{z.interaction:.3f}", 13, teal, True)
txt(
    36,
    604,
    "延长 A 训练，B 训练 32 步。8 个种子的平均交互均为正。逐条看，45.0% 为正、15.3% 为负，其余为零。",
    12,
    grey,
)
band(
    "两个独立错误的简单加法，解释不了这部分收益",
    "即使允许前面写错、后面重新写对，先纠正第一处仍会增大第二处的平均作用。方括号为按训练种子重采样的 95% 区间。",
)
p.showPage()
head(
    5,
    "SKIPPING A FAULT",
    "跳过中间一处，交互收益还在吗？",
    "取至少三处错误、且第三处后还剩四位的同一批答案。分别在第二处或第三处之后看四位。两种情况都用四组干预计算交互。",
)
title(150, "后四位中，先补第一处给后一次修复带来的额外收益")
bars(
    36,
    206,
    580,
    [0.561, 0.110],
    ["接着补二", "跳到三"],
    0.65,
    lambda x: f"+{x:.3f} 位",
    colors=(teal, navy),
    gap=49,
)
txt(
    36,
    301,
    "延长训练的 982 条答案，平均相差 0.451 位。若要求两次候选位置在两种历史下都确实会错，剩 939 条，差 0.456 位。",
    13,
    grey,
)
xs = [52, 403, 536, 659, 785, 977]
row(355, xs, ["验证组", "答案数", "补一和二", "补一和三", "交互差", "95% 区间"], True)
for i, (s, a, name) in enumerate(
    [
        ("m160", "same", "延长 A，同来源 B"),
        ("p160", "same", "固定 A，同来源 B"),
        ("p160", "cross", "固定 A，跨来源 B"),
        ("news", "class", "新闻类别切换"),
    ]
):
    t = slot.query("study==@s and arm==@a and window==4 and bothwrong==False").iloc[0]
    row(
        389 + i * 34,
        xs,
        [
            name,
            str(t.n),
            f"{t.second:.3f}",
            f"{t.third:.3f}",
            f"{t.difference:+.3f}",
            f"[{t.lo:.3f}, {t.hi:.3f}]",
        ],
        False,
        i,
    )
title(548, "再排除相对距离和绝对位置的影响")
para(
    580,
    [
        "改用不同答案，在同一来源内匹配首错位置、后一个修复位置和总错误数 D。延长训练组共 230 个可比组合。",
        "按两边较少的样本数加权，交互为 0.557 对 0.156 位。仍有 0.401 位差距，但没有控制具体词义和难度。",
    ],
)
band(
    "结论有边界",
    "同一条答案内能固定内容，却无法让两处错误在同一位置。跨答案匹配能固定位置，两种比较互相补充。小样本新闻组区间跨零。",
)
p.showPage()
head(
    6,
    "CONTROL & LIMITS",
    "改变新答案的格式，就能改变首位提示的收益",
    "固定旧模型与新文档，取每条 B 答案的前 15 个 token 和同一个冒号。两组只改变排列。旧答案 A 的评测方式保持不变。",
)
title(152, "B 的训练目标   /   示意")
for i, (label, place) in enumerate([("冒号在尾", 15), ("冒号在首", 0)]):
    y = 178 + i * 43
    txt(36, y + 21, label, 14, ink, True)
    for j in range(16):
        x = 167 + j * 51
        box(x, y, 45, 29, rust if j == place else pale)
        txt(
            x + 22,
            y + 20,
            ":" if j == place else f"b{j+1-i}",
            14,
            white if j == place else navy,
            True,
            "c",
        )
xs = [52, 328, 468, 622, 800, 976]
row(303, xs, ["32 步后测 A", "遗忘数", "平均 D", "首位出错", "补首位的总增益", "扣除提示后"], True)
for i, (a, name) in enumerate([("back", "冒号在尾"), ("front", "冒号在首")]):
    t = cells.query("source=='all' and study=='format' and step=='32' and arm==@a").iloc[0]
    row(
        337 + i * 34,
        xs,
        [name, str(t.n), f"{t.depth:.3f}", pc(t.opening), f"{t.gain:.3f}", f"{t.downstream:.3f}"],
        False,
        i,
    )
para(
    416,
    [
        "在两边都遗忘、D 也相等的 317 对旧答案上，扣除提示后仍相差 2.287 位，区间为 [1.865, 2.657]。",
        "这是训练后的筛选。移动冒号也改变其余 token 的位置和历史，不能单独归因于冒号或语义相似性。",
    ],
)
title(488, "复核与限制")
para(
    522,
    [
        "全部模型为 Pythia-160M。新实验重用 102 个训练分支，在 2,877 条遗忘记录上做 97,818 次固定长度贪心生成，未更新权重。",
        "四来源组 A 每批 64 条，固定训练 160 步或追加最多 400 步。B 每批 64 条，训练 32 步。新闻类别切换训练 B 共 80 步。",
        "逐次生成的连续长度有 1 次偏离公式，近乎并列的预测会随计算方式翻转。剔除两条与前缀复核不一致的记录后，交互为 1.277 位。",
        "训练样本逐字回忆、短答案、少量种子。多次比较未校正。题材、训练长度、提示格式均可能影响结果。",
    ],
    step=25,
)
band(
    "最值得保留的区分",
    "首错位置决定从哪里开始补，D 决定整段修复的最低成本，间距决定每次能继续走多远。三者都使用训练 B 后的信息。",
)
p.showPage()
p.save()
with pymupdf.open(file) as doc:
    assert len(doc) == 6
    doc[3].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(D / "main.png")
