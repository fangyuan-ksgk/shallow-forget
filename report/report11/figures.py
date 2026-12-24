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
file = D / "Shallow-Forget-Layers.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 11 | 12B 逐层实验")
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
        ("B" if b else "R", z) if z[0] in "·—–→" or z[0].isascii() else ("Z", z)
        for z in re.findall(r"[\x00-\x7f·—–→]+|[^\x00-\x7f·—–→]+", str(s))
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
    txt(36, 34, "SHALLOW FORGET     /     11       +       " + s, 11, teal, True)
    txt(994, 34, "PYTHIA      /      24 DEC 2026", 11, grey, True, "r")
    txt(36, 76, title, 26, ink, True)
    txt(36, 106, sub, 13.4, grey)
    rule(36, 712, 994, 712)
    txt(
        36,
        734,
        "首错位置预测    /    所有预测分数均在训练 B 前计算     ·     首错指贪心生成首次偏离旧答案的位置",
        11,
        grey,
    )
    txt(994, 734, f"{i:02d}    /    03", 11, teal, True, "r")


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


def title(y, s):
    txt(36, y, s, 16, ink, True)


def read(name):
    return pd.read_csv(D / (name + ".csv"))


v = read("scores").query("model=='m160' & split=='test'").set_index("method")
g = read("geometry_means").query("model=='m160'").set_index("method")
dev = read("scores").query("model=='m160' & split=='dev'").set_index("method")
head(
    1,
    "HIDDEN STATES",
    "预测首次出错，应该在哪一层找近邻？",
    "Pythia-160M 加训版，四个来源。用 4 个种子选层，另 4 个种子检验。同位置 AUC 比较已到达同一位置的两条旧答案中，哪条会在此处首错。",
)
title(148, "01    逐层检验 12B 的同位置 AUC")
legend(609, 148, teal, "留出组")
legend(742, 148, rust, "原版末层读出")


def y(v):
    return 362 - (v - 0.66) * 1930


def x(i):
    return 111 + i * 69


for h in [0.66, 0.68, 0.70, 0.72, 0.74]:
    rule(83, y(h), 978, y(h))
    txt(73, y(h) + 4, f"{h:.2f}", 11, grey, False, "r")
rule(83, y(v.at["final_raw", "risk"]), 978, y(v.at["final_raw", "risk"]), rust, 1.4)
for i, k in enumerate([f"L{j:02}_raw" for j in range(1, 13)] + ["final_raw"]):
    b = v.at[k, "risk"]
    if i:
        rule(x(i - 1), y(prev), x(i), y(b), teal, 2)
    dot(x(i), y(b), rust if i == 12 else teal, 5)
    txt(x(i), 383, str(i + 1) if i < 12 else "读出", 12, ink, i in [5, 10, 12], "c")
    if i in (5, 10, 12):
        txt(x(i), y(b) - 13 if i != 12 else y(b) + 23, f"{b:.3f}", 12, ink, True, "c")
    prev = b
txt(
    38,
    410,
    "第 12 层指最后一个 Transformer 模块输出。「读出」还经过最终 LayerNorm。原版用读出层，因为该向量直接参与下一词打分。",
    12,
    grey,
)
xs = [48, 355, 521, 681, 824, 976]
row(450, xs, ["表征", "开发组 AUC", "留出组 AUC", "首错定位", "同词 AUC", "判断哪批 B"], True)
for i, (k, l) in enumerate(
    [
        ("final_raw", "原版末层读出"),
        ("L06_raw", "中间第 6 层"),
        ("L11_raw", "开发组选出的第 11 层"),
        ("all_blocks", "12 层余弦平均 · 探索"),
    ]
):
    r = v.loc[k]
    row(
        488 + 37 * i,
        xs,
        [l, f'{dev.at[k,"risk"]:.3f}', f"{r.risk:.3f}", pc(r.top1), f"{r.token:.3f}", pc(r.paired_B)],
        i=i,
    )
band(
    "第 11 层比原版高 0.016 AUC，按 4 个留出种子重抽的 95% 差值区间为 [−0.004, +0.029]。",
    "留出组有 39,837 个同位置配对、1,834 次遗忘和 537 个 B 分支先后不同的样本。位置命中与 B 二选一的分母不同。",
)
p.showPage()
head(
    2,
    "PROJECTION",
    "向量接近正交，预测会更准吗？",
    "只用旧数据 A 拟合每种变换，对 A 和两批 B 施加同一变换。全体一起正交旋转保持余弦不变。白化会重新缩放各主方向，因而改变余弦。",
)
title(148, "01    对末层读出做不同处理")
xs = [48, 402, 576, 752, 975]
row(187, xs, ["变换", "余弦均方根", "近邻平均余弦", "热门近邻份额", "留出组 AUC"], True)
for i, (k, lab) in enumerate(
    [
        ("raw", "原始表征"),
        ("center", "减去 A 均值"),
        ("standard", "逐维标准化"),
        ("remove1", "去掉第一主成分"),
        ("remove8", "去掉前八个主成分"),
        ("slot", "分别减去各位置的均值"),
        ("whiten", "带正则的白化"),
    ]
):
    key = "final_" + k
    r = g.loc[key]
    row(
        222 + 33 * i,
        xs,
        [lab, f"{r.rms_cos:.3f}", f"{r.neighbor_cos:.3f}", pc(r.top10_share), f'{v.at[key,"risk"]:.3f}'],
        i=i,
    )
txt(
    38,
    451,
    "几何量按全部训练组平均。热门近邻份额是最常入选的 10 个 B 状态占全部近邻名额的比例。余弦均方根越小，整体方向越接近正交。",
    12,
    grey,
)
title(493, "02    白化改变了哪些环节？")
for i, (k, lab) in enumerate(
    [
        ("raw", "原始检索与加权"),
        ("white_retrieve", "仅白化检索"),
        ("white_weight", "仅白化权重"),
        ("whiten", "两者都白化"),
    ]
):
    box(38 + 241 * i, 514, 229, 90, pale)
    txt(54 + 241 * i, 541, lab, 13, grey)
    txt(54 + 241 * i, 584, f"{v.at['final_'+k,'risk']:.3f}", 25, teal if i < 2 else rust, True)
band(
    "白化减少了少数近邻被反复选中的现象，却降低了预测能力。只改余弦权重时，下降最明显。",
    "后续拆分属于探索性对照。所有方法都取最近 8 个 B 状态，对目标 token 不同的近邻计入余弦，总和除以 8。",
)
p.showPage()
head(
    3,
    "FAILURE CASES",
    "12B 在什么情况下会判错？",
    "12B 是局部近邻打分。8 个近邻都支持旧词时，分数直接变成零。它无法预知更远的训练样本如何通过共享参数影响旧记忆。",
)
title(147, "01    一个真实的反例")
txt(
    36,
    180,
    "DialogSum，种子 103，第一批 B，预测第 1 位。同一模型下的两个旧摘要给出了相反的结果。样本编号从 0 开始。",
    13,
    grey,
)
xs = [48, 417, 639, 976]
row(223, xs, ["旧样本", "8 个近邻中的同词数", "12B 风险分", "训练 B 后的贪心结果"], True)
r = read("examples").iloc[0]
for i, (label, name) in enumerate([("wrong", "首位出错"), ("correct", "首位仍然正确")]):
    row(
        261 + i * 36,
        xs,
        [
            str(int(r[label + "_item"])),
            str(int(r[label + "_support"])),
            f"{r[label+'_score']:.3f}",
            name,
        ],
        i=i,
    )
title(358, "02    全部到达该位置的预测中，旧词有没有得到支持？")
row(400, xs, ["旧词在 B 中的情况", "位置观测数", "首错数", "该位置首错率"], True)
g = read("failure").query("section=='all' & group=='support'").set_index("level")
for i, (k, l) in enumerate(
    [
        ("absent", "B 里完全没有这个词"),
        ("outside8", "B 有这个词，8 个近邻都没选到"),
        ("partial", "有 1 到 7 个近邻支持"),
        ("all8", "8 个近邻全部支持"),
    ]
):
    z = g.loc[k]
    row(439 + 37 * i, xs, [l, f"{int(z.n):,}", f"{int(z.failed):,}", pc(z.rate)], i=i)
txt(
    37,
    597,
    "同一条旧摘要可以贡献多个位置。这里是分组描述，词频、位置和原先的掌握程度都可能影响分组。",
    12,
    grey,
)
band(
    "控制相同目标词后，原版同位置 AUC 为 0.603，第 11 层为 0.636，旧词本身的 NLL 为 0.678。",
    "此处使用全部 8 个种子，5,312 个同词配对。只看局部冲突会漏掉原模型本就没有把握的词。",
)
p.showPage()
p.save()
with pymupdf.open(file) as dest:
    for i, name in enumerate(["layers", "projection", "failures"]):
        dest[i].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(D / (name + ".png"))
