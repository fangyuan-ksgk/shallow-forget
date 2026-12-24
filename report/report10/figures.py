"""Chinese PDF. All numerical panels read the replay tables."""

import re
from pathlib import Path
import numpy as np, pandas as pd, pymupdf
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

D = Path(__file__).resolve().parent


def data(n):
    return pd.read_csv(D / (n + ".csv"))


def tab(n):
    return data(n).query("source=='all' and branch=='all'").set_index(["model", "subset", "metric"])


L = tab("localization")
R = tab("matched")
B = tab("paired_B")
C = data("controls").set_index(["model", "condition", "metric"])
P = data("permutation").set_index(["subset", "metric"])
for key, name in [
    ("Z", "droid/DroidSansFallbackFull"),
    ("R", "dejavu/DejaVuSans"),
    ("B", "dejavu/DejaVuSans-Bold"),
]:
    fm.registerFont(TTFont(key, "/usr/share/fonts/truetype/" + name + ".ttf"))
W, H = 1030, 752
file = D / "Shallow-Forget-Position-Controls.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 10 | 首位偏向与 A–B 冲突拥挤度")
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
    txt(36, 34, "SHALLOW FORGET     /     10       +       " + s, 11, teal, True)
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
    txt(994, 734, f"{i:02d}    /    04", 11, teal, True, "r")


def band(title, desc):
    box(36, 634, 958, 63, pale)
    box(36, 634, 4, 63, teal)
    txt(52, 659, title, 14, ink, True)
    txt(52, 683, desc, 12, grey)


def legend(x, y, c, t):
    box(x, y - 11, 13, 11, c)
    txt(x + 19, y, t, 12, grey)


names = {
    "prefix": "#2   前缀相似度",
    "A8": "#12   A 内拥挤度",
    "FFN_last": "#15   前馈重叠度",
    "conflict8": "#12B   A–B 冲突拥挤度",
    "NLL": "旧答案不确定性（NLL）",
    "rare_B": "旧词在 B 中的稀有度",
    "AB8": "A–B 近邻相似度",
    "FFN_early": "前馈重叠度 · 第 4 层",
    "FFN_middle": "前馈重叠度 · 第 8 层",
}
keys = ["prefix", "A8", "FFN_last", "conflict8"]


def row(y, xs, cells, title=False, i=0):
    if title or i % 2 == 0:
        box(36, y - 22, 958, 32, navy if title else pale)
    for j, (x, s) in enumerate(zip(xs, cells)):
        txt(x, y, s, 13, white if title else ink, title or j == 0, "r" if j else "l")


def pc(v):
    return f"{v:.1%}"


def title(y, s):
    txt(36, y, s, 16, ink, True)


def interval(z):
    return f"[{z.lo:.3f}, {z.hi:.3f}]"


def percentage(z):
    return f"{z.accuracy:.1%}   [{z.lo:.1%}, {z.hi:.1%}]"


head(
    1,
    "POSITION BIAS",
    "前缀相似度和前馈重叠度，都偏向第一个 token",
    "复查 Report 8 的 125 条原本全对、学完 B 后出错的新闻摘要。66 条在首位出错，所以固定猜首位能命中 52.8%。",
)
title(153, "01    算法有多常选第 1 位？")
legend(626, 151, navy, "预测第 1 位")
legend(803, 151, rust, "真实首位错误率")
for i, k in enumerate(keys):
    v = L.loc["class", "all", k]
    y = 192 + 42 * i
    txt(40, y + 5, names[k], 14, ink, True)
    box(270, y - 10, 635, 20, pale)
    box(270, y - 10, 635 * v.choose_start, 20, teal if k == "conflict8" else navy)
    txt(978, y + 6, pc(v.choose_start), 14, ink, True, "r")
x = 270 + 635 * 0.528
rule(x, 169, x, 338, rust, 2)
rule(36, 357, 994, 357)
title(395, "02    保留位置偏好，打乱预测与样本的对应关系")
xs = [50, 372, 526, 679, 818, 977]
row(
    439,
    xs,
    ["训练 B 前的指标", "命中条数", "实际命中率", "打乱后期望", "超出百分点", "校正后 p 值"],
    True,
)
for i, k in enumerate(keys):
    v = L.loc["class", "all", k]
    row(
        477 + i * 35,
        xs,
        [
            names[k],
            f"{int(v.hits)} / 125",
            pc(v.top1),
            pc(v.null),
            f"{v.excess*100:+.1f}",
            f"{P.loc['all',k].holm:.3f}",
        ],
        i=i,
    )
txt(
    36,
    614,
    "在每次训练内部重新分配真实首错位置。期望值由位置频率精确计算。单侧置换检验共抽 49,999 次，按两页 8 项比较做 Holm 校正。",
    12,
    grey,
)
band(
    "前馈重叠度选中首位 114 次。它命中了 63 条，同样的位置偏好随机分配也预计能命中 60.3 条。",
    "四项指标都没超过固定猜首位的 66 条。这个比较只能说明原始命中率容易受到位置影响，后续位置仍值得单独检查。",
)
p.showPage()
head(
    2,
    "AFTER TOKEN ONE",
    "把第 1 位从候选里也删掉，会发生什么？",
    "只看首词正确、后面才出错的 59 条。每个指标都重新从第 2 到第 16 位中选一个位置。这个条件在实际预测前通常未知。",
)
title(148, "01    后续首错定位")
legend(589, 147, muted, "打乱后期望")
legend(784, 147, teal, "实际命中率")
for i, k in enumerate(keys):
    v = L.loc["class", "later", k]
    y = 199 + i * 62
    txt(38, y + 5, names[k], 14, ink, True)
    for j, (n, color) in enumerate([(v.null, muted), (v.top1, teal)]):
        x = 264 + n * 1560
        yy = y + j * 20 - 15
        box(264, yy, x - 264, 14, color)
        txt(x + 8, yy + 12, pc(n), 12, color, True)
    pval = P.loc["later", k].holm
    txt(977, y - 2, f"{int(v.hits)} / 59", 14, ink, True, "r")
    txt(977, y + 18, ("p < 0.001" if pval < 0.001 else f"p = {pval:.3f}"), 12, grey, False, "r")
rule(36, 439, 994, 439)
title(474, "02    为什么之前看到的 A 内拥挤度只有 1.69%？")
for j, s in enumerate(
    [
        "之前只限制了样本。算法仍可选首位，59 条里有 53 条的最高分仍在首位，最终只命中 1 条。",
        "本次同时限制候选位置。每条都只比较第 2 至 16 位，A 内拥挤度命中 18 条，随机分配预测位置预计命中 5.4 条。",
        "前缀相似度命中 12 条，也高于打乱后的期望。前馈重叠度命中 9 条，差距在这批样本上仍不确定。",
    ]
):
    txt(38, 517 + j * 39, s, 13.5, ink)
band(
    "A 内拥挤度和前缀相似度保留了一部分后续定位能力。",
    "这里只能评价已知首词正确时的条件预测。新闻样本较少，部分文章跨训练重复，置换检验应视为探索性证据。",
)
p.showPage()
head(
    3,
    "MATCHED RISK",
    "固定位置后，谁能识别更容易出错的记忆？",
    "四来源加训版 Pythia-160M。1,855 条原本全对的旧摘要各遇到两批新数据。比较同一模型、同一批 B、相同位置上尚未出错的两条摘要。",
)
title(147, "01    同一位置，一条在这里首次出错，另一条仍然正确")
txt(
    36,
    177,
    "分数越高代表预测风险越大。AUC 为出错样本分数更高的比例，平分计半。共 79,111 对，配对共享样本，区间按 8 个种子整组重抽。",
    12.6,
    grey,
)


def xx(v):
    return 282 + (v - 0.45) * 1260


for v in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
    rule(xx(v), 220, xx(v), 459, rust if v == 0.5 else linec, 1.3 if v == 0.5 else 1)
    txt(xx(v), 210, f"{v:.2f}", 11, grey, False, "c")
for i, k in enumerate(keys[:3] + ["AB8", "NLL", "rare_B", "conflict8"]):
    v = R.loc["m160", "all", k]
    y = 236 + i * 35
    c = teal if k == "conflict8" else navy
    txt(40, y + 4, names[k], 13, c, True)
    rule(xx(v.lo), y, xx(v.hi), y, c, 2)
    dot(xx(v.auc), y, c, 5)
    txt(978, y + 5, f"{v.auc:.3f}   {interval(v)}", 13, c, True, "r")
rule(36, 482, 994, 482)
title(517, "02    新指标 #12B 如何打分？")
for j, s in enumerate(
    [
        "从 B 中找出与当前 A 预测状态余弦相似度最高的 8 个状态。若下一 token 与 A 相同，贡献记为零。若不同，贡献为余弦相似度。",
        "将 8 个贡献相加后除以 8。例如 6 个近邻与旧答案冲突，相似度均为 0.9，另外 2 个支持原答案，得分为 0.675。",
    ]
):
    txt(36, 554 + j * 35, s, 13, ink)
band(
    "同位置 AUC 达到 0.701。首位单独为 0.719，后 15 位合并为 0.676。",
    "跨来源有差异。CNN/DM 为 0.599，XSum 为 0.672，DialogSum 为 0.729，arXiv 为 0.809。各来源均在自己的训练组内配对。",
)
p.showPage()
head(
    4,
    "TOKEN & B CONTROLS",
    "冲突拥挤度有多少信息来自目标词本身？",
    "一个少见的旧词可能在 B 里很少得到支持。分别控制目标词身份、出现次数，再对完全相同的一条旧记忆交换两批 B。",
)
title(146, "01    逐步检查其他解释")
xs = [50, 407, 566, 715, 851, 975]
row(190, xs, ["比较条件", "配对数", "前缀相似度", "前馈重叠度", "旧词 NLL", "冲突拥挤度"], True)
for i, (k, name) in enumerate(
    [
        ("all", "只固定位置和训练组"),
        ("same_B_count", "再要求旧词在 B 出现次数相同"),
        ("same_token", "再要求预测的旧词完全相同"),
        ("same_support_count", "另按近邻中支持旧词的数量配对"),
    ]
):
    v = C.loc[("m160", k, slice(None)), :].reset_index().set_index("metric")
    row(
        230 + 35 * i,
        xs,
        [name, f"{int(v.pairs.iloc[0]):,}"]
        + [f"{v.loc[q].auc:.3f}" for q in ["prefix", "FFN_last", "NLL", "conflict8"]],
        i=i,
    )
txt(
    36,
    369,
    "后面三行分别在第一行基础上增加条件。子集不同，不能将行间差值直接归因为某个机制。旧词 NLL 衡量模型在学 B 前有多不确定。",
    12,
    grey,
)
rule(36, 391, 994, 391)
title(427, "02    同一条旧记忆，哪批 B 使它更早出错？")
txt(
    36,
    457,
    "两批 B 导致首错时间不同的 1,086 条。在较早的出错位置比较两个预先算好的分数，给高分的一批记为更危险。平分计半。",
    13,
    grey,
)
for i, k in enumerate(["prefix", "FFN_last", "conflict8", "rare_B"]):
    z = B.loc["m160", "all", k]
    x = 37 + (i % 2) * 485
    y = 505 + i // 2 * 53
    box(x, y - 23, 470, 36, pale)
    txt(x + 10, y, names[k], 13, ink, True)
    txt(x + 456, y, percentage(z), 13, teal, True, "r")
txt(
    36,
    604,
    "此检验用实际结局选比较位置，只测得分对不同 B 的区分能力。部署时仍需事先选出位置。方括号是按种子配对重抽的 95% 区间。",
    12,
    grey,
)
band(
    "固定旧词和位置后，冲突拥挤度仍有一定信号，但旧词本身的 NLL 更强。",
    "下一步可比较两个目标词频率完全一致、近邻是否支持旧词却不同的 B 批次，以检验局部冲突的因果作用。",
)
p.showPage()
p.save()
with pymupdf.open(file) as doc:
    for i, k in enumerate(["position", "later", "risk", "controls"]):
        doc[i].get_pixmap(matrix=pymupdf.Matrix(1.45, 1.45)).save(D / (k + ".png"))
