"""Render the Chinese research brief with vector charts from audited numeric data."""

import re, os
from pathlib import Path
import numpy as np, pandas as pd, pymupdf
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

D = Path(__file__).resolve().parent


def read(n):
    return pd.read_csv(D / (n + ".csv"))


summary = read("summary")
paired = read("paired")
relative = read("relative")
positions = read("positions")
cues = read("cue")


def get(arm, m="extended", t=32, s="all", group="learned"):
    return summary.query("arm==@arm & model==@m & source==@s & step==@t & subset==@group").iloc[0]


def delta(a, b, k, m="extended", group="learned", t=32):
    return paired.query(
        "model==@m & left==@a & right==@b & metric==@k & subset==@group & source=='all' & step==@t"
    ).iloc[0]


def pct(v, d=1):
    return f"{v:.{d}%}"


def pp(v):
    return f"{v*100:+.1f}"


def ci(z, k=100):
    return f"[{z.lo*k:+.1f}, {z.hi*k:+.1f}]" if k == 100 else f"[{z.lo:+.2f}, {z.hi:+.2f}]"


def ctr(z, k=100):
    return (pp(z["mean"]) if k == 100 else f"{z['mean']:+.2f}") + "  " + ci(z, k)


for key, name in [
    ("Z", "droid/DroidSansFallbackFull"),
    ("R", "dejavu/DejaVuSans"),
    ("B", "dejavu/DejaVuSans-Bold"),
]:
    fm.registerFont(TTFont(key, "/usr/share/fonts/truetype/" + name + ".ttf"))
W, H = 1030, 752
file = D / "Shallow-Forget-Prompt-Response.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 09 | 什么会让旧答案在开头出错？")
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
palette = {
    "replay": muted,
    "conflict": rust,
    "alias": teal,
    "fresh": navy,
    "change32": "328F98",
    "keep4": teal,
    "rotated": "605D83",
    "exposed": teal,
    "heldout": navy,
    "foreign": rust,
    "crossfresh": rust,
}
labels = {
    "replay": "原提示 · 原答案",
    "conflict": "原提示 · 新答案",
    "alias": "新提示 · 原答案",
    "fresh": "新提示 · 新答案",
    "change32": "换前半提示",
    "keep4": "保留答案前 4 位",
    "rotated": "新提示 · 错配答案",
    "exposed": "该条答案参与训练",
    "heldout": "该条答案未参与",
    "foreign": "跨来源提示 · 原答案",
    "crossfresh": "跨来源新配对",
}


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
        ("B" if b else "R", z) if z[0] in "·—→" or z[0].isascii() else ("Z", z)
        for z in re.findall(r"[\x00-\x7f·—→]+|[^\x00-\x7f·—→]+", str(s))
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
    txt(36, 34, "SHALLOW FORGET     /     09       +       " + s, 11, teal, True)
    txt(994, 34, "PYTHIA-160M      /      24 DEC 2026", 11, grey, True, "r")
    txt(36, 76, title, 26, ink, True)
    txt(36, 106, sub, 13.4, grey)
    rule(36, 712, 994, 712)
    txt(
        36,
        734,
        "提示与答案的配对实验    /    64 个输入词元   +   固定摘要提示   +   16 个答案词元     ·     同一组内从相同旧模型出发",
        11,
        grey,
    )
    txt(994, 734, f"{i:02d}    /    08", 11, teal, True, "r")


def band(title, desc):
    box(36, 634, 958, 63, pale)
    box(36, 634, 4, 63, teal)
    txt(52, 659, title, 14, ink, True)
    txt(52, 683, desc, 12, grey)


def legend(x, y, c, t):
    box(x, y - 11, 13, 11, c)
    txt(x + 19, y, t, 12, grey)


def metricbars(x, y, w, series, title, metric, cap, percent=True, lab=True, step=36):
    txt(x, y, title, 15, ink, True)
    start = x + (142 if lab else 0)
    scale = (w - 62 - (start - x)) / cap
    for j, (name, k, val) in enumerate(series):
        yy = y + 21 + j * step
        if lab:
            txt(x, yy + 12, name, 12.3, ink)
        v = val[metric]
        box(start, yy, scale * cap, 15, pale)
        box(start, yy, scale * v, 15, palette[k])
        txt(start + scale * v + 6, yy + 12, pct(v) if percent else f"{v:.2f}", 12, palette[k], True)


def section(y, t):
    txt(36, y, t, 16, ink, True)


def textrow(y, items, xs, header=False):
    if header:
        box(36, y - 21, 958, 31, navy)
    for j, (s, x) in enumerate(zip(items, xs)):
        txt(x, y, s, 12.7, white if header else ink, header or j == 0, "l" if j == 0 else "r")


def page():
    p.showPage()


n = int(get("alias").n)


def series(keys):
    return [(labels[k], k, get(k)) for k in keys]


all4 = ["replay", "conflict", "alias", "fresh"]
head(
    1,
    "FACTORIAL TEST",
    "新提示配旧答案，首位更常出现 KL 峰值。它也更常出错吗？",
    f"主实验只看学习 A 后能逐字复现的 {n:,} 条旧摘要。每条分别经历四种训练，32 步后回到原提示测试原答案。",
)
section(149, "01    同一批旧答案，两个不同的判断标准")
ser = series(all4)
metricbars(38, 190, 530, ser, "首词是 16 个位置中 KL 最大的比例", "peak1", 0.65)
metricbars(608, 190, 381, ser, "首词贪心生成出错的比例", "bad1", 0.65, lab=False)
rule(36, 363, 994, 363)
section(400, "02    分开看首词本身、后续位置和整条记忆")
xs = [50, 288, 445, 622, 808, 977]
textrow(
    444,
    ["训练配对", "首词 KL", "后 15 位 KL 总和", "首词 KL 占比", "正确首词概率", "16 位全对"],
    xs,
    True,
)
for i, k in enumerate(all4):
    v = get(k)
    y = 483 + i * 34
    if i % 2 == 0:
        box(36, y - 20, 958, 30, pale)
    textrow(
        y, [labels[k], f"{v.kl1:.2f}", f"{v.rest:.2f}", pct(v.share1), pct(v.p_after), pct(v.exact)], xs
    )
txt(
    38,
    612,
    f"训练 B 前正确首词的平均概率为 {pct(get('alias').p_before)}。KL 单位为 nat。首词指答案第一个 token。首词 KL 占比先逐条计算再平均。",
    12,
    grey,
)
z = delta("alias", "fresh", "peak1")
u = delta("alias", "fresh", "bad1")
band(
    f"新提示下保留原答案，相对换成新答案，首位峰值率变化 {pp(z['mean'])} 个百分点，首位错误率变化 {pp(u['mean'])} 个百分点。",
    f"两项差值的配对 95% 区间分别为 {ci(z)} 和 {ci(u)} 个百分点。峰值反映相对排名，首错反映能否正确生成。",
)
page()
head(
    2,
    "PROMPT INTERVENTION",
    "新提示配原答案，变化集中在开头的原因是什么？",
    "对照组用同一批新提示和它们原生的新答案。先比较绝对 KL，再检验是否因为后续词元得到更多保护，首位才更突出。",
)
section(146, "01    相对新提示、新答案对照，保留了多少 KL？")
legend(702, 146, teal, "首词")
legend(804, 146, navy, "第 2 至 16 位合计")
for i, (a, b, lab) in enumerate(
    [
        ("alias", "fresh", "对比原生新配对"),
        ("alias", "rotated", "对比循环错配的新答案"),
        ("exposed", "heldout", "混合训练中交换是否复用原答案"),
    ]
):
    y = 176 + 58 * i
    txt(38, y + 20, lab, 13, ink)
    for j, (k, col) in enumerate([("front_KL_ratio", teal), ("tail_KL_ratio", navy)]):
        v = relative.query(
            "model=='extended' & step==32 & subset=='learned' & left==@a & right==@b & metric==@k"
        ).iloc[0]
        yy = y + 21 * j
        box(306, yy, 416, 14, pale)
        box(306, yy, 416 * v.estimate, 14, col)
        txt(790, yy + 12, pct(v.estimate), 12, col, True, "r")
        txt(982, yy + 12, f"[{v.lo:.1%}, {v.hi:.1%}]", 12, col, False, "r")
txt(
    38,
    363,
    "100% 表示与对照的平均 KL 相同。比值越小，该部分的分布变化越小。右侧括号为按种子配对重抽的 95% 区间。",
    12,
    grey,
)
rule(36, 384, 994, 384)
section(419, "02    在一半新提示上复用原答案，再对调分组")
txt(
    38,
    449,
    "每轮随机分配 32 条新提示配对应的原答案，另外 32 条保留新答案。从同一模型重启并反转分组。同一条旧摘要因此能与自身比较。",
    13,
    grey,
)
xs = [49, 355, 518, 677, 822, 978]
textrow(
    492,
    ["混合训练中的旧答案", "首词 KL", "后 15 位 KL", "首位峰值率", "首位错误率", "整条全对"],
    xs,
    True,
)
for j, k in enumerate(["exposed", "heldout"]):
    v = get(k)
    textrow(
        531 + j * 37,
        [labels[k], f"{v.kl1:.2f}", f"{v.rest:.2f}", pct(v.peak1), pct(v.bad1), pct(v.exact)],
        xs,
    )
z = delta("exposed", "heldout", "bad1")
u = delta("exposed", "heldout", "peak1")
txt(
    38,
    608,
    "该实验保持两类样本的数量相同。每次对调都会改变其他样本的分配，因此估计的是在这种混合训练下复用旧答案的平均效果。",
    12,
    grey,
)
band(
    f"复用该条原答案时，首位错误率变化 {ctr(z)} 个百分点，首位峰值率变化 {ctr(u)} 个百分点。",
    "这里比较的旧提示都没有出现在新训练中。即使首词更突出，也要检查其绝对 KL 和错误率，才能判断首词受到的损害。",
)
page()
head(
    3,
    "RESPONSE INTERVENTION",
    "将答案分叉点从第 1 位移到第 5 位",
    "保持原提示不动。一次换掉整个答案，另一次保留旧答案前四位、只换后十二位。两次均使用同一条新答案作为替换来源。",
)
v = get("conflict", group="shift")
w = get("keep4", group="shift")
txt(
    36,
    145,
    f"仅看分叉点确实由第 1 位变成第 5 位的 {int(v.n):,} 条。第 5 位首错率由 {pct(v.bad5)} 升至 {pct(w.bad5)}。",
    14,
    ink,
    True,
)
for j, (k, title) in enumerate([("first", "首次贪心出错的位置"), ("kl", "各位置的平均 KL（nat）")]):
    y = 182 + j * 204
    section(y, title)
    legend(648, y, rust, "第 1 位分叉")
    legend(817, y, teal, "第 5 位分叉")
    prof = positions.query("subset=='shift' & arm in ['conflict','keep4']")
    cap = np.ceil(prof[k].max() * 10) / 10 if j == 0 else np.ceil(prof[k].max() * 2) / 2
    for h in [0, 0.5, 1]:
        yy = y + 154 - h * 117
        rule(97, yy, 994, yy)
        txt(84, yy + 4, pct(h * cap, 0) if not j else f"{h*cap:.2f}", 11, grey, False, "r")
    for i in range(16):
        x = 123 + 56 * i
        for u, arm in enumerate(["conflict", "keep4"]):
            num = prof[prof.arm == arm].iloc[i][k]
            height = num * 117 / cap
            xx = x - 17 + 18 * u
            box(xx, y + 154 - height, 16, height, palette[arm])
            if i == (0 if u == 0 else 4):
                txt(
                    xx + 8,
                    y + 147 - height,
                    pct(num) if not j else f"{num:.2f}",
                    11,
                    palette[arm],
                    True,
                    "c",
                )
        txt(x, y + 173, i + 1, 11, ink, i in (0, 4), "c")
txt(
    36,
    602,
    f"第 1 位分叉时，第 1 位是 KL 峰值的比例为 {pct(v.peak1)}。改到第 5 位分叉后，第 5 位是峰值的比例为 {pct(w.peak5)}。",
    13,
    grey,
)
repl = (
    read("replacement").query("model=='extended' & step==32 & arm=='conflict' & subset=='first'").iloc[0]
)
band(
    f"整段换答案且首词不同时，{int(repl.at_div):,} 条一开始就出错，其中 {int(repl.adopted):,} 条改答新首词（{pct(repl.adopted_if_error)}）。",
    "此处统计所有首词不同的配对。上图按首次贪心偏离计，下图始终给正确前缀。后续 KL 因此不受前面生成错误的直接影响。",
)
page()
head(
    4,
    "CUE SPECIFICITY",
    "原提示更难唤起答案，还是新提示也学会了它？",
    "保持答案 Y 不变，用新提示 Q 训练。分别在旧提示 P、新提示 Q 和不参与训练的同来源提示 W 下，读取同一个旧首词的概率。",
)
section(149, "01    换掉多少提示，旧答案的开头会受到多大影响？")
xs = [50, 290, 415, 566, 710, 849, 978]
textrow(
    193,
    ["替换内容", "旧首词概率", "首词 KL", "首位峰值率", "首位错误率", "后续正确率", "整条全对"],
    xs,
    True,
)
for i, (k, label) in enumerate(
    [("replay", "不替换"), ("change32", "替换前 32 位"), ("alias", "替换全部 64 位")]
):
    v = get(k)
    y = 236 + i * 42
    if i != 1:
        box(36, y - 22, 958, 32, pale)
    textrow(
        y,
        [
            label,
            pct(v.p_after),
            f"{v.kl1:.2f}",
            pct(v.peak1),
            pct(v.bad1),
            pct(v.target_rest),
            pct(v.exact),
        ],
        xs,
    )
txt(
    36,
    357,
    "后续正确率在第 2 至 16 位提供正确前缀后计算。替换前半段时保留靠近摘要的 32 位，实际改动还取决于新旧片段的重合。",
    12,
    grey,
)
rule(36, 379, 994, 379)
section(415, "02    完全换提示后，三个提示下的首词概率变化")


def cue(k):
    return cues.query("model=='extended' & arm=='alias' & metric==@k").iloc[0]


scale = 595
x0 = 715
for i, (k, label, sign) in enumerate(
    [("drop", "旧提示 P", -1), ("q_gain", "训练过的新提示 Q", 1), ("w_gain", "未训练提示 W", 1)]
):
    row = cue(k)
    v = sign * row.estimate
    y = 456 + 50 * i
    txt(42, y + 4, label, 13, ink)
    color = rust if i == 0 else teal if i == 1 else muted
    box(x0 + min(v, 0) * scale, y - 9, max(0.2, abs(v) * scale), 18, color)
    txt(986, y + 4, pp(v) + " 个百分点", 13, color, True, "r")
rule(x0, 435, x0, 576, ink)
q = cue("q_over_w")
txt(
    36,
    604,
    f"新提示 Q 比未训练提示 W 多增加 {q.estimate*100:.1f} 个百分点，配对 95% 区间为 {ci(q)}。该差值用于扣除旧首词在无关提示下的普遍变化。",
    12.5,
    grey,
)
rt = read("routing").query("model=='extended' & arm=='alias' & source=='all'").iloc[0]
band(
    f"旧提示下首词出错的 {int(rt.p_miss):,} 条里，{int(rt.q_only):,} 条在新提示下能答对首词，另 {int(rt.neither):,} 条两边都答错。",
    "新旧提示的得分差缩小，可能是旧提示的概率下降，也可能是新提示的概率上升。新提示下答对首词并不保证完整答案已学会。",
)
page()
head(
    5,
    "SOURCE CHECK",
    "回到 Report 5，拆开数据来源和提示身份",
    "本页使用 Report 5 的 Pythia-160M，学习 A 160 步后有 488 条完全掌握。与前四页延长 A 训练的 1,855 条分开统计。",
)
section(147, "01    原始实验的同来源与跨来源差异")
support = read("support")
xs = [49, 395, 515, 670, 823, 979]
textrow(
    191,
    ["原本全对的摘要", "不同 A 数", "配对数", "同来源首位错误", "跨来源首位错误", "差值（百分点）"],
    xs,
    True,
)
for i, (k, name) in enumerate(
    [
        ("all", "所有配对"),
        ("absent_both", "两边都没用旧首词开头"),
        ("present_same_only", "只有同来源用过旧首词开头"),
    ]
):
    v = support.query("subset=='learned' & condition==@k & metric=='bad1'").iloc[0]
    y = 234 + i * 41
    if i != 1:
        box(36, y - 22, 958, 32, pale)
    textrow(
        y, [name, str(int(v["items"])), f"{int(v.pairs):,}", pct(v.same), pct(v.cross), pp(v.gap)], xs
    )
txt(
    36,
    354,
    "每条 A 分别与三个跨来源分支配对。后两行只列两个首词重合子组，按配对计，不能将分组差值直接解释为首词复用的因果效应。",
    12,
    grey,
)
rule(36, 378, 994, 378)
section(414, "02    将 B 的答案固定为 Y，只换提示的来源")
textrow(
    456, ["固定训练的旧模型", "首词 KL", "后 15 位 KL", "首位峰值率", "首位错误率", "整条全对"], xs, True
)
for i, k in enumerate(["fresh", "crossfresh", "alias", "foreign"]):
    v = get(k, "fixed")
    y = 495 + i * 31
    if i % 2 == 0:
        box(36, y - 20, 958, 28, pale)
    textrow(
        y,
        [
            {
                "fresh": "同来源新提示和新答案",
                "crossfresh": "跨来源新提示和新答案",
                "alias": "同来源新提示和旧答案",
                "foreign": "跨来源新提示和旧答案",
            }[k],
            f"{v.kl1:.2f}",
            f"{v.rest:.2f}",
            pct(v.peak1),
            pct(v.bad1),
            pct(v.exact),
        ],
        xs,
    )
z = delta("foreign", "alias", "bad1", "fixed")
q = read("source_contrast").query("step==32 & source=='all' & subset=='learned' & metric=='bad1'").iloc[0]
band(
    f"跨来源的首位错误率增幅从 {pp(q.natural_gap)} 降至 {pp(q.fixed_Y_gap)} 个百分点，差值 {pp(q.difference)} 个百分点，95% 区间 {ci(q)}。",
    "第二张表采用预先选定的四个循环方向，CNN/DM → XSum → DialogSum → arXiv → CNN/DM。上表包括十二种跨来源组合。",
)
page()
head(
    6,
    "REPLICATION",
    "哪些结果能跨来源、跨训练步数复现？",
    "主实验按来源列出所有原本全对的旧摘要。变化量均使用同一批 A 的配对比较，负值表示左边条件低于右边条件。",
)
section(147, "01    新提示配旧答案，减去同一新提示配原生新答案")
xs = [50, 244, 433, 606, 771, 979]
textrow(
    188,
    ["旧任务来源", "条数", "首位峰值率变化", "首位错误率变化", "首词 KL 变化", "后 15 位 KL 变化"],
    xs,
    True,
)
for i, (s, lab) in enumerate(
    zip(["cnn", "xsum", "dialog", "arxiv", "all"], ["CNN/DM", "XSum", "DialogSum", "arXiv", "全部"])
):
    a = get("alias", s=s)
    f = get("fresh", s=s)
    y = 225 + 32 * i
    if i % 2 == 0:
        box(36, y - 20, 958, 28, pale)
    textrow(
        y,
        [
            lab,
            str(int(a.n)),
            pp(a.peak1 - f.peak1),
            pp(a.bad1 - f.bad1),
            f"{a.kl1-f.kl1:+.2f}",
            f"{a.rest-f.rest:+.2f}",
        ],
        xs,
    )
section(403, "02    同一比较随新任务训练步数的变化")
for i, t in enumerate([1, 8, 32]):
    y = 441 + i * 31
    a = get("alias", t=t)
    f = get("fresh", t=t)
    textrow(
        y,
        [
            str(t) + " 步",
            str(int(a.n)),
            pp(a.peak1 - f.peak1),
            pp(a.bad1 - f.bad1),
            f"{a.kl1-f.kl1:+.2f}",
            f"{a.rest-f.rest:+.2f}",
        ],
        xs,
    )
rule(36, 525, 994, 525)
for i, line in enumerate(
    [
        "比例差按百分点计，KL 差按 nat 计。汇总按旧摘要等权。四来源各有 8 组，每组 64 条 A 和 64 条 B，后者学习率为 0.00002。",
        "每种配对使用同一起点、新建 AdamW、相同的抽样顺序和 16 条批量。只监督 16 个答案词元。所有分支都在原始 P 下评价旧答案 Y。",
        "首错是首次偏离参考答案的贪心位置。此前生成和参考前缀相同，故可用给定正确前缀的首次错误确定。KL 从学完 A 的分布指向更新后分布。",
    ]
):
    txt(36, 554 + 26 * i, line, 12.5, grey)
band(
    "区间按 8 个种子整体配对重抽，保留来源和分支的相关性。各步共享训练轨迹，多个比较未做校正。",
    "换提示配原答案是人为干预，答案在新文章下可能不合语义。这里测量逐字记忆和输出分布，未测量等义改写或唯一的内部存储机制。",
)
page()
head(
    7,
    "WITHIN ANSWER",
    "同一条记忆会随提示改动而逐步受损吗？",
    "所有条件都训练旧答案。依次替换原文的 0、32、64 个位置。上表逐条比较三个结果，下表检验新旧提示之间有无竞争迹象。",
)
patterns = read("dose")
section(145, "01    平均值上升，逐条看也如此吗？")
xs = [50, 423, 620, 802, 973]
textrow(187, ["受损指标", "完全替换高于原样重练", "三档严格递增", "三档严格递减", "其余情况"], xs, True)
for i, (key, label) in enumerate(
    [("kl1", "首词 KL"), ("drop", "正确首词的概率损失"), ("share1", "首词 KL 占比")]
):
    v = patterns[patterns.metric == key].set_index("pattern").estimate
    y = 229 + 37 * i
    if i != 1:
        box(36, y - 20, 958, 30, pale)
    textrow(
        y,
        [
            label,
            pct(v.end_above_start),
            pct(v.strict_rise),
            pct(v.strict_fall),
            pct(1 - v.strict_rise - v.strict_fall),
        ],
        xs,
    )
txt(
    37,
    341,
    "严格递增要求每次加大替换量，受损指标都变大。其余情况包括中间档最高、最低或出现并列。第二列只比较两个端点。",
    12,
    grey,
)
rule(36, 365, 994, 365)
section(401, "02    新提示越能唤起旧首词，原提示受损越重吗？")
txt(
    37,
    431,
    "用新提示 Q 下旧首词的概率增量，减去无关提示 W 下的增量，衡量新提示学到了多少。这个量不含旧提示 P 的得分。",
    13,
    grey,
)
sp = read("specificity")
xs = [50, 508, 739, 975]
textrow(474, ["同一来源、种子内的秩相关", "与首词 KL", "与首词概率损失", "与首词 KL 占比"], xs, True)
for i, (key, label) in enumerate(
    [
        ("alias", "训练新提示和原答案"),
        ("alias_vs_replay", "再扣除原样重练的变化"),
        ("exposed_vs_heldout", "混合实验中复用减去未复用"),
    ]
):
    g = sp[sp.test == key].set_index("metric")
    y = 511 + 36 * i
    if i != 1:
        box(36, y - 20, 958, 30, pale)
    textrow(
        y,
        [label] + [f"{g.loc[m].estimate:+.2f}   {ci(g.loc[m],1)}" for m in ["kl1", "drop", "share1"]],
        xs,
    )
txt(
    37,
    615,
    "表内按各组样本数加权，方括号为 95% 区间。正相关才符合「新提示学得越好，旧提示损失越大」的简单竞争预期。",
    12,
    grey,
)
band(
    "改动更多提示会推高平均首词 KL，但单条记忆的变化经常偏离这一顺序。",
    "探索性检验。相同首词可能同时容易在两个提示下生成。提示替换长度、语义距离和内部关联强度并不等价。",
)
page()

head(
    8,
    "LEARNING CHECK",
    "训练了新配对，模型到底学会了多少？",
    "先区分训练时看过、首词能答对、16 位全部答对。所有分支都固定为 32 步，因此学习程度可以不同。",
)
section(148, "01    在各自训练过的提示下，检查各自被要求生成的答案")
xs = [48, 381, 550, 750, 974]
textrow(190, ["训练配对", "首位答对", "逐位正确率", "16 位全对", "回到 P 仍能答对 Y"], xs, True)
for i, k in enumerate(["replay", "conflict", "keep4", "change32", "alias", "fresh", "rotated"]):
    v = get(k)
    y = 226 + i * 34
    if i % 2 == 0:
        box(36, y - 20, 958, 30, pale)
    textrow(y, [labels[k], pct(v.b_right1), pct(v.b_acc), pct(v.b_learned), pct(v.exact)], xs)
txt(
    37,
    466,
    "逐位正确率给定正确前缀。最后一列测试旧提示和旧答案。分母固定为原先能完整复现旧答案的 1,855 条，不按新任务是否学会筛选。",
    12,
    grey,
)
rule(36, 486, 994, 486)
section(521, "02    怎么读这组实验")
for i, s in enumerate(
    [
        "P 是旧文档，Y 是它的旧摘要。Q 是另一篇文档，Z 是这篇新文档的原生摘要。同来源的文档仍然可以完全不同。",
        "原样重练也会导致少量首位错误。无更新时，纳入主分析的所有旧答案都能完整复现，所有位置的 KL 都为零。",
        "学习 A 的 160 步之后，主实验再加训至 64 条里至少 58 条全对，或达到额外 400 步上限。未达标的一组也保留。",
    ]
):
    txt(36, 551 + i * 27, s, 12.5, grey)
band(
    "这些结果描述固定训练预算下的干扰。即使模型尚未学会整个新答案，也可能已经破坏旧答案。",
    "进一步检验可以预先指定多个训练预算，比较两类替换在新任务达到相近掌握率时，旧提示的首位错误率是否仍有差异。",
)
page()

p.save()
with pymupdf.open(file) as doc:
    for i, k in enumerate(
        ["factorial", "decomposition", "divergence", "cue", "sources", "replication", "dose", "learning"]
    ):
        doc[i].get_pixmap(matrix=pymupdf.Matrix(1.55, 1.55)).save(D / (k + ".png"))
