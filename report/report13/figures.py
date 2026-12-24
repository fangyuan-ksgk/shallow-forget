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
file = D / "Shallow-Forget-Prefix.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 13 | 给回开头后，还能自己写到最后吗？")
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
    txt(36, 34, "SHALLOW FORGET     /     13       +       " + s, 11, teal, True)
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
    txt(994, 734, f"{i:02d}    /    05", 11, teal, True, "r")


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


def data(k):
    return pd.read_csv(D / (k + ".csv"))


c = data("contrasts").set_index(["study", "comparison", "step", "metric", "k"]).sort_index()


def get(metric, k, study="grid", step=32, comp="source"):
    return c.loc[(study, comp, step, metric, k)]


def interval(r):
    return f"{100*r.delta:+.1f}  [{100*r.low:+.1f}, {100*r.high:+.1f}]"


def plot(x, y, w, h, ks, ys, colors, ticks, fmt=pc):
    def pt(k, v):
        return x + w * (k - ks[0]) / (ks[-1] - ks[0]), y + h - h * (v - ticks[0]) / (
            ticks[-1] - ticks[0]
        )

    for t in ticks:
        u, v = pt(ks[0], t)
        rule(x, v, x + w, v)
        txt(x - 10, v + 4, fmt(t), 11, grey, a="r")
    for k in ks:
        txt(pt(k, 0)[0], y + h + 19, k, 11, grey, a="c")
    for line, color in zip(ys, colors):
        prev = None
        for k, v in zip(ks, line):
            assert ticks[0] <= v <= ticks[-1], v
            q = pt(k, v)
            if prev:
                rule(*prev, *q, color, 2.3)
            dot(*q, color, 3.5)
            prev = q


def legends():
    legend(753, 145, teal, "同来源 B")
    legend(873, 145, rust, "跨来源 B")


head(
    1,
    "PREFIX RECOVERY",
    "给回第一个 token，约 3% 的遗忘案例能写对余下 15 位",
    "Pythia-160M 先学 A，再学 B 32 步。SAMSum、BillSum 和 PubMed 共 356 条已记住的 A 答案，每条分别接 1 个同来源和 2 个跨来源 B。",
)
title(146, "在已经忘掉的答案里，给回前 k 位后，模型独立写对整个后缀的比例")
legends()
ks = list(range(16))
plot(
    91,
    175,
    875,
    204,
    ks,
    [[get("rescue", k)[a] for k in ks] for a in ["left", "right"]],
    [teal, rust],
    [0, 0.2, 0.4, 0.6, 0.8],
)
txt(528, 423, "给回的正确 token 数 k    /    越往右，模型还需要自己写的部分越短", 12, grey, a="c")
xs = [51, 289, 463, 611, 804, 968]
row(461, xs, ["给回的前缀", "还需写对", "同来源", "跨来源", "跨减同，百分点", "95% 区间"], True)
for i, k in enumerate([1, 2, 4, 8]):
    q = get("rescue", k)
    row(
        496 + i * 35,
        xs,
        [
            f"前 {k} 位",
            f"{16-k} 位",
            pc(q.left),
            pc(q.right),
            f"{q.delta*100:+.1f}",
            f"[{q.low*100:+.1f}, {q.high*100:+.1f}]",
        ],
        i=i,
    )
band(
    "第 1 位答错更常见，但只补第 1 位就能完整恢复的情况很少。",
    "同来源救回 11 / 334，跨来源救回 21 / 688。分母是遗忘的 A 与 B 组合。同一个 A 的两个跨来源结果相关，区间按种子配对计算。",
)
p.showPage()
head(
    2,
    "DEFINITION",
    "第一个错词在哪里，和需要给到哪里，是两个问题",
    "一次性提供真实前缀，随后不再纠正。模型每一步选概率最高的 token，直到第 16 位。给定的部分从不计分。",
)
title(151, "示意例子  /  逐位给正确上下文时，模型在哪些位置仍会选错？")
for j in range(16):
    txt(215 + j * 34, 186, j + 1, 11, grey, a="c")
txt(824, 186, "纠正次数", 12, grey, a="c")
txt(939, 186, "最短前缀 k", 12, grey, a="c")
for i, (s, bad) in enumerate(
    [("只错在开头", [1]), ("只错在后面", [9]), ("开头和后面都错", [1, 9]), ("最后一位也错", [1, 16])]
):
    y = 216 + 40 * i
    txt(40, y, s, 13)
    for j in range(16):
        box(201 + j * 34, y - 17, 28, 23, rust if j + 1 in bad else "E0F0ED")
        if j + 1 in bad:
            txt(215 + j * 34, y, "x", 14, white, True, "c")
    txt(824, y, len(bad), 14, ink, True, "c")
    txt(939, y, max(bad) if max(bad) < 16 else "无非空解", 14, rust, True, "c")
rule(36, 362, 994, 362)
title(395, "三来源实测  /  B 训练 32 步")
xs = [50, 555, 735, 964]
row(434, xs, ["问题", "同来源", "跨来源", "分母"], True)
for i, (m, k, label, den) in enumerate(
    [
        ("at1", -1, "首位就偏离的比例", "全部已记住的 A"),
        ("single", -1, "只纠正首次偏离，就能完整恢复", "所有遗忘案例"),
        ("rescue", 1, "只给第 1 位，就能完整恢复", "所有遗忘案例"),
        ("first1", 1, "如果首位就错，给回首位后能完整恢复", "首位就错的案例"),
        ("tf", 1, "每一步都给正确上下文，后 15 位的单步准确率", "全部已记住的 A"),
    ]
):
    q = get(m, k)
    row(469 + 33 * i, xs, [label, pc(q.left), pc(q.right), den], i=i)
band(
    "最短前缀长度等于正确上下文下最后一个答错的位置。",
    "一旦余下每一位都能接对，贪心生成就会一直沿着原答案走。若第 16 位也错，给满 16 位就没有剩余内容可检验，因此不算恢复。",
)
p.showPage()
head(
    3,
    "TRAINING TIME",
    "第 8 步仍有的跨来源恢复优势，到第 32 步已看不到",
    "同一批三来源 A 与 B，固定给第 1 位。不同时间点的遗忘案例会变化，下面同时追踪同一条记忆的去向。",
)
title(150, "训练 B 的不同阶段  /  同来源与跨来源对照")
xs = [48, 290, 516, 736, 963]
row(
    193,
    xs,
    ["B 更新次数", "自由生成错误率", "只给首位的救回率", "救回率差和 95% 区间", "都忘时的救回率"],
    True,
)
for i, t in enumerate([1, 8, 32]):
    v = get("free_acc", -1, step=t)
    q = get("rescue", 1, step=t)
    u = get("both_lost", 1, step=t)
    row(
        236 + i * 44,
        xs,
        [
            str(t),
            pc(1 - v.left) + " / " + pc(1 - v.right),
            pc(q.left) + " / " + pc(q.right),
            interval(q),
            pc(u.left) + " / " + pc(u.right),
        ],
        i=i,
    )
txt(
    39,
    369,
    "每格先同来源、后跨来源。差值按百分点计。最后一列只保留同一条 A 在这两个 B 下都忘记的配对。",
    12,
    grey,
)
title(414, "跨来源训练第 8 步，只需给首位的 46 个案例，继续训练到第 32 步会怎样？")
q = data("transitions").query('study=="grid" and arm=="cross" and k==1').iloc[0]
x = 37
for n, color in [(q.beyond32, rust), (q.still32, teal), (q.intact32, navy)]:
    w = 956 * n / q.at8
    box(x, 442, w - 2, 54, color)
    txt(x + w / 2, 476, int(n), 17, white, True, "c")
    x += w
legend(38, 531, rust, "38 个需要更长的前缀或仍无法恢复")
legend(487, 531, teal, "7 个仍只需首位")
legend(788, 531, navy, "1 个自己就能答对")
txt(
    38,
    580,
    "跨来源相对同来源的救回率差，从第 8 步到第 32 步减少 4.5 个百分点，配对 95% 区间为减少 0.9 至 8.3 个百分点。",
    13,
    grey,
)
band(
    "这些数据支持一种有时间限制的解释。早期只影响开头的遗忘，继续训练后可能波及后面。",
    "这是看过曲线后的探索。旧四来源 160M 上，第 8 步到第 32 步的差值变化仅为 -0.3 个百分点，区间包含零。",
)
p.showPage()
head(
    4,
    "FIXED TAIL",
    "固定看最后 8 位，正确前缀仍能改善续写",
    "另取 CNN/DM、XSum、DialogSum、arXiv 的 64 个检查点直接生成。每个来源只取一个跨来源方向。同来源忘掉 475 条，跨来源忘掉 481 条。",
)
r = data("rollout").query('subset=="lost"').set_index(["arm", "k"])
d = data("drift").query('subset=="lost"').set_index(["arm", "k"])
title(149, "固定第 9–16 位  /  横轴为给回的前缀长度 k")
legends()
txt(83, 190, "逐位准确率  /  越高越好", 14, ink, True)
txt(573, 190, "自由续写 KL  /  nats，越低越好", 14, ink, True)
ks = list(range(9))
plot(
    86,
    211,
    383,
    161,
    ks,
    [[r.loc[(a, k), "tail"] for k in ks] for a in ["own", "cross"]],
    [teal, rust],
    [0, 0.125, 0.25, 0.375, 0.5],
    lambda x: f"{100*x:g}%",
)
ks = [0, 1, 4, 8]
plot(
    567,
    211,
    393,
    161,
    ks,
    [[d.loc[(a, k), "kl"] for k in ks] for a in ["own", "cross"]],
    [teal, rust],
    [0, 4, 8, 12, 16],
    lambda x: str(x),
)
xs = [49, 331, 522, 734, 964]
row(438, xs, ["提供的内容", "准确率，同来源", "准确率，跨来源", "KL，同来源", "KL，跨来源"], True)
for i, (name, k) in enumerate(
    [("不给提示", 0), ("原答案首位", 1), ("另一条答案首位", -1), ("原答案前 8 位", 8)]
):
    m = "swap" if k == -1 else "tail"
    row(
        473 + 35 * i,
        xs,
        [name]
        + [pc(r.loc[(a, abs(k)), m]) for a in ["own", "cross"]]
        + [f"{d.loc[(a,k),'kl']:.2f}" if k >= 0 else "未测" for a in ["own", "cross"]],
        i=i,
    )
txt(
    39,
    610,
    "旧模型沿原答案预测，新模型沿自己的续写预测。若每一步都提供正确上下文，这 8 位的 KL 分别只有 0.81 和 1.22。",
    12.4,
    grey,
)
band(
    "给对一个词能拉回一部分后续内容。只看紧接着的一步，会高估能持续多久。",
    "跨来源组给回首位后，第 2 位有 73.2% 能接对，最后 8 位平均只有 7.3% 能接对。换用另一条答案的首位，后 8 位准确率为 3.1%。",
)
p.showPage()
head(
    5,
    "ROBUSTNESS",
    "哪些条件下，只给首位更容易救回整段？",
    "各行均在 B 训练 32 步后比较。前四行是同来源与跨来源，最后一行把 B 摘要末尾的冒号移到开头，保留相同的 token 和文档。",
)
title(153, "给回首位，剩下 15 位全对  /  分母为各组遗忘案例")
xs = [50, 380, 518, 661, 808, 970]
row(198, xs, ["样本与模型", "原本全对", "左组", "右组", "差值，百分点", "95% 区间"], True)
for i, (study, label, n) in enumerate(
    [
        ("grid", "三来源 160M", 356),
        ("follow", "SAMSum 复验 160M", 110),
        ("p160", "四来源 160M，全部方向", 488),
        ("p70", "四来源 70M，全部方向", 532),
        ("format", "冒号在末尾 / 开头，160M", "1,855"),
    ]
):
    q = get("rescue", 1, study, comp="marker" if study == "format" else "source")
    row(
        242 + i * 40,
        xs,
        [
            label,
            str(n),
            pc(q.left),
            pc(q.right),
            f"{100*q.delta:+.1f}",
            f"[{100*q.low:+.1f}, {100*q.high:+.1f}]",
        ],
        i=i,
    )
title(457, "两个例外和一项相似度检验")
for i, (a, b) in enumerate(
    [
        (
            "SAMSum → PubMed",
            "换一批样本后，继续学 SAMSum 救回 1 / 104，学 PubMed 救回 7 / 106。事件很少，方向由上轮选出。",
        ),
        (
            "输出格式",
            "只移动 B 的冒号，救回率从 1.9% 到 5.8%。新任务的开头格式可以影响浅层遗忘，语义距离仍未单独识别。",
        ),
        (
            "连续相似度",
            "三来源按 A 与 B 的隐藏状态余弦选最近和最远，首位救回率差为 +0.8 个百分点，区间为 [-1.8, +2.8]。",
        ),
    ]
):
    txt(40, 498 + i * 43, a, 13, teal, True)
    txt(222, 498 + i * 43, b, 12.5, grey, maxw=765)
band(
    "结论限于短摘要逐字记忆。跨来源往往更伤开头，是否更浅取决于训练阶段和输出格式。",
    "每组 8 个种子，按种子整组配对重抽，区间未校正多重比较。所有实验使用 64 个输入 token 和固定摘要提示，测试时没有更新权重。",
)
p.showPage()
p.save()
with pymupdf.open(file) as f:
    for i, name in enumerate(["main", "definition", "time", "tail", "checks"]):
        f[i].get_pixmap(matrix=pymupdf.Matrix(1.38, 1.38)).save(D / (name + ".png"))
