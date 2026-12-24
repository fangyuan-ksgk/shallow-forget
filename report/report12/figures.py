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
file = D / "Shallow-Forget-Depth.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 12 | 遗忘的广度与深度")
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
    txt(36, 34, "SHALLOW FORGET     /     12       +       " + s, 11, teal, True)
    txt(994, 34, "PYTHIA      /      24 DEC 2026", 11, grey, True, "r")
    txt(36, 76, title, 26, ink, True)
    txt(36, 106, sub, 13.4, grey)
    rule(36, 712, 994, 712)
    txt(
        36,
        734,
        "每条答案 16 个 token     ·     A 为旧摘要，B 为新摘要     ·     首错为贪心生成首次偏离旧答案的位置",
        11,
        grey,
    )
    txt(994, 734, f"{p.getPageNumber():02d}    /    14", 11, teal, True, "r")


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


c = data("contrasts").set_index(["model", "contrast", "step", "cohort", "source", "metric"]).sort_index()


def stats(m="new160", how="source", t=32, group="all", source="all"):
    return c.loc[(m, how, t, group, source)]


def delta(v, unit=100):
    def f(x):
        return f"{x*unit:+.1f}" if unit == 100 else f"{x:+.2f}"

    return f"{f(v.delta)}    [{f(v.lo)}, {f(v.hi)}]"


def blocks(g, x0, labels, y0=212, step=82):
    for i, (k, l) in enumerate(labels):
        y = y0 + i * step
        txt(40, y + 12, l, 14, ink, True)
        for j, (val, col) in enumerate([(g.at[k, "near"], teal), (g.at[k, "far"], rust)]):
            yy = y + j * 23 - 9
            box(x0, yy, 466, 16, pale)
            box(x0, yy, 466 * val, 16, col)
            txt(x0 + 466 * val + 8, yy + 13, pc(val), 12, col, True)
        txt(980, y + 12, delta(g.loc[k]), 12, ink, True, "r")


def table(y, g, labels, first="同来源", second="跨来源", spacing=36):
    xs = [50, 460, 637, 976]
    row(y, xs, ["指标", first, second, "差值和 95% 区间"], True)
    for i, (k, l) in enumerate(labels):
        q = g.loc[k]
        unit = 1 if k in ["depth", "damage_remaining", "similarity", "depth_given_loss"] else 100
        fmt = pc if unit == 100 else lambda x: f"{x:.3f}"
        row(y + 39 + i * spacing, xs, [l, fmt(q.near), fmt(q.far), delta(q, unit)], i=i)


def foot(i, k):
    p.showPage()


from mastery_tables import Data, rows as stage_rows, variants

study = Data()
acc = data("accuracy")


def paired_header(y, items, pitch=36, highlight=1):
    box(36, y, 278, 58, ink)
    txt(50, y + 34, "训练阶段与干预", 13, white, True)
    for left, color, label in [
        (314, teal, "Same-domain   /   A 与 B 同来源"),
        (654, navy, "Cross-domain   /   A 与 B 跨来源"),
    ]:
        box(left, y, 340, 30, color)
        txt(left + 170, y + 20, label, 13, white, True, "c")
        box(left, y + 30, 340, 28, pale)
        for offset, metric in [(85, "A acc · 旧摘要"), (255, "B acc · 新摘要")]:
            txt(left + offset, y + 49, metric, 12, color, True, "c")
    for i, (label, *values) in enumerate(items):
        top = y + 58 + i * pitch
        if i == highlight:
            box(36, top, 958, pitch, "E4EEFA")
        elif i % 2:
            box(36, top, 958, pitch, pale)
        txt(50, top + pitch / 2 + 5, label, 13, ink, True)
        for x, v in zip([399, 569, 739, 909], values):
            txt(x, top + pitch / 2 + 5, v, 13, navy if i == highlight else ink, i == highlight, "c")
    bottom = y + 58 + len(items) * pitch
    rule(654, y + 30, 654, bottom)
    rule(36, bottom, 994, bottom)


head(
    0,
    "BEFORE AND AFTER B",
    "学 B 前后，A 和 B 各能写对多少？",
    "先训练 A，再训练 B。在完全相同的训练样本上测量整段准确率。每条摘要 16 个 token，全部写对才得分。本页不给提示、不做修复。",
)
title(146, "固定训练 32 步和训练到 B 达标  /  Pythia-160M，三来源，8 个种子")
paired_header(159, study.table(stage_rows), 34, highlight=2)
txt(
    38,
    347,
    "每个分支每 8 步检查一次。B 的 64 条训练摘要中至少 58 条逐字全对才算达标。全部 72 个分支都达到门槛。",
    13,
    grey,
)
txt(38, 377, study.stop_text() + "。", 13, ink, True)
title(419, "前 192 步的整段准确率  /  全部 72 个分支都在训练")
legend(673, 418, teal, "A 旧摘要")
legend(837, 418, rust, "B 新摘要")
end = min(192, study.max_shared)
for x, arm, lab in [(85, "own", "Same-domain"), (584, "cross", "Cross-domain")]:
    v = study.path.query("arm==@arm and step<=@end").sort_values("step")
    width = 393
    for tick in [0, 0.5, 1]:
        y = 566 - 105 * tick
        rule(x, y, x + width, y)
        txt(x - 7, y + 4, f"{tick:.0%}", 10, grey, a="r")
    for key, color in [("acc_A", teal), ("acc_B", rust)]:
        pts = [(x + width * r.step / end, 566 - 105 * getattr(r, key)) for _, r in v.iterrows()]
        for first_pt, last_pt in zip(pts, pts[1:]):
            rule(*first_pt, *last_pt, color, 2)
        for pt in pts:
            dot(*pt, color, 2.2)
    for step in range(0, end + 1, 32):
        txt(x + width * step / end, 586, step, 10, grey, a="c")
    txt(x + width / 2, 609, lab + "   /   B 更新步数", 12, ink, True, "c")
band(
    "两种设置的 A、B 均无样本重叠。同来源如 SAMSum → SAMSum，跨来源如 SAMSum → PubMed。",
    "A 包含全部 384 条旧摘要。同来源设置下分别评估 A、B 各 384、1,536 次。跨来源每条 A 各配两个 B 来源，分别评估 768、3,072 次。",
)
foot(0, "")

for endpoint, label, top in [
    ("mastery", "MATCHED B ACCURACY", "B 的整段准确率达到 90% 后，修复 A 的效果如何？"),
    ("step32", "FIXED BUDGET", "固定训练 B 32 步，修复 A 的效果如何？"),
]:
    head(
        0,
        label,
        top,
        "每行均使用全部 A 和 B 训练样本。解码提示只给 A。每种参数更新都从修复前的同一个检查点重新开始，之后 A 和 B 均不给提示。",
    )
    paired_header(141, study.table(variants(endpoint)), 34)
    q = study.metrics(endpoint, "none", "all", "grid", "tf_")
    txt(
        38,
        571,
        f"每一步都给正确上下文时，修复前 A 的单步准确率为 {q[0]:.1%} / {q[2]:.1%}，B 为 {q[1]:.1%} / {q[3]:.1%}。每组数先同来源、后跨来源。",
        13,
        grey,
    )
    txt(
        38,
        603,
        "逐次纠错需要参考答案，每当预测错误就替换该位。它表示有答案辅助时的表现。参数修复则在一次梯度更新后重新自由生成。",
        12.6,
        grey,
    )
    if endpoint == "mastery":
        band(
            "只纠正首个错误，同来源 A 从 3.91% 升至 9.11%，跨来源从 0% 升至 0.78%。",
            "不同分支的训练步数不同。门槛用训练样本衡量逐字记忆，无法据此判断新摘要上的泛化。下页用同一批样本比较固定 32 步的结果。",
        )
    else:
        band(
            "本页和上页的分母相同。下一页按 9 组 A 与 B 的来源分别比较。",
            "32 步原始记录中，固定首位的参数更新只在第一个种子上做过。这里保留覆盖全部 72 个分支的干预。",
        )
    foot(0, "")

head(
    0,
    "SOURCE PAIRS",
    "9 种 A → B 组合分别发生了什么？",
    "每行汇总 8 个种子的结果，包含 128 次 A 和 512 次 B 评估。所有列均为未修复的整段准确率，最后一列为 B 达标步数的中位数。",
)
src_table = (
    data("by_source")
    .query("study=='grid' and method=='none'")
    .set_index(["source", "donor", "endpoint"])
)
src_names = {"samsum": "SAMSum", "billsum": "BillSum", "pubmed": "PubMed"}
box(36, 137, 258, 61, ink)
txt(50, 173, "旧摘要 A → 新摘要 B", 13, white, True)
for x, label, color in [
    (294, "训练 B 前", grey),
    (490, "B 训练 32 步", navy),
    (686, "B 首次达标", teal),
]:
    box(x, 137, 196, 32, color)
    box(x, 169, 196, 29, pale)
    txt(x + 98, 158, label, 13, white, True, "c")
    for dx, metric in [(49, "A acc"), (147, "B acc")]:
        txt(x + dx, 189, metric, 12, color, True, "c")
box(882, 137, 112, 61, ink)
txt(938, 173, "达标步数", 13, white, True, "c")
for i, (s, sname) in enumerate(src_names.items()):
    for j, (b, bname) in enumerate(src_names.items()):
        y = 223 + 41 * (i * 3 + j)
        if s == b:
            box(36, y - 24, 958, 38, "E1F2ED")
        txt(50, y, sname + " → " + bname, 13, teal if s == b else ink, s == b)
        for ix, endpoint in enumerate(["pre", "step32", "mastery"]):
            stats_pair = src_table.loc[(s, b, endpoint)]
            for dx, metric in [(49, "acc_A"), (147, "acc_B")]:
                txt(294 + 196 * ix + dx, y, pc(stats_pair[metric]), 13, ink, False, "c")
        n = study.grid.loc[(study.grid.source == s) & (study.grid.donor == b), "steps"].median()
        txt(938, y, f"{n:.0f}", 13, ink, True, "c")
        if j == 2:
            rule(36, y + 13, 994, y + 13)
txt(
    38,
    599,
    "绿色标出同来源设置。每个 A 检查点分别学习三个来源的 B，所以每组三行在训练 B 前的 A 准确率相同。",
    12.8,
    grey,
)
band(
    "B 达标后，保留的 15 条完整旧摘要都在 BillSum → BillSum。其余 8 个方向均为 0 条。",
    "逐来源表 by_source.csv 同时给出两种准确率。后续页面保留原先的 32 步分析，使用训练 B 前已经学会的 A。",
)
foot(0, "")

head(
    0,
    "ORIGINAL COHORT",
    "固定 32 步，只看学 B 前已完全写对的 A",
    "本页和后续原始分析按原口径筛选 A，保留 356 / 384 条。由于筛选条件，训练 B 前 A 准确率为 100%。B 仍使用全部新摘要。",
)
paired_header(141, study.table(variants("step32"), "learned"), 36)
txt(
    39,
    571,
    "同来源时，A 和 B 分别评估 356 和 1,536 次。跨来源时，A 和 B 分别评估 712 和 3,072 次。只在解码提示的几行允许给答案。",
    12.5,
    grey,
)
txt(
    39,
    603,
    "准确率包括仍能自己答对的案例。下文的整段救回率只看学 B 后忘掉的答案，即 334 个同来源和 688 个跨来源案例。",
    12.5,
    grey,
)
band(
    "在这个固定 32 步的检查点，一次干预后的 A 整段准确率仍不足 18%。",
    "逐次给答案可达到 100%，但依赖参考答案。下一页列出需要纠正多少位，以及撤掉提示后的独立复现结果。",
)
foot(0, "")

z = stats()
head(
    0,
    "COST OF COMPLETE RECOVERY",
    "要让每条 A 都写对，需要多少帮助？",
    "上半页检查主实验中的每一次解码错误。下半页从同一个 B 检查点重新训练 A，并在没有提示时分别测 A 和 B。",
)
title(149, "方案一  /  一旦答错就立刻纠正，最多可纠正 k 次")
bud = data("budget").query("study=='grid' and group=='learned'").set_index(["arm", "k"])
xs = [49, 308, 434, 572, 708, 831, 967]
row(190, xs, ["A 整段正确率", "0 次", "1 次", "2 次", "4 次", "8 次", "14 次"], True)
for i, (arm, name) in enumerate([("own", "同来源设置"), ("cross", "跨来源设置")]):
    row(230 + 39 * i, xs, [name] + [pc(bud.loc[(arm, k), "acc"]) for k in [0, 1, 2, 4, 8, 14]], i=i)
txt(
    38,
    310,
    "在遗忘案例中，同来源平均纠正 3.65 次、最多 9 次，跨来源平均 3.98 次、最多 14 次。若只给连续前缀，即使给到第 15 位，也仍有答案会错。",
    12.4,
    grey,
)
title(364, "方案二  /  撤掉提示后复测，第一个种子的 9 个分支")
pilot = (
    acc.query("study=='pilot' and group=='all'")
    .groupby("method")[["n_A", "correct_A", "n_B", "correct_B", "tf_B"]]
    .sum()
)
xs = [50, 512, 716, 969]
row(
    407,
    xs,
    ["各方法从同一批检查点单独开始", "全部 A 全对率", "全部 B 全对率", "B 正确上下文单步准确率"],
    True,
)
for i, (m, name) in enumerate(
    [
        ("none", "修复前"),
        ("fixed_update", "固定首位更新一步"),
        ("key", "首错位置更新一步"),
        ("replay", "完整 A 反复训练，直到全部答对"),
    ]
):
    q = pilot.loc[m]
    z = acc.query("study=='pilot' and group=='all' and method==@m")
    row(
        447 + i * 39,
        xs,
        [
            name,
            f"{int(q.correct_A)}/144  ({pc(q.correct_A/q.n_A)})",
            f"{int(q.correct_B)}/576  ({pc(q.correct_B/q.n_B)})",
            pc(np.average(z.tf_B, weights=z.n_B)),
        ],
        i=i,
    )
band(
    "小规模重学实验按每个分支的 16 条 A 全对停止，B 没有参加重学。",
    "每组重学 3 到 17 步。48 条 A 各配三种 B，共 144 次测试。只有一个种子，训练集达到停止条件不能保证新样本同样表现。",
)
foot(0, "")
z = stats()
head(
    0,
    "OPENING EFFECT",
    "为什么固定补首位，对跨来源的帮助更大？",
    "把净找回原错误的比例拆成两项。第一项是首位答错的答案占全部错误 token 的份额，第二项是这批答案里有多少错误可以找回。",
)
title(153, "三来源主实验  /  训练 B 32 步，只在解码时提供首位")
op = data("opening").query("study=='grid' and step==32").set_index("metric")
xs = [48, 543, 684, 965]
row(196, xs, ["衡量对象", "同来源", "跨来源", "差值与 95% 区间，百分点"], True)
for i, (m, name) in enumerate(
    [
        ("opening", "首位就答错的答案比例"),
        ("share", "这些答案贡献的原错误份额"),
        ("conditional", "只看这些答案，能找回的错误比例"),
        ("restored", "全部答案净找回比例，等于上两项相乘"),
        ("other", "去掉首位本身后的净找回比例"),
        ("both_open", "限同一条 A 在两边都首位出错的 208 对"),
        ("first_error_restored", "改为纠正首错，全部答案净找回比例"),
    ]
):
    q = op.loc[m]
    row(
        238 + i * 42,
        xs,
        [name, pc(q.left), pc(q.right), f"{q.delta*100:+.1f}  [{q.low*100:+.1f}, {q.high*100:+.1f}]"],
        i=i,
    )
txt(
    38,
    548,
    "按两种替换顺序取平均，错误份额变化贡献 +6.6 个百分点，条件恢复率变化贡献 -0.5 个百分点。两项合计 +6.1 个百分点。",
    13,
    grey,
)
txt(
    38,
    584,
    "另 110 条 SAMSum 答案里，固定补首位的净找回比例从 10.6% 增至 26.5%。只看首位答错的样本，差异区间仍包含零。",
    13,
    grey,
)
band(
    "跨来源有更多错误集中在首位就偏离的答案上，固定补首位更常有机会起作用。",
    "条件分析按结果筛选，只能描述差异来源。8 个种子配对重抽，未做多重校正。下页开始保留原报告的完整分析。",
)
foot(0, "")
z = stats()
head(
    1,
    "MAIN TEST",
    "新数据越不一样，旧记忆就越容易修复吗？",
    f"三组新数据交叉训练。每条旧答案在同一模型起点上分别学习同来源和两个跨来源的 B。共 {int(z.n.iloc[0])} 条原本全对的旧答案，主结果为 32 步。",
)
title(150, "01    首次答错时只补回一个正确 token，继续自由生成")
legend(650, 150, teal, "同来源设置")
legend(830, 150, rust, "跨来源设置")
txt(975, 190, "跨来源减同来源，百分点", 11.5, grey, False, "r")
blocks(
    z,
    247,
    [
        ("free_loss", "修复前错误率"),
        ("forced_gain", "净找回的 token 比例"),
        ("forced_loss", "修复后错误率"),
        ("forced_fraction", "原有错误中净找回的比例"),
    ],
    212,
    81,
)
rule(36, 514, 994, 514)
txt(
    38,
    548,
    "修复前错误率按自由生成后与旧答案逐位不同的 token 占比计算。修复时只替换首个错误，后续不再提供正确答案。",
    13,
    ink,
)
txt(
    38,
    581,
    "净找回比例是修复前后错误率之差。最后一行把这个差值除以修复前错误率，控制两组可供恢复的空间不同。",
    13,
    ink,
)
band(
    "恢复的 token 更多，并不保证修复后的错误更少。",
    "SAMSum、BillSum 和 PubMed 各自轮流作为 A 和 B。每个来源 8 组，置信区间按种子整组配对重抽。不同来源只是相似程度的近似。",
)
foot(1, "")
head(
    2,
    "DEPTH",
    "如何区分一次偏离与多处遗忘？",
    "例子中，旧答案原本 16 位全对。学完 B 后，假设第 2 位答错，此后 14 位全部错位。直接看到的自由生成错误率相同，修复结果可能很不同。",
)
title(144, "01    示意图 · 每一格代表一个 token")
for i, (label, bad, fix) in enumerate(
    [("原始生成", range(2, 17), []), ("只需补一次", [], [2]), ("补一次后又出错", range(6, 17), [2])]
):
    y = 163 + i * 49
    txt(40, y + 23, label, 13.5, ink, True)
    for q in range(1, 17):
        x = 224 + (q - 1) * 48
        box(x, y, 43, 33, gold if q in fix else rust if q in bad else teal)
        txt(x + 21.5, y + 21, str(q), 11, ink if q in fix else white, True, "c")
legend(224, 327, teal, "正确")
legend(370, 327, rust, "错误")
legend(515, 327, gold, "外部补回")
txt(
    36,
    365,
    "计算深度时，每次遇到错误都给出正确 token 再往下走。这样所需的纠正次数，恰好等于给定正确前缀后仍会答错的位置数。",
    13,
    grey,
)
title(412, "02    实际数据 · 单次救回率只在确实遗忘的答案中计算")
table(
    455,
    z,
    [
        ("depth", "平均需要纠正几处"),
        ("single_given_loss", "一次补词可整条恢复"),
        ("depth_given_loss", "遗忘答案平均需要纠正几处"),
    ],
)
band(
    "如果跨来源主要造成浅层遗忘，预期会看到单次救回率更高、所需纠正次数更少。",
    "差值为右减左，比例按百分点计。这个定义针对逐字贪心复现。提供正确 token 不改变模型参数，下一页另测参数更新。",
)
foot(2, "")
head(
    3,
    "REPAIR",
    "让模型自己再答一次，更新参数后还记得吗？",
    "训练 B 后从同一模型分出三条修复路径。分别用首错、随机其他位置、完整旧答案监督一次更新。最后从原提示开始贪心生成，不再提示答案。",
)
title(149, "01    新数据 · 每个 A 批次共同更新一次")
table(
    194,
    z,
    [
        ("free_loss", "更新前错误率"),
        ("param_loss", "首错更新后错误率"),
        ("random_loss", "随机位置更新后错误率"),
        ("dense_loss", "完整答案更新后错误率"),
        ("param_fraction", "首错更新找回原损失的比例"),
        ("key_minus_random", "首错比随机多恢复的比例"),
    ],
    spacing=34,
)
txt(
    37,
    442,
    "最后一行只评估两种方法都没有监督的 14 个位置。整条更新使用 16 倍标签。未忘记的样本默认监督第 1 位。",
    12,
    grey,
)
title(492, "02    旧四来源 · 独立重启，每次只修复一条旧答案")
oldp = stats("p160", "solo")
table(
    534,
    oldp,
    [("param_fraction", "首错更新找回原损失的比例"), ("param_exact", "更新后 16 位完全正确")],
    spacing=33,
)
band(
    "旧四来源的单样本更新中，跨来源组的恢复比例更低。",
    "旧实验仅比较四个已保存独立修复结果的跨来源方向。它与本次批量修复的样本和参数更新方式均不同，不能直接比较数值大小。",
)
foot(3, "")
head(
    4,
    "DIRECTION & REPEAT",
    "在不同语料上，方向会反过来吗？",
    "上表用 A 的来源分组，列出学习每批 B 后的错误率。每格前一个数字是自由生成错误率，后一个是只补回首错之后的错误率。",
)
cells = data("cells").query("model=='new160' & step==32").set_index(["source", "donor"])
names = {"samsum": "SAMSum", "billsum": "BillSum", "pubmed": "PubMed"}
xs = [48, 435, 710, 969]
row(158, xs, ["旧数据 A", "B 为 SAMSum", "B 为 BillSum", "B 为 PubMed"], True)
for i, (s, label) in enumerate(names.items()):
    y = 198 + i * 39
    txt(50, y, label, 14, ink, True)
    for j, k in enumerate(names):
        r = cells.loc[s, k]
        x = xs[j + 1]
        if k == s:
            box(x - 189, y - 22, 202, 32, pale)
        txt(x, y, f"{pc(r.free_loss)}  →  {pc(r.forced_loss)}", 13.6, teal if s == k else ink, True, "r")
rule(36, 307, 994, 307)
title(344, "另取 8 组 SAMSum 旧答案，只复验 SAMSum 与 PubMed 两种 B")
z2 = stats("confirm")
txt(
    37,
    377,
    f"初筛中这个方向看起来符合假设。复验使用未参与初筛的 {int(z2.n.iloc[0])} 条原本完全记住的摘要，保持同样训练预算。下表只列复验。",
    12.5,
    grey,
)
table(
    420,
    z2,
    [
        ("free_loss", "修复前错误率"),
        ("forced_loss", "补一次后错误率"),
        ("forced_fraction", "净找回原错误的比例"),
        ("single_given_loss", "一次补词可整条恢复"),
    ],
    "SAMSum",
    "PubMed",
    spacing=37,
)
band(
    "强版本需要两个条件同时满足，修复前跨来源错误更多，修复后跨来源错误更少。",
    "筛选方向与复验使用不同旧文章和新文章。差值为 PubMed 减 SAMSum，括号内为 95% 配对区间。",
)
foot(4, "")
head(
    5,
    "EVIDENCE",
    "七个来源和不同训练步数，哪些现象稳定？",
    "比较 Pythia-160M 旧四来源和新三来源。每行均为跨来源减同来源。正数表示跨来源组更高，比例按百分点计，纠正次数按 token 数计。",
)
xs = [50, 300, 472, 632, 783, 975]
row(162, xs, ["独立实验", "B 更新", "首位错误率差", "自由错误率差", "纠正次数差", "单次救回率差"], True)
for i, (m, t) in enumerate(
    [(m, t) for m, ts in [("p160", [8, 32, 80]), ("new160", [1, 8, 32])] for t in ts]
):
    g = stats(m, t=t)
    row(
        202 + i * 37,
        xs,
        ["旧四来源" if m == "p160" else "新三来源", str(t)]
        + [
            f"{g.at[k,'delta']*(1 if k=='depth' else 100):+.2f}"
            for k in ["at1", "free_loss", "depth", "single_given_loss"]
        ],
        i=i,
    )
txt(
    36,
    435,
    "旧四来源包括 CNN/DailyMail、XSum、DialogSum 与 arXiv，共 488 条完全掌握的旧答案。每条和三个跨来源分支分别配对。",
    12,
    grey,
)
title(482, "不用来源作标签，按更新前隐藏状态余弦选择最接近和最远的 B")
table(
    525,
    stats(how="cosine"),
    [("free_loss", "新三来源修复前错误率"), ("forced_loss", "新三来源修复后错误率")],
    "最接近",
    "最远",
)
band(
    "同来源也会有不相似的样本。用余弦再分析，有助于区分来源标签与表征距离。",
    "每个旧位置取 B 中最相近的预测状态，再平均 16 位余弦。每条旧答案独立排序。同一批数据可能对不同旧答案有不同的距离。",
)
foot(5, "")
head(
    6,
    "CONTROLLED EDIT",
    "只把新答案的统一标记从末尾移到开头",
    "对 1,855 条原本掌握的旧答案重新训练 B。两组新数据使用相同文档、相同摘要前 15 个 token 和一个冒号，仅改变冒号所在位置。",
)
title(155, "01    两个条件使用完全相同的训练 token 集合")
for i, (name, front) in enumerate([("末尾标记", False), ("开头标记", True)]):
    y = 179 + 49 * i
    txt(39, y + 22, name, 14, ink, True)
    for j in range(16):
        special = j == (0 if front else 15)
        x = 203 + 49 * j
        box(x, y, 43, 32, gold if special else navy)
        txt(
            x + 21,
            y + 21,
            ":" if special else "Z" + str(j if front else j + 1),
            11,
            ink if special else white,
            True,
            "c",
        )
title(323, "02    移到开头后的变化，单位为百分点")
xs = [49, 290, 450, 617, 791, 973]
row(367, xs, ["训练步数", "首位错误", "修复前错误", "净找回比例", "修复后错误", "单次救回率"], True)
for i, t in enumerate([8, 32]):
    g = stats("style", "style_back", t)
    row(
        411 + 43 * i,
        xs,
        [str(t)]
        + [
            f"{g.at[k,'delta']*100:+.1f}"
            for k in ["at1", "free_loss", "forced_gain", "forced_loss", "single_given_loss"]
        ],
        i=i,
    )
for i, s in enumerate(
    [
        "若错误更早出现，留给后续生成的错误空间更大。只补回开头可以带来更大的绝对收益，却未必足以让整条答案恢复。",
        "移动标记同时改变了后续的正确前缀与位置。这项干预检验输出格式，无法单独识别语义距离的作用。",
        "所有实验均用前 64 个输入 token 加固定摘要提示。每个 B 批次 64 条，每步抽取 16 条。新实验的学习率为 0.00002。",
    ]
):
    txt(38, 507 + i * 41, s, 12.6, grey)
band(
    "解释结果时，分别看第一次偏离的位置、后续还要纠正几次，以及修复后的剩余损失。",
    "完整表包含原样新答案对照、两边都忘记的样本、首错位置相同的比较及各来源结果。多个探索性比较没有校正。",
)
foot(6, "")
head(
    7,
    "FIXED FIRST TOKEN",
    "固定补第 1 位，能找回多少？",
    "三来源主实验，训练 B 32 步。两种做法都只给一个正确 token，随后由模型自己生成。保持模型参数不变。",
)
title(151, "完整救回和部分恢复  /  每行先同来源，再跨来源")
extra = data("first_token").query("study=='grid' and step==32").set_index(["method", "arm"])
xs = [50, 345, 565, 761, 970]
row(
    196, xs, ["一次干预", "遗忘案例完整救回", "找回原错误比例", "剩余错误率", "共同未提示位错误率"], True
)
for i, (method, name) in enumerate(
    [("none", "完全自由生成"), ("first_token", "固定补第 1 位"), ("first_error", "补首次答错的位置")]
):
    row(
        246 + i * 54,
        xs,
        [name]
        + [
            " / ".join(pc(extra.loc[(method, arm), field]) for arm in ["own", "cross"])
            for field in ["rescue", "restored", "residual", "common_error"]
        ],
        i=i,
    )
txt(
    38,
    402,
    "完整救回率只看 334 个同来源与 688 个跨来源遗忘案例。其余列使用全部已学会的 356 个同来源与 712 个跨来源案例。",
    12.5,
    grey,
)
txt(
    38,
    432,
    "找回原错误比例按净减少的错误数除以干预前错误总数。最后一列统一去掉首位和首错位，两者重合时只去掉一位。",
    12.5,
    grey,
)
title(489, "为什么两种做法的差距这么大？")
txt(
    38,
    531,
    "例如模型自己写对前 5 位，到第 6 位才错。给它本来就会写的首位，后面会沿着同一条路径走。补第 6 位才可能改变结果。",
    13,
    grey,
)
txt(
    38,
    574,
    "同来源的 334 个遗忘案例中，有 183 个首位本就正确。跨来源的 688 个遗忘案例中，也有 228 个首位正确。",
    13,
    grey,
)
band(
    "固定首位只救回约 3% 的整段，但跨来源仍净找回了 24.6% 的错误 token。",
    "两种方法在首位就答错时完全一致。补首错需要知道参考答案，并在生成时识别错误。更长的固定前缀见 Report 13。",
)
foot(7, "")
p.save()
with pymupdf.open(file) as f:
    for i, name in enumerate(
        [
            "before_after",
            "mastery",
            "fixed32",
            "source_pairs",
            "accuracy",
            "cost",
            "opening",
            "main",
            "depth",
            "repair",
            "replication",
            "time",
            "marker",
            "first_token",
        ]
    ):
        f[i].get_pixmap(matrix=pymupdf.Matrix(1.45, 1.45)).save(D / (name + ".png"))
