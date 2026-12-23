"""Chinese research brief. Read audited numerical tables, embed fonts, draw vector figures."""

from pathlib import Path
import numpy as np, pandas as pd, re
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

base = Path(__file__).resolve().parent


def read(fn, **kw):
    return pd.read_csv(base / (fn + ".csv"), **kw)


def raw(fn, **kw):
    return read("tables/" + fn, **kw)


def subset(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def one(df, **kw):
    x = subset(df, **kw)
    assert len(x) == 1, kw
    return x.iloc[0]


r = read("replay")
q = read("paired_replay")
e = read("effects")
w = raw("where")
l = raw("localization")
z = raw("repair")
joint = read("joint_effects")
spec = read("domain_specificity")
matrix = read("matrix")
model = "160M"
extra = "160M + A"
small = "70M"
domains = ["cnn", "xsum", "dialog", "arxiv"]
dnames = ["CNN/DM", "XSum", "DialogSum", "arXiv"]


def pct(v):
    return f"{v*100:.2f}%"


def pp(v):
    return f"{v*100:+.2f}"


def ci(x):
    return f"[{x.lo*100:.2f}, {x.hi*100:.2f}]"


def effect(k, test="gap", m=model, method="solo", subset="all", scope="all", dose=32):
    return one(e, model=m, dose=dose, scope=scope, subset=subset, rule=k, method=method, test=test)


def jr(k, m=model, p=4, branch="own", dose=32):
    return one(r, model=m, domain="all", branch=branch, dose=dose, passes=p, rule=k)


def diff(k, m=model, branch="own", ref="equal", field="a_exact", dose=32):
    return one(q, model=m, branch=branch, dose=dose, passes=4, rule=k, reference=ref, metric=field)


def lost(code):
    return subset(w, subset="lost", model=code, dose=32).sum(numeric_only=True)


def short(k):
    return {
        "equal": "等量整段",
        "peak": "固定 KL 峰值",
        "error": "固定首错",
        "post": "固定最高 NLL",
        "adaptive_peak": "重选 KL 峰值",
        "adaptive_post": "重选最高 NLL",
        "adaptive_error": "重选首错",
        "full": "全量重放",
        "random": "随机非峰值",
        "diverse": "随机不重复",
    }[k]


F = Path("/usr/share/fonts/truetype")
for key, name in [
    ("C", "droid/DroidSansFallbackFull.ttf"),
    ("R", "dejavu/DejaVuSans.ttf"),
    ("B", "dejavu/DejaVuSans-Bold.ttf"),
]:
    fm.registerFont(TTFont(key, str(F / name)))
W, H = 640, 860
pdf = Canvas(str(base / "Shallow-Forget-Report-4.pdf"), pagesize=(W, H), invariant=1)
pdf.setTitle("Shallow Forget 04 | 语言模型遗忘时，修哪里最有效？")
navy = "#102D42"
blue = "#1B5D96"
green = "#007768"
light = "#E4F2EF"
paper = "#FBFCFA"
slate = "#466176"
faint = "#EDF1F4"
orange = "#A74C22"
warm = "#FAEFE4"
white = "#FFFFFF"
repo = "https://github.com/fangyuan-ksgk/shallow-forget/tree/main/report/report4"


def rect(x, y, w, h, c):
    pdf.setFillColor(HexColor(c))
    pdf.rect(x, H - y - h, w, h, fill=1, stroke=0)


def line(x, y, x2, y2, c=slate, width=1):
    pdf.setStrokeColor(HexColor(c))
    pdf.setLineWidth(width)
    pdf.line(x, H - y, x2, H - y2)


def segment(txt, b=False):
    result = []
    for c in str(txt):
        ft = "C" if (ord(c) > 0x2E80 or c in "，。、：「」《》（）！？") else ("B" if b else "R")
        if ord(c) not in fm.getFont(ft).face.charWidths:
            raise ValueError((c, ft))
        if result and result[-1][0] == ft:
            result[-1][1] += c
        else:
            result.append([ft, c])
    return result


def width(t, size, b=False):
    return sum(fm.stringWidth(a, f, size) for f, a in segment(t, b))


def text(x, y, t, sz=12, c=navy, b=False, align="l", maxw=None):
    t = str(t)
    length = width(t, sz, b)
    if maxw and length > maxw:
        sz *= maxw / length
        length = maxw
    if sz < 7.7:
        raise ValueError((sz, t))
    if align == "r":
        x -= length
    if align == "m":
        x -= length / 2
    if x < 0 or x + length > W - 2:
        raise ValueError(("overflow", x, y, length, t))
    pdf.setFillColor(HexColor(c))
    for f, a in segment(t, b):
        pdf.setFont(f, sz)
        pdf.drawString(x, H - y, a)
        if f == "C" and b:
            pdf.drawString(x + 0.24, H - y, a)
        x += fm.stringWidth(a, f, sz)


def para(y, t, x=38, sz=12, w=564, leading=20, c=slate):
    buf = ""
    for v in re.findall(r"[a-zA-Z0-9.%+/\-]+|.", t):
        if width(buf + v, sz) > w and v not in "，。！？、）":
            text(x, y, buf, sz, c)
            y += leading
            buf = ""
        buf += v
    if buf:
        text(x, y, buf, sz, c)
    return y


def table(y, heads, rows, cols, dy=29, sz=11, accent=(), align=None):
    assert sum(cols) == 564
    for i, row in enumerate([heads] + rows):
        bg = navy if i == 0 else (light if i - 1 in accent else (faint if i % 2 else white))
        rect(38, y, 564, dy, bg)
        x = 38
        for j, (s, breadth) in enumerate(zip(row, cols)):
            left = (j == 0) if align is None else j in align
            text(
                x + 8 if left else x + breadth - 8,
                y + dy / 2 + sz * 0.35,
                s,
                sz,
                white if i == 0 else green if i - 1 in accent else navy,
                i == 0 or i - 1 in accent,
                "l" if left else "r",
                breadth - 16,
            )
            x += breadth
        y += dy
    return y


pn = 0


def page(title, tag, lead):
    global pn
    if pn:
        pdf.showPage()
    pn += 1
    pdf.bookmarkPage(str(pn))
    pdf.addOutlineEntry(title, str(pn))
    rect(0, 0, W, H, paper)
    rect(0, 0, 8, H, green)
    text(38, 38, "SHALLOW FORGET    /    04", 11, green, True)
    text(602, 38, tag, 10, slate, True, "r")
    line(38, 53, 602, 53, "#CCD8DD", 0.8)
    text(38, 96, title, 25, navy, True, maxw=564)
    end = para(127, lead, sz=12.5)
    assert end < 158
    line(38, 810, 602, 810, "#CCD8DD", 0.8)
    text(38, 832, "24 DEC 2026    /    SINGAPORE", 9, slate, True)
    text(319, 832, "GitHub   ·   数据与复现脚本", 9.5, green, True, "m")
    pdf.linkURL(repo, (238, H - 841, 405, H - 818), relative=0)
    text(602, 832, f"{pn:02d}", 10, navy, True, "r")


def section(y, txt):
    rect(38, y - 13, 4, 15, green)
    text(50, y, txt, 14, navy, True)


def note(y, title, body, h=92):
    rect(38, y, 564, h, light)
    text(54, y + 25, title, 13, green, True)
    last = para(y + 48, body, 54, 11.7, 531, 18, navy)
    if last > y + h - 7:
        raise ValueError((last, body))


def dot(x, y, col, size=4):
    pdf.setFillColor(HexColor(col))
    pdf.circle(x, H - y, size, fill=1, stroke=0)


def key(x, y, c, txt):
    dot(x, y - 3, c)
    text(x + 10, y, txt, 10.2, slate)


def plot(y, rows, maximum, ticks):
    x = 179
    span = 363
    for a in ticks:
        u = x + a * span / maximum
        line(u, y + 9, u, y + 9 + 50 * len(rows), "#D6E1E5", 0.6)
        text(u, y, f"{a:g}", 9, slate, False, "m")
    for i, (label, v0, v1) in enumerate(rows):
        yy = y + 22 + 50 * i
        text(38, yy + 12, label, 11.8, navy, True, maxw=132)
        for jj, (v, c) in enumerate([(v0, blue), (v1, green)]):
            y0 = yy + jj * 15
            rect(x, y0, span * v / maximum, 10, c)
            text(x + span * v / maximum + 6, y0 + 9, f"{v:.2f}", 10, c, True)


def cover():
    page(
        "模型忘了旧答案，修哪里最有效？",
        "01   /   主要发现",
        "对四种摘要数据逐位置干预后，答案取决于评价目标。单条修复时，修正首错更能带回下文。批量修复时，每轮重选当前最难预测的词元，能恢复更多完整答案。",
    )
    section(192, "批量修复四轮后，旧答案完整召回率的变化")
    para(216, "单位为百分点。每组 64 条，前四种策略各用 256 个监督词元，全量重放用 4,096 个。", sz=11.5)
    key(186, 247, blue, "固定 A 训练步数")
    key(360, 247, green, "延长 A 训练")
    plot(
        278,
        [
            (short(k), jr(k).a_exact * 100, jr(k, extra).a_exact * 100)
            for k in ["equal", "peak", "adaptive_peak", "adaptive_post", "full"]
        ],
        32,
        [0, 8, 16, 24, 32],
    )
    section(568, "三个结果要分开读")
    for i, (head, txt) in enumerate(
        [
            (
                "训练前定位",
                "旧任务的词元难度已能命中 20.02% 的 KL 峰值。换一批新数据后，准确预测峰值会移到哪里仍很困难。",
            ),
            (
                "独立修复",
                "在同样的 14 个未监督位置上，修首错比修峰值多恢复 8.29 个百分点。这个规则需要训练后的信息。",
            ),
            (
                "联合修复",
                "每轮重选最高负对数似然（NLL）比等量整段重放多恢复 5.19 个百分点。选位置仍须读取完整答案。",
            ),
        ]
    ):
        y = 604 + 59 * i
        text(38, y, head, 12.5, green, True)
        para(y, txt, 140, 11.8, 460, 19, navy)
    para(794, "主要条件为 Pythia-160M，先训练 A，再训练同来源 B 共 32 步。各条件复用相同样本。", sz=10.4)


def setup():
    page(
        "先学 A，再学 B，最后回到 A",
        "02   /   实验设置",
        "A 是需要保留的旧摘要，B 是随后学习的新摘要。输入前 64 个词元和 Summary 标记，要求从头生成摘要的前 16 个词元。每个位置都按原词元编号评分。",
    )
    section(185, "每个来源独立抽取八组，组间样本互不重叠")
    table(
        201,
        ["来源", "材料", "旧 A", "新 B1", "新 B2", "保留 V"],
        [
            [dnames[i], ["新闻要点", "新闻短摘要", "对话摘要", "论文摘要"][i], 512, 512, 512, 256]
            for i in range(4)
        ],
        [115, 125, 81, 81, 81, 81],
        26,
        11,
        align=[0, 1],
    )
    para(
        361,
        "每组 64 条 A、64 条 B1、64 条 B2 和 32 条保留样本 V。B1 与 B2 从同一份 A 权重分别开始。V 来自同一训练分片，始终不参与训练。跨领域时还用其他来源的 B1。",
        sz=11.5,
    )
    section(431, "同一条 CNN/DailyMail 摘要的两个修复位置")
    row = one(raw("examples", dtype=str), model="160", corpus="cnn", seed="102", method="solo", item="8")
    for i in range(16):
        text(173 + 26 * i, 459, i + 1, 9.2, orange if i in (0, 13) else slate, True, "m")
    for j, (tag, desc) in enumerate(
        [
            ("pre", "A 后自由生成"),
            ("teacher", "B 后给正确前缀"),
            ("free", "B 后自由生成"),
            ("peak_repair", "修第 1 位峰值"),
            ("error_repair", "修第 14 位首错"),
        ]
    ):
        y = 471 + 26 * j
        text(38, y + 14, desc, 11, navy)
        for i, bit in enumerate(row[tag]):
            rect(162 + i * 26, y, 22, 19, green if bit == "1" else "#DDE4E9")
            if bit == "0":
                line(169 + i * 26, y + 10, 177 + i * 26, y + 10, slate, 1)
    key(165, 619, green, "答对")
    key(251, 619, "#DDE4E9", "答错")
    text(602, 619, "种子 102  ·  A 样本 8  ·  位置从 1 开始", 10, slate, False, "r")
    note(
        644,
        "这个反例解释了为何需要报告平均效果",
        "第 1 位在 B 后依然答对，但概率分布变化最大。单独更新这一位后，整段全部恢复。修第 14 位只恢复了一个词元。这个例子按峰值与首错分离挑选。",
        94,
    )
    para(
        764,
        "训练 A 固定 160 步，学习率 3×10⁻⁵。B 的学习率为 2×10⁻⁵。延长训练组每 16 步检查一次，达到 58/64 条全对或再训 400 步就停。32 组中 31 组达标，未达标组仍保留。",
        sz=10.8,
        leading=17,
    )


def positions():
    page(
        "哪些想法能提前定位 KL 峰值？",
        "03   /   按批注顺序",
        "在每条摘要的 16 个正确前缀上，对比训练 A 后和训练 B 后的完整词表分布。正向 KL 最大的位置记作唯一 key。预测得分最高的位置与其一致才记为命中。",
    )
    section(185, "四个来源合并  ·  160M  ·  2,048 个峰值与 30,720 个非峰值")
    names = [
        "1   B 端意外度",
        "2   前缀相似度",
        "3A   困惑度上升，B 一步",
        "3B   提示敏感度，仅 A",
        "11   熵上升，B 一步",
        "12   表征拥挤度，仅 A",
        "16   上下文 KL",
        "20   独立修复增益",
    ]
    items = subset(read("ordered", keep_default_na=False), model=model, domain="all")
    rows = []
    for j, (_, d) in enumerate(items.iterrows()):
        rows.append(
            [
                "MUST — " + names[j],
                d.top1.replace("High ", "高 ").replace("low ", "低 "),
                f"{d.key:.5g}",
                f"{d.nonkey:.5g}",
            ]
        )
    table(
        201,
        ["想法与指标", "可预测性 Top-1", "Key 均值", "非 Key 均值"],
        rows,
        [217, 150, 96, 101],
        29,
        10.8,
        (3, 6),
    )
    para(
        489,
        "第 20 项需要实际修复，N/A 只用于预测一栏。均值是其余 15 位的正确率变化，0.01 即 1 个百分点。各行单位不同。第 3A 项受少量极端值影响。",
        sz=11.3,
    )
    section(556, "同一个问题，换不同对照")
    rows = []
    for k, title in [
        ("old", "A 上的原始 NLL"),
        ("cloud", "3B · 前置 cloud"),
        ("icl", "16 · 两条 B 示范"),
        ("shuffled", "示范答案错配"),
        ("all_peak", "上轮拟合后冻结的组合"),
    ]:
        rows.append(
            [title]
            + [
                pct(one(e, model=m, dose=32, scope="all", test="hit", rule=k).estimate)
                for m in [model, extra, small]
            ]
        )
    table(570, ["定位方法", "固定 160M", "延长 A", "70M"], rows, [225, 113, 113, 113], 25, 10.5, (0,))
    para(
        749,
        "均匀随机命中率为 6.25%。第 3B 项与旧 NLL 的配对差为 −0.20 个百分点，95% 区间为 [−2.54, 1.95]。只用上轮数据拟合的组合，在延长 A 后下降。附录保留上轮完整 22 行。",
        sz=11,
        leading=17,
    )


def specificity():
    page(
        "换掉 B，预测会跟着移动吗？",
        "04   /   训练前定位",
        "保留同一份 A 权重。分别在两份 B 上训练，得到两组真实峰值。把预测和真实峰值正确配对，再把两份预测互换。两种命中率之差衡量预测对具体 B 有多敏感。",
    )
    section(184, "第 16 项  ·  两条新任务示范的 Top-1 命中率")
    para(211, "行是旧任务 A，列是新任务 B。每格 512 条，16 格复用同一批旧样本。", sz=11.5)
    for i, title in enumerate(dnames):
        text(222 + i * 105, 247, title, 11, slate, True, "m")
        text(38, 283 + i * 44, title, 11.6, navy, True)
        for j, b in enumerate(domains):
            v = one(matrix, model=model, dose=32, old=domains[i], new=b, rule="icl").hit
            bg = ["#E3F0EC", "#BBDDD4", "#81BFB1", "#2D8C80", "#006C62"][
                int(np.clip(np.floor((v - 0.095) / 0.04), 0, 4))
            ]
            rect(171 + j * 105, 258 + i * 44, 102, 41, bg)
            text(
                222 + j * 105,
                283 + i * 44,
                pct(v),
                12,
                white if bg in ("#2D8C80", "#006C62") else navy,
                True,
                "m",
            )
    para(459, "同来源替换 B 后，70.80% 的峰值换位。换到其他来源，换位率为 81.90%。", sz=11.8)
    section(504, "正确配对命中率减去交换后的命中率  ·  百分点")
    rows = []
    for k, txt in [
        ("cloud", "3B · 仅 A"),
        ("icl", "16 · B 示范"),
        ("all_peak", "冻结组合"),
        ("one_KL", "训练 B 一步的 KL"),
    ]:
        a = one(e, model=model, dose=32, test="paired_B", rule=k)
        b = one(spec, model=model, dose=32, rule=k)
        rows.append([txt, pp(a.estimate), ci(a), pp(b.estimate), ci(b)])
    table(
        522,
        ["定位方法", "同来源", "95% 区间", "跨来源", "95% 区间"],
        rows,
        [155, 75, 130, 75, 129],
        29,
        10.7,
        (1,),
    )
    note(
        691,
        "知道新领域有帮助，知道同领域具体来了哪批数据仍然很难",
        "第 16 项在同来源上只有小幅改善，跨来源区间覆盖零。冻结组合在跨来源时更有用。一步 KL 依赖更新后的参数，须与训练前预测分开。",
        98,
    )


def key_loss():
    page(
        "分布变化最大的位置，常常已经答错",
        "05   /   机制检验",
        "只保留 A 后能完整生成、B 后失去完整答案的样本。每个位置重新提供正确前缀。如果该处仍答错，就能排除先前生成错误沿前缀传播的直接影响。",
    )
    section(185, "固定 160M  ·  从 2,048 条到 475 条确实遗忘的样本")
    for i, (n, txt) in enumerate(
        [("488", "A 后全对"), ("475", "B 后失去全对"), ("452", "峰值处答错"), ("155", "峰值恰为首错")]
    ):
        x = 38 + 143 * i
        rect(x, 206, 135, 89, light if i < 3 else warm)
        text(x + 12, 245, n, 25, green if i < 3 else orange, True)
        text(x + 12, 272, txt, 11.6, navy)
    para(
        322,
        "在这 475 条中，峰值处的错误率为 95.16%，其余位置为 18.72%。峰值和首错只有 32.63% 重合。KL 衡量整份预测分布的变化，首错衡量从哪里开始偏离目标。",
        sz=11.8,
    )
    section(394, "纠正一个词元，能把整条答案救回来吗？")
    rows = []
    for code, title in [(160, "固定 160M"), (1160, "延长 A"), (70, "70M")]:
        a = lost(code)
        rows.append(
            [
                title,
                int(a.n),
                int(a.single),
                int(a.peak_single),
                pct(a.peak_single / a.n),
                pct(a.single / a.n),
            ]
        )
    table(
        410,
        ["分组", "确实遗忘", "仅错一处", "该处为峰值", "强制峰值", "强制首错"],
        rows,
        [122, 81, 93, 99, 84, 85],
        32,
        10.6,
        (1,),
    )
    para(
        565,
        "生成时强制给出一个正确词元，其他位置继续贪心生成，权重保持不变。若正确前缀下有两处或更多错误，只改一次就无法让全部 16 位都正确。",
        sz=11.6,
    )
    note(
        626,
        "延长 A 后，1,796 条遗忘样本中只有 217 条仅错一处",
        "其中 198 条的唯一错误正好落在峰值上。对这类单点故障，峰值很有辨识力。多数遗忘样本有多个错误，修复一处后值得重新定位。",
        103,
    )
    para(
        758,
        "这项结果说明错误在 KL 峰值处富集。每条摘要都有最大值，单凭分布不均匀无法证明存在单一的记忆机制，也无法推断其他遗忘场景。",
        sz=11,
        leading=17,
    )


def individual():
    page(
        "逐条修复时，首错能带回更多下文",
        "06   /   独立修复",
        "每试一个位置，都回到同一个 B 后检查点。只监督正确前缀上的这一个词元，做一步 AdamW 更新，再从原提示自由生成。两种策略交手时，排除双方监督过的位置。",
    )
    section(183, "修首错相对修峰值的优势  ·  相同 14 位的正确率差")
    rows = []
    for c, title in zip(domains, dnames):
        g = subset(
            z, model=160, dose=32, branch="own", subset="all", method="solo", rule="error", corpus=c
        )
        rows.append([title, g.vs_peak.mean()])
    for j, (title, v) in enumerate(rows):
        y = 218 + j * 37
        text(38, y + 8, title, 12, navy, True)
        rect(166, y - 4, 360, 14, faint)
        rect(166, y - 4, 360 * v / 0.15, 14, green)
        text(602, y + 8, pp(v), 12, green, True, "r")
    para(
        380,
        "柱长为百分点，满格 15。两种策略选同一位置时差记为零。没有首错时，首错策略约定选第 1 位。",
        sz=10.7,
    )
    section(431, "相同输入下，逐一更换比较对象")
    rows = []
    for tag, k, test, m, subset_name in [
        ("峰值 − 随机非峰值", "peak", "gap", model, "all"),
        ("首错 − 峰值", "error", "vs_peak", model, "all"),
        ("首错 − 固定第 1 位", "error", "vs_first", model, "all"),
        ("首错 − 峰值，仅确实遗忘", "error", "vs_peak", model, "mastered_lost"),
        ("首错 − 峰值，延长 A", "error", "vs_peak", extra, "all"),
    ]:
        a = effect(k, test, m, subset=subset_name)
        rows.append([tag, f"{int(a.n):,}", pp(a.estimate), ci(a), f"{a.positive}/8"])
    table(
        450,
        ["比较", "条数", "差值", "95% 区间", "正向轮次"],
        rows,
        [218, 67, 73, 122, 84],
        29,
        10.9,
        (1,),
    )
    note(
        650,
        "能修复的位置往往不止一个",
        "主实验中，KL 峰值成为最佳修复点的比例为 12.26%，首错为 31.69%，并列时平分计数。另有 20.26% 的样本试遍全部 16 位，也没能提高其他 15 位的正确率。",
        94,
    )
    para(772, "逐条实验允许不同样本得到不同权重。实际使用同一套模型的结果见下一页。", sz=11.2)


def joint_page():
    page(
        "同一模型里同时修 64 条旧答案",
        "07   /   联合修复",
        "主模型 160M，每轮对 64 条做 4 次更新。每次都从同一个 B 后检查点启动一套策略，保持批次顺序、学习率和优化器初始状态一致。以下增益均相对未修复的模型。",
    )
    section(180, "按原要求比较固定位置策略  ·  单位为百分点")
    rows = []
    for k, tag in [
        ("peak", "实测 KL 峰值"),
        ("random", "随机非峰值，三次均值"),
        ("full", "全量重放"),
        ("rank1", "排名 1 · 第 16 项"),
        ("rank2", "排名 2 · 第 3B 项"),
        ("rank3", "排名 3 · 第 1 项"),
        ("rank4", "排名 4 · 第 11 项，一步"),
        ("error", "首个错误"),
        ("post", "当前最高 NLL"),
    ]:
        a = jr(k, p=1)
        b = jr(k)
        rows.append([tag, f"{a.labels_per_group:,}", pp(a.a_exact), pp(b.a_exact), pp(b.b_token)])
    table(
        198,
        ["固定策略", "每轮监督数", "A 全对 ×1", "A 全对 ×4", "B 词元 ×4"],
        rows,
        [205, 95, 88, 88, 88],
        27,
        10.6,
        (0, 1, 2),
    )
    para(
        497,
        "固定排序只看其他 7 组种子，按标准化的 key 与非 key 均值差绝对值，从本轮 7 个定位指标中选 4 个。8 次留一验证得到了相同顺序。全量重放的监督量为稀疏策略的 16 倍。",
        sz=11.2,
    )
    section(570, "随机非峰值的选择误差")
    x = one(joint, model=model, dose=32, rule="random", passes=1, metric="a_exact")
    para(
        597,
        "一轮后，三次独立抽取非峰值位置，完整召回率分别变化 "
        + "、".join(pp(v) for v in [x.draw0, x.draw1, x.draw2])
        + f" 个百分点。三次均值 {pp(x.estimate)}，近似 95% t 区间为 [{100*(x.estimate-x.selection_half):.2f}, {100*(x.estimate+x.selection_half):.2f}]。该区间只描述位置抽样误差。",
        sz=11.6,
    )
    note(
        666,
        "固定峰值比随机非峰值好，但还要控制监督预算",
        "一轮后，峰值相对随机非峰值的完整召回增益为 0.78 个百分点，按种子重采样的区间为 [0.26, 1.29]。四轮后，峰值相对等量整段重放的优势只有 0.50，区间覆盖零。",
        106,
    )


def adaptive():
    page(
        "每轮重选修复点，能否跨条件复现？",
        "08   /   相同监督预算",
        "每轮开始前给出正确前缀，计算每个词元的负对数似然，取当前最难的一位。等量整段对照从每批 16 条中随机选 1 条，监督其全部 16 位，其余 15 条权重为零。",
    )
    section(183, "四轮共 256 个监督词元、16 步更新  ·  单位为百分点")
    rows = []
    tags = [
        ("固定 160M", model, "own"),
        ("延长 A", extra, "own"),
        ("70M", small, "own"),
        ("跨领域 160M", model, "cycle"),
    ]
    for title, m, b in tags:
        if not len(subset(r, model=m, branch=b, dose=32, rule="equal")):
            continue
        a = jr("adaptive_post", m, branch=b)
        x = diff("adaptive_post", m, b)
        rows.append(
            [
                title,
                pp(a.a_exact),
                pp(jr("equal", m, branch=b).a_exact),
                pp(x.estimate),
                ci(x),
                pp(a.b_token),
            ]
        )
    table(
        203,
        ["训练条件", "重选 NLL", "等量整段", "配对差", "95% 区间", "B 词元"],
        rows,
        [122, 88, 86, 70, 122, 76],
        33,
        10.9,
        (0, 1),
    )
    para(
        397,
        "前四个数值列评价旧任务 A 的完整召回，最后一列为重选策略对新任务 B 的自由生成词元正确率影响。跨领域按 CNN/DM、XSum、DialogSum、arXiv 的顺序循环换到下一个来源。",
        sz=11.2,
    )
    section(464, "旧答案的净增长从哪里来？")
    for i, (m, label) in enumerate([(model, "固定 160M"), (extra, "延长 A")]):
        a = jr("adaptive_post", m)
        y = 499 + i * 56
        text(38, y + 10, label, 11, navy, True)
        factors = [a.recovered, a.newly_correct, a.no_longer_correct]
        start = 153
        for u, c in zip(factors[:2], [green, blue]):
            rect(start, y, u * 0.93, 13, c)
            start += u * 0.93
        text(
            154,
            y + 32,
            f"恢复 {int(factors[0])} 条  +  新增 {int(factors[1])} 条  −  修坏 {int(factors[2])} 条  =  净增 {int(sum(factors[:2])-factors[2])} 条",
            10.8,
            slate,
        )
    key(157, 623, green, "A 后曾经全对，B 后失去")
    key(373, 623, blue, "A 后也未全对")
    note(
        647,
        "为什么要区分记忆恢复和重新学习",
        "固定 160M 新答对 154 条，其中 79 条恢复了旧答案，75 条在 A 后也未达到全对。扣除修坏的 3 条，净增 151 条。延长 A 后，新增答案中恢复旧记忆的比例更高。",
        95,
    )
    para(
        766,
        "监督预算只计入梯度损失的词元。动态重选会读完整参考答案，额外前向计算和标签访问都需要成本。",
        sz=10.6,
        leading=16,
    )


def domains_page():
    page(
        "哪类旧答案最容易恢复？",
        "09   /   分来源复核",
        "按来源拆开主实验。每种来源共 512 条旧摘要，其中只有部分在学 A 时全对、学 B 后失去完整答案。下表的分母只包含这些确实遗忘的样本。",
    )
    section(182, "四轮联合修复后重新全对的条数")
    rows = []
    for c, name in zip(domains + ["all"], dnames + ["合计"]):
        arms = subset(r, model=model, domain=c, branch="own", dose=32, passes=4)
        rows.append(
            [name, int(one(arms, rule="peak").lost)]
            + [
                int(one(arms, rule=k).recovered)
                for k in ["adaptive_error", "adaptive_peak", "adaptive_post", "full"]
            ]
        )
    table(
        201,
        ["来源", "确实遗忘", "重选首错", "重选峰值", "重选 NLL", "全量重放"],
        rows,
        [115, 88, 88, 88, 97, 88],
        30,
        10.8,
        (4,),
    )
    para(
        409,
        "在 CNN/DM 和 arXiv 上，重选首错恢复的旧答案更多。在 XSum 和 DialogSum 上，重选 NLL 更多。DialogSum 只有 54 条确实遗忘的样本，少量变化就能影响排名。",
        sz=11.6,
    )
    section(484, "只算恢复旧答案时，重选 NLL 有多大优势？")
    rows = []
    for title, m in [("固定 160M", model), ("延长 A", extra), ("70M", small)]:
        a = diff("adaptive_post", m, ref="adaptive_error", field="recovery")
        b = diff("adaptive_post", m, ref="equal", field="recovery")
        rows.append([title, pp(a.estimate), ci(a), pp(b.estimate), ci(b)])
    table(
        501,
        ["恢复率差值", "相对首错", "95% 区间", "相对等量整段", "95% 区间"],
        rows,
        [118, 89, 115, 119, 123],
        30,
        10.6,
        (0,),
    )
    para(648, "分母为各组确实遗忘的旧答案，按种子整组重采样。单位为百分点。", sz=11)
    note(
        677,
        "主实验的 79 条和 78 条几乎打平",
        "重选 NLL 比重选首错多恢复 1 条旧答案，却多学会了 35 条原本也没答对的答案。若把所有完整命中都算作恢复，就会高估它对旧记忆的相对优势。",
        102,
    )


def general():
    page(
        "峰值、首错和完整恢复是三个指标",
        "10   /   泛化与稳健性",
        "同一条答案可能在多处受损。单独恢复一个位置后，若能顺利生成更长的前缀，词元准确率会提高。整条全对还要求剩下的每个位置都能恢复。",
    )
    section(182, "条件变化后，独立修复的结论如何变化？")
    rows = []
    for title, m, scope, dose in [
        ("160M · 32 步", model, "all", 32),
        ("延长 A · 32 步", extra, "all", 32),
        ("70M · 32 步", small, "all", 32),
        ("160M · 跨领域", model, "cycle", 32),
        ("160M · 80 步", model, "all", 80),
        ("160M · 8 步", model, "all", 8),
    ]:
        if not len(subset(e, model=m, dose=dose, method="solo", scope=scope)):
            continue
        k = effect("peak", m=m, dose=dose, scope=scope)
        f = effect("error", "vs_peak", m, dose=dose, scope=scope)
        rows.append([title, pp(k.estimate), ci(k), pp(f.estimate), ci(f)])
    table(
        202,
        ["独立修复", "峰值 − 随机", "95% 区间", "首错 − 峰值", "95% 区间"],
        rows,
        [146, 95, 114, 95, 114],
        26,
        10.4,
        (0,),
    )
    para(
        406,
        "每行都是 2,048 条旧答案、32,768 次独立更新。比较的是同一组未被两方直接监督的位置，单位为百分点。各行共享抽样，不能视作额外的独立重复。",
        sz=11.3,
    )
    section(474, "联合修复时，优化目标决定选择")
    rows = []
    for k in ["adaptive_error", "adaptive_peak", "adaptive_post", "full"]:
        a = jr(k)
        b = jr(k, extra)
        rows.append([short(k), pp(a.a_exact), pp(a.a_token), pp(b.a_exact), pp(b.a_token)])
    table(
        493,
        ["四轮联合修复", "固定 · 全对", "固定 · 词元", "延长 · 全对", "延长 · 词元"],
        rows,
        [168, 99, 99, 99, 99],
        29,
        10.8,
        (0, 2),
    )
    note(
        663,
        "首错让更多词元重新可用，最高 NLL 更有利于全对",
        "在固定和延长两组的三种动态规则中，重选首错的词元增益最高，重选 NLL 的完整召回增益最高。若允许 16 倍监督量，全量重放在两组都恢复了更多完整答案。",
        109,
    )


def tradeoffs():
    page(
        "把一半预算留给新任务，会怎样？",
        "11   /   跨领域代价",
        "把 160M 的新任务换到下一个领域。在同一批检查点上，比较四轮修复的代价。A 用当前最高 NLL，B 用当前首错。两者每轮都重新定位。",
    )
    section(181, "旧任务的收益与新任务的损失  ·  单位为百分点")
    t = read("tradeoff")
    coords = []
    for k, label in [
        ("all_A", "全部给 A"),
        ("half", "只用一半给 A"),
        ("balanced", "A、B 各一半"),
        ("matched_full", "等量整段对照"),
    ]:
        arm = subset(t, rule=k, reference="baseline")
        a = one(arm, metric="a_exact").estimate * 100
        b = one(arm, metric="b_token").estimate * 100
        coords.append((label, a, b))
    for tick in range(-3, 7):
        x = 309 + tick * 45
        line(x, 216, x, 374, slate if tick == 0 else "#D6E1E5", 1 if tick == 0 else 0.6)
        text(x, 207, str(tick), 9, slate, False, "m")
    for j, (label, a, b) in enumerate(coords):
        y = 232 + j * 40
        text(38, y + 6, label, 11.5, navy, True)
        rect(309, y - 7, a * 45, 16, green)
        rect(309 + b * 45, y - 7, -b * 45, 16, orange)
        text(316 + a * 45, y + 5, f"+{a:.2f}", 10.4, green, True)
        text(302 + b * 45, y + 5, f"{b:.2f}", 10.4, orange, True, "r")
    key(172, 402, orange, "B 词元正确率变化")
    key(354, 402, green, "A 完整召回率变化")
    para(
        438,
        "全部给 A 和等量整段对照都使用 256 个 A 监督位置。只用一半给 A 的对照保留 128 个 A 位置。平分预算时保留完全相同的 A 样本，并另加 128 个 B 监督位置。",
        sz=11.5,
    )
    section(512, "固定 A 的一半预算后，额外监督 B 的效果")
    rows = []
    for ref, tag in [("all_A", "相对全部给 A"), ("half", "相对只用一半给 A")]:
        u = one(t, rule="balanced", reference=ref, metric="a_exact")
        v = one(t, rule="balanced", reference=ref, metric="b_token")
        rows.append([tag, pp(u.estimate), ci(u), pp(v.estimate), ci(v)])
    table(
        530,
        ["A、B 各一半", "A 全对", "95% 区间", "B 词元", "95% 区间"],
        rows,
        [162, 75, 126, 75, 126],
        32,
        10.8,
        (1,),
    )
    note(
        651,
        "减少对 A 的更新本身就会减轻对 B 的损害",
        "只用一半预算训练 A 后，B 的降幅已缩小到 1.58 个百分点。加入 B 监督进一步保住了 1.06 个百分点，但 A 的全对增益又少了 1.27 个百分点。这里的 B 仍是训练样本。",
        105,
    )
    para(784, "两根柱子使用不同的评价指标，不能直接相减得到总收益。", sz=10.9)


def dose_page():
    page(
        "学 B 越久，旧答案越难修吗？",
        "12   /   训练时点",
        "同一条训练轨迹在第 8、32 和 80 步分别保存，然后从各自检查点重新启动修复。三个时点使用相同的 2,048 条 A，原本完整答对的有 488 条。",
    )
    t = subset(raw("retention"), model=160, branch="own")
    section(179, "训练 B 期间，A 与 B 的自由生成词元正确率")
    for tick in range(0, 41, 10):
        y = 391 - tick * 4.35
        text(74, y + 3, str(tick) + "%", 10, slate, False, "r")
        line(87, y, 596, y, "#D6E1E5", 0.7)
    for k, c in [("token", green), ("Bfree", orange)]:
        past = None
        for step in (8, 32, 80):
            val = t[t.dose == step][k].mean()
            x = 97 + (step - 8) * 6.2
            y = 391 - 435 * val
            if past:
                line(*past, x, y, c, 2.3)
            dot(x, y, c, 4.4)
            text(x + 9, y - 7 if (step == 80) == (k == "Bfree") else y + 16, pct(val), 10.4, c, True)
            text(x, 413, f"{step} 步", 11, slate, False, "m")
            past = (x, y)
    key(176, 445, green, "旧任务 A")
    key(376, 445, orange, "新任务 B")
    section(491, "同样修复四轮后，完整召回率能提高多少？")
    rows = []
    for d in [8, 32, 80]:
        f = diff("adaptive_post", dose=d)
        rows.append(
            [
                f"{d} 步",
                int(t[t.dose == d].lost.sum()),
                pp(jr("adaptive_post", dose=d).a_exact),
                pp(jr("equal", dose=d).a_exact),
                pp(f.estimate),
                ci(f),
            ]
        )
    table(
        512,
        ["训练 B", "遗忘条数", "重选 NLL", "等量整段", "配对差", "95% 区间"],
        rows,
        [78, 84, 91, 90, 80, 141],
        31,
        11,
        (1,),
    )
    note(
        669,
        "从 32 步到 80 步，修复的绝对收益缩小",
        "重选最高 NLL 后，完整召回增益从 7.37 降到 2.78 个百分点。B 在训练中逐渐学会了更多新内容，同时 A 的遗忘程度也在变化。仅凭这三个时点还无法把两者的影响分开。",
        102,
    )


def profile():
    page(
        "遗忘是否集中在少数位置？",
        "13   /   按 KL 排名复核",
        "这次把学 B 后仍全对的答案也放回样本。只在 A 后已经全对的摘要中，按每条摘要的 KL 从高到低排列 16 个位置，检查给出正确前缀时，有多少预测从对变错。",
    )
    x = subset(read("concentration"), dose=32)
    section(180, "训练 B 后的新增错误率  ·  按每条摘要内 KL 大小排名")
    for tick in range(0, 101, 25):
        y = 409 - tick * 1.87
        text(75, y + 3, f"{tick}%", 9, slate, False, "r")
        line(87, y, 596, y, "#D5DFE4", 0.7)
    for code, c in [(model, blue), (small, orange), (extra, green)]:
        curve = subset(x, model=code).sort_values("rank")
        last = None
        for j, v in enumerate(curve.error_rate):
            xx = 97 + 32 * j
            yy = 409 - v * 187
            if last:
                line(*last, xx, yy, c, 1.8)
            dot(xx, yy, c, 3.2)
            last = (xx, yy)
    for j in range(16):
        text(97 + 32 * j, 430, j + 1, 9, slate, False, "m")
    key(102, 461, blue, "固定 160M，488 条")
    key(283, 461, orange, "70M，532 条")
    key(440, 461, green, "延长 A，1,855 条")
    section(504, "KL 第一位与第二位的新增错误率差  ·  百分点")
    rows = []
    for m, n in [(model, "固定 160M"), (small, "70M"), (extra, "延长 A")]:
        a = one(x, model=m, rank=1)
        b = one(x, model=m, rank=2)
        rows.append(
            [
                n,
                pct(a.error_rate),
                pct(b.error_rate),
                pp(b.peak_gap),
                f"[{100*b.lo:.2f}, {100*b.hi:.2f}]",
            ]
        )
    table(
        522,
        ["组别", "第一位", "第二位", "配对差", "95% 区间"],
        rows,
        [139, 95, 95, 94, 141],
        29,
        11,
        (0,),
    )
    note(
        662,
        "错误集中在前几位，第二位也经常答错",
        "固定 160M 组中，峰值处有 452/488 条从对变错，第二位有 403 条。按 A 后最高 NLL 选位置则有 250 条。KL 和错误率都依赖 B 后的输出，这个关系只能用于回顾性诊断。",
        103,
    )
    para(789, "本页的分母包括仍全对的答案，故与第 5 页仅看确实遗忘样本的比例不同。", sz=10.8)


def next_page():
    page(
        "下一轮先检验什么？",
        "14   /   可证伪的方向",
        "目前支持的结论是，KL 峰值富集了错误，修复它有时能恢复其他位置。要判断是否存在稳定的记忆入口，还要把位置、原始难度和学习强度分开。",
    )
    for i, (title, s1, s2) in enumerate(
        [
            (
                "训练前，预测哪一位将从对变错",
                "把 A 时已答对的位置作为候选，预测 B 后的首次新增错误。固定 A 后，对同领域不同 B 批次做盲测。",
                "若正确配对的预测与互换后的结果仍相近，就只把方法当作旧任务脆弱度评分。",
            ),
            (
                "训练后，区分一次提示能救回的样本",
                "先看正确前缀下有几处错误。只有一处时比较强制词元与权重修复。多处时动态重选首错、KL 峰值或最高 NLL。",
                "匹配位置和原始难度后，再看是否恢复下文。若效果消失，入口解释就需要收窄。",
            ),
            (
                "修复时，让成本口径更接近实际使用",
                "在新模型和更长文本上固定总计算量、参考答案读取量与新任务损失上限，对比动态稀疏修复与整段重放。",
                "以旧任务确实恢复的条数为主终点，同时要求新任务保持率达标。检验收益能否延续到下一轮训练。",
            ),
        ]
    ):
        y = 189 + i * 143
        section(y, f"0{i+1}   " + title)
        para(y + 27, s1, sz=11.5)
        para(y + 79, s2, sz=11.5, c=green)
    rect(38, 614, 564, 168, faint)
    text(53, 639, "证据边界与不确定性", 13, navy, True)
    para(
        664,
        "八组种子整体重采样，四个来源跟随同一组共同抽取。配对差使用 95% 百分位区间，枚举全部 6,435 种抽样计数。只有八组，多个探索性比较未做多重性校正。",
        53,
        11.2,
        529,
        17,
    )
    para(
        722,
        "范围限于两个小型 Pythia 模型、16 词元摘要和顺序微调。新实验没有主题分类头。尚未检验持续预训练、长答案、一般知识或精确措辞之外的语义保留。",
        53,
        11.2,
        529,
        17,
    )


def original_page():
    page(
        "原始 CNN/DailyMail 实验的 22 行",
        "15   /   上轮对照",
        "此页沿用 Report 3 的类别增量实验。160M，三个种子，两个任务顺序，共 384 条，B 训练 80 步。仅供对照，与本轮不同样本、不同训练目标的结果分开。",
    )
    old = read("previous", keep_default_na=False)
    rows = []
    for name, hit, u, v in old.itertuples(index=False, name=None):
        name = name.replace(" · one-step forecast", " · 1 step")
        rows.append([name, hit, u, v])
    table(
        169,
        ["Idea and metric", "Top-1", "Key mean", "Non-key mean"],
        rows,
        [273, 129, 77, 85],
        24,
        9.4,
        (3, 17, 21),
    )
    para(
        748,
        "第 20 项均值为监督以外 15 位的正确率增益。预测列 N/A 代表回顾性诊断。原实验的完整方法、位置资格与对应修复表保留在 Report 3。",
        sz=11.1,
    )
    pdf.linkURL(repo.replace("/report4", "/report3"), (36, H - 796, 602, H - 740), relative=0)


if __name__ == "__main__":
    for draw in (
        cover,
        setup,
        positions,
        specificity,
        key_loss,
        individual,
        joint_page,
        adaptive,
        domains_page,
        general,
        tradeoffs,
        dose_page,
        profile,
        next_page,
        original_page,
    ):
        draw()
    pdf.save()
