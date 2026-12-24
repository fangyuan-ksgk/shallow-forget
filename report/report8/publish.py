"""Build the first-error PDF and the full workbook after running analysis scripts."""

from pathlib import Path
import numpy as np, pandas as pd, json

D = Path(__file__).resolve().parent
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import io, re, pymupdf, math

base = "Shallow-Forget-First-Lost"
labels = ["想法与指标", "1. 可预测性 Top-1", "2. Key 词元均值", "3. 非 Key 词元均值"]
tabs = json.loads((D / "tables.json").read_text())
coverage = pd.read_csv(D / "coverage.csv")


def make(group, model="class", src="all", target="err"):
    return tabs["|".join([model, src, group, target])]


main = make("strict")
first = "旧摘要 A 原本 16 位全部答对，学习 B 后出现错误。Key 取贪心生成中第一次偏离参考答案的位置。共 125 条，位置从 1 开始。"
failed = (
    "只要学习 B 后不能完整复现就进入本表。379 条中有 254 条原本就答不全，因此这里的首错可能早已存在。"
)
short = "学 B 后正确前缀严格变短，包含 125 条原本全对的摘要和 104 条原本答对部分前缀的摘要。Key 仍取学 B 后的首错。"
late = (
    "仅保留 125 条中首错在第 2 至 16 位的 59 条。预测规则仍在原来的位置范围内选择，猜第 1 位仍算未命中。"
)
peak = "与主表完全相同的 125 条摘要，将标签切换为正确前缀下全词表 KL 最大的位置，用于分离标签变化和样本变化。"
sheets = []
for group, target, name, desc in [
    ("strict", "err", "首错 · 主表 125", first),
    ("failed", "err", "全部首错 379", failed),
    ("shorter", "err", "前缀缩短 229", short),
    ("later", "err", "首错靠后 59", late),
    ("strict", "peak", "同样本 KL 125", peak),
    ("legacy", "peak", "旧定义 KL 384", "原始 CNN/DailyMail 表，所有 384 条均按 KL 峰值评分。"),
]:
    sheets.append(
        (name, "CNN/DailyMail    /    Pythia-160M    /    " + name, desc, make(group, target=target))
    )
for model in ["160M", "70M", "160M + A"]:
    for g, lab in [("strict", "遗忘"), ("failed", "首错")]:
        for s, dom in zip(
            ["all", "cnn", "xsum", "dialog", "arxiv"], ["合并", "CNN", "XSum", "Dialog", "arXiv"]
        ):
            cnt = coverage.query("model==@model & source==@s & cohort==@g & target=='err'").total.iloc[0]
            n = model + " " + dom + " " + lab
            sheets.append(
                (
                    n,
                    "顺序摘要    /    " + n,
                    f"同来源 B1 训练 32 步，{cnt} 条。遗忘要求 A 后全对，首错包含所有 B 后答错的摘要。Pending 为该实验无测量。",
                    make(g, model, s),
                )
            )
book = Workbook()
book.remove(book.active)
navy = "122F44"
green = "006F65"
blue = "216CA5"
grey = "466074"
light = "EFF5F7"
orange = "A64A0A"
white = "FFFFFF"
for number, (tab, title, note, rows) in enumerate(sheets):
    s = book.create_sheet(tab)
    s.freeze_panes = "B5"
    s.sheet_view.showGridLines = False
    s.sheet_view.zoomScale = 85
    s.sheet_properties.pageSetUpPr.fitToPage = True
    s.page_setup.orientation = "landscape"
    s.page_setup.paperSize = s.PAPERSIZE_A4
    s.page_setup.fitToWidth = 1
    s.page_setup.fitToHeight = 1
    s.sheet_properties.tabColor = green if number < 6 else blue
    for col, w in zip("ABCD", [70, 32, 24, 24]):
        s.column_dimensions[col].width = w
    for line, values in enumerate([[title], [note], [], labels] + rows, 1):
        if line <= 2:
            s.merge_cells(start_row=line, end_row=line, start_column=1, end_column=4)
        s.row_dimensions[line].height = {1: 36, 2: 34, 3: 6, 4: 28}.get(line, 24)
        for j, v in enumerate(values, 1):
            fmt = "General"
            if line > 4 and j == 2 and v.endswith("%") and not v.startswith("High"):
                v = float(v[:-1]) / 100
                fmt = "0.00%"
            if line > 4 and j > 2 and v != "Pending":
                v = float(v)
                fmt = "0.0000E+00" if abs(v) > 1e6 else "0.0#####"
            cell = s.cell(line, j, v)
            cell.number_format = fmt
            cell.font = Font(
                name="Calibri",
                size=14 if line == 1 else 11,
                color=white if line in [1, 4] else orange if v == "Pending" else navy,
                bold=line in [1, 4],
            )
            cell.fill = PatternFill(
                "solid",
                fgColor=navy if line == 1 else green if line == 4 else light if line % 2 == 0 else white,
            )
            cell.alignment = Alignment(
                vertical="center",
                horizontal="left" if j == 1 else "right",
                indent=1,
                wrap_text=line == 2,
            )
    s.auto_filter.ref = "A4:D26"
    s.print_area = "A1:D26"
book.save(D / (base + ".xlsx"))
check = load_workbook(D / (base + ".xlsx"))
assert len(check.worksheets) == 36
for sheet, (tab, _, _, rows) in zip(check, sheets):
    assert sheet.title == tab and sheet.max_row == 26 and sheet.max_column == 4
    for i, row in enumerate(rows, 5):
        for cell, ref in zip(sheet[i], row):
            if isinstance(cell.value, str):
                assert cell.value == ref
            else:
                assert math.isclose(
                    cell.value, float(ref.rstrip("%")) / (100 if ref.endswith("%") else 1)
                )
for f, path in [
    ("Z", "droid/DroidSansFallbackFull"),
    ("R", "dejavu/DejaVuSans"),
    ("B", "dejavu/DejaVuSans-Bold"),
]:
    fm.registerFont(TTFont(f, "/usr/share/fonts/truetype/" + path + ".ttf"))
W, H = 1040, 815
buf = io.BytesIO()
p = Canvas(buf, pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 08 | 以首次贪心错误定位遗忘")


def rect(x, y, w, h, c):
    p.setFillColor(HexColor("#" + c))
    p.rect(x, H - y - h, w, h, fill=1, stroke=0)


def text(x, y, msg, sz=12, c=navy, b=False, right=False, maxw=970):
    spans = [
        ("B" if b else "R", z) if z[0] in "·—" or z[0].isascii() else ("Z", z)
        for z in re.findall(r"[\x00-\x7f·—]+|[^\x00-\x7f·—]+", msg)
    ]
    w = sum(fm.stringWidth(z, f, sz) for f, z in spans)
    assert w <= maxw, (msg, w, maxw)
    if right:
        x -= w
    p.setFillColor(HexColor("#" + c))
    for f, z in spans:
        p.setFont(f, sz)
        p.drawString(x, H - y, z)
        x += fm.stringWidth(z, f, sz)


def heading(i, title, sub):
    rect(0, 0, W, 6, green)
    text(32, 32, "SHALLOW FORGET     /     08      +      ALL 22 IDEAS", 11, green, True)
    text(1008, 32, f"24 DEC 2026       /       {i:02d}     OF     10", 11, grey, True, True)
    text(32, 68, title, 24, navy, True)
    text(32, 95, sub, 13, grey)


def foot(lines):
    rect(32, 715, 976, 1, "CADAE1")
    for j, ln in enumerate(lines):
        text(34, 740 + 24 * j, ln, 12.3, grey)


def table(i, title, sub, rows, notes):
    heading(i, title, sub)
    rect(32, 113, 976, 30, green)
    for k, row in enumerate([labels] + rows):
        y = 133 if k == 0 else 134 + 25 * k
        if k % 2 == 0 and k:
            rect(32, y - 17, 976, 25, light)
        for j, (x, v, w) in enumerate(zip([44, 705, 849, 995], row, [474, 182, 139, 140])):
            if i == 10 and j >= 2 and k and v != "Pending":
                v = f"{float(v):.5g}"
            text(
                x,
                y,
                v,
                12.3 if j else 12,
                (
                    white
                    if not k
                    else orange if v == "Pending" else grey if v == "N/A" else blue if j == 1 else navy
                ),
                k == 0,
                j > 0,
                w,
            )
    foot(notes)
    p.showPage()


table(
    1,
    "首个丢失的词元    /    CNN/DailyMail 全部 22 项",
    first,
    main,
    [
        "Pythia-160M 类别增量实验。384 条摘要观测中有 128 条学完 A 后全对，3 条学完 B 后仍全对。另 256 条初始未完全掌握，主表排除。",
        "每项按可评分的真实 Key 计算命中率。第 9 项取最低分，第 12 项列两个方向，平局取最早。第 3A、11 项已看过 B 一步。N/A 表示不预测。",
        "两个均值按合格词元分别汇总，非 Key 包含其他所有合格位置，后续也可能出错。原始单位各异。第 20 项的 0.2192 表示提升 21.92 个百分点。",
    ],
)


def line(x, y, u, v, c=grey, w=1):
    p.setLineWidth(w)
    p.setStrokeColor(HexColor("#" + c))
    p.line(x, H - y, u, H - v)


def dot(x, y, c, r=4):
    p.setFillColor(HexColor("#" + c))
    p.circle(x, H - y, r, stroke=0, fill=1)


def center(x, y, msg, size=12, c=navy, b=False):
    text(x - fm.stringWidth(msg, "B" if b else "R", size) / 2, y, msg, size, c, b)


def tag(x, y, s, c):
    dot(x, y - 4, c, 5)
    text(x + 12, y, s, 12, c)


heading(
    2,
    "第 15 项命中 63 条，全部来自第 1 位",
    "在同一批 125 条上更换标签。为方便跨行比较，这一页把无法评分的真实位置计作未命中。主表仍按原规则使用各项合格分母。",
)
tag(365, 130, "预测 KL 峰值", blue)
tag(507, 130, "预测首错", green)
text(799, 130, "KL 峰值", 12, blue, True, True)
text(895, 130, "首错", 12, green, True, True)
text(994, 130, "首错靠后", 12, orange, True, True)
for n in range(0, 61, 10):
    x = 340 + 6.25 * n
    rect(x, 161, 1, 537, "D9E4E9")
    center(x, 154, str(n) + "%", 11, grey)
v = (
    coverage.query("model=='class' & source=='all'")
    .set_index(["idea", "direction", "cohort", "target"])
    .sort_index()
)
ordered = []
for row in main:
    k = row[0].split(",")[0].split()[-1]
    if row[1] == "N/A":
        continue
    for direction in (["high", "low"] if k == "12" else ["low" if k == "9" else "high"]):
        lab = row[0].split(" — ")[1].split(" · ")[0] + (
            (" (high)" if direction == "high" else " (low)") if k == "12" else ""
        )
        ordered.append((k, direction, lab))
for k, lab in [("first", "Always first"), ("old", "A token NLL"), ("entropy", "A entropy")]:
    ordered.append((k, "high", lab))
for i, (k, side, lab) in enumerate(ordered):
    y = 176 + 25.4 * i
    vv = v.loc[(k, side)]
    a, b, c = [
        vv.loc[(g, t), "all_rate"] for g, t in [("strict", "peak"), ("strict", "err"), ("later", "err")]
    ]
    if i == 18:
        line(32, y - 14, 1008, y - 14, "BED0DC")
    text(34, y + 4, lab, 12, navy, i >= 18 or k == "15")
    line(340 + a * 625, y, 340 + b * 625, y, "B7C8D2", 2)
    for value, col, off, end in [(a, blue, -1, 799), (b, green, 1, 895), (c, orange, 0, 994)]:
        if end < 994:
            dot(340 + value * 625, y + off, col)
        text(end, y + 4, f"{value:.1%}", 12, col, True, True)
foot(
    [
        "最后一列只看首错不在开头的 59 条。第 3B 项命中 14 条，旧模型熵命中 15 条。两个指标都只看 A，不能区分换了哪批 B。",
        "固定猜第 1 位命中 66/125。第 15 项有 114 次选第 1 位，实际命中 63/125。按每轮保留位置分布并打乱样本后，预计命中 48.27%。",
        "第 4、5A、8、18、20 项只做诊断或修复。第 5A 项记录何时失去正确预测，首错则是一次生成中最先出错的位置。",
    ]
)
p.showPage()
heading(
    3,
    "修复首错能带回更多词元，整条恢复仍然困难",
    "每次从同一份学完 B 的模型出发，只监督一个正确词元，独立更新一次。比较两种策略时，只统计双方都没有监督的 14 位。",
)
text(34, 139, "首错与 KL 峰值相隔多远？", 16, navy, True)
data = pd.read_csv(D / "keys.csv").query("model=='class' & strict")
diff = data.peak - data.err
for i in range(-15, 16):
    n = int((diff == i).sum())
    x = 58 + 30.6 * (i + 15)
    col = green if i > 0 else blue if i == 0 else orange
    if n:
        rect(x, 322 - n * 3.4, 22, n * 3.4, col)
        center(x + 11, 315 - n * 3.4, str(n), 11, col, True)
    if i % 3 == 0:
        center(x + 11, 340, f"{i:+d}" if i else "0", 11, grey)
line(48, 322, 1005, 322, "C5D3DC")
text(46, 179, "峰值早于首错    3 / 125", 14, orange, True)
text(46, 205, "同一位              47 / 125", 14, blue, True)
text(660, 179, "峰值晚于首错    75 / 125", 14, green, True)
text(
    45,
    371,
    "横轴为峰值位置减首错位置。例如 n41r0 样本 11，前两位正确，第 3 位开始答错，第 5 位的 KL 最大，差值为 +2。",
    13,
    grey,
)
line(32, 394, 1008, 394, "CADAE1")
text(34, 428, "选择首错相对其他位置的准确率增益", 16, navy, True)
tag(604, 427, "新闻类别增量  125 条", blue)
tag(813, 427, "四来源  475 条", green)
r = pd.read_csv(D / "repair.csv").query("model in ['class','160M'] & source=='all' & cohort=='strict'")
for i, (k, lab) in enumerate(
    [("peak", "对比 KL 峰值"), ("first", "对比固定第 1 位"), ("random_nonkey", "对比随机非 Key")]
):
    y = 453 + 65 * i
    text(38, y + 24, lab, 14, navy)
    for j, (m, c) in enumerate([("class", blue), ("160M", green)]):
        a = r.query("model==@m & against==@k").paired_gain14.item() * 100
        rect(225, y + 22 * j, a * 32, 15, c)
        text(235 + a * 32, y + 12 + 22 * j, f"+{a:.2f} pp", 12, c, True)
text(
    34,
    670,
    "整条恢复    /    新闻实验修首错恢复 10 条，修峰值恢复 11 条。四来源实验分别恢复 39 条和 45 条。",
    14,
    navy,
    True,
)
foot(
    [
        "pp 为百分点。两策略选择同一位置时差值为 0。随机非 Key 逐条遍历其余 15 个位置再平均。第 1 页第 20 项按各自未监督的 15 位计分。",
        "新闻实验中，首错与收益最大的修复位重合率为 40.11%（平局分摊）。14/125 条没有一个位置带来正收益。",
        "修复前面的错误会改变后续生成路径。该效果可解释部分收益，不能直接归因于某个位置独自存储了整条记忆。",
    ]
)
p.showPage()
heading(
    4,
    "什么最能预测开头就错？先看旧模型给首词的概率",
    "四来源实验中，475 条原本全对的摘要后来答错。229 条在首位出错，246 条在后面出错。这里仅预测两者的区别。",
)
text(34, 142, "旧模型对正确首词越没把握，首位出错越常见", 16, navy, True)
tag(713, 140, "新批次 B1", blue)
tag(841, 140, "新批次 B2", green)
buckets = pd.read_csv(D / "confidence_groups.csv")
for tick in range(0, 81, 20):
    y = 355 - 2.25 * tick
    line(90, y, 990, y, "D8E4EB")
    text(78, y + 4, str(tick) + "%", 11, grey, False, True)
for i, lab in enumerate(["最高", "较高", "较低", "最低"]):
    x = 203 + i * 222
    for j, (name, c) in enumerate([("B1", blue), ("B2", green)]):
        v = buckets.query("sample==@name").iloc[i]
        tx = x - 76 + 79 * j
        h = v.rate * 225
        rect(tx, 355 - h, 73, h, c)
        center(tx + 36, 346 - h, f"{v.rate:.1%}", 12, c, True)
    text(x - 14, 378, lab, 13, navy, True)
text(
    33,
    407,
    "按首词概率从高到低等分四组。B1 从最高组的 33/119 升至最低组的 84/119。B2 使用相同的 A 和另一批同来源新摘要。",
    13,
    grey,
)
line(32, 429, 1008, 429, "CADAE1")
text(34, 461, "同来源、同一轮内比较首错在开头与靠后的样本", 16, navy, True)
text(751, 460, "B1 AUC", 12, blue, True, True)
text(855, 460, "B2 AUC", 12, green, True, True)
text(994, 460, "新闻 AUC", 12, grey, True, True)
reps = pd.read_csv(D / "replication.csv")
for i, (k, label) in enumerate(
    [
        ("nll", "正确首词概率低"),
        ("small_margin", "正确首词领先第二候选的分数少"),
        ("entropy", "首词预测分布的熵高"),
        ("cloud", "提示前加 cloud 后首词损失变化大"),
    ]
):
    y = 499 + 41 * i
    text(36, y + 4, label, 13, navy)
    a, b, c = reps[k]
    line(335, y, 655, y, "DFE9ED", 2)
    for j, (v, color, end) in enumerate([(a, blue, 751), (b, green, 855), (c, grey, 994)]):
        if j < 2:
            dot(335 + (v - 0.50) * 1280, y + (-3 if j == 0 else 3), color, 5)
        text(end, y + 4, f"{v:.3f}", 13, color, True, True)
for n in range(50, 76, 5):
    center(335 + (n - 50) * 12.8, 653, f"{n/100:.2f}", 11, grey)
text(
    34,
    687,
    "AUC 衡量一对样本中把首位出错者排得更靠前的概率，平局计一半。0.5 表示随机。四分组柱图用于描述，AUC 在组内比较。",
    12,
    grey,
)
foot(
    [
        "B1 中正确首词负对数概率（NLL）的 AUC 为 0.682，领先候选分差 0.009，按种子重抽的 95% 差值区间为 [-0.002, 0.019]。",
        "比较 B 前的 29 个特征，每次留出一个种子，仅用其他七组挑选特征和方向。8 次有 7 次选中首词 NLL，整套选择程序留出 AUC 为 0.627。",
        "如果允许先学 B 一步，更新后的首词 NLL 达到 0.701。训练前特征不使用这一步。新闻实验有 125 条，在每轮内部比较。",
    ]
)
p.showPage()
heading(
    5,
    "DialogSum 的第 5 位能从前缀分叉预测出来吗？",
    "每条摘要从左到右，看其他摘要中还有多少条与它开头相同。加入下一个词元后，匹配数骤降的位置就是一个分叉点。",
)
text(34, 139, "最常见的峰值位置与分叉最强的位置都在第 5 位", 16, navy, True)
text(
    34,
    166,
    "示例    /    说话人标签被分成「 #」「Person」「1」「#」四个词元。第 5 位开始，摘要往往写出不同内容。",
    13,
    grey,
)
curves = pd.read_csv(D / "curves.csv").query("branch=='own'")
for i, (fields, cap, caption) in enumerate(
    [(["a_branch", "b_branch"], 2, "平均分叉分数"), (["observed", "fit_joint"], 0.15, "峰值位置占比")]
):
    top = 204 + i * 191
    text(35, top + 7, caption, 13, navy, True)
    tag(685, top + 6, "A 内部" if not i else "实际峰值", blue)
    tag(833, top + 6, "A 与 B1 匹配" if not i else "联合预测", green)
    base_y = top + 146
    for step in range(3):
        v = cap * step / 2
        y = base_y - 111 * step / 2
        line(78, y, 990, y, "DCE5EC")
        text(70, y + 4, f"{v:.1f}" if i == 0 else f"{v:.1%}", 11, grey, False, True)
    for j in range(16):
        x = 105 + 56.8 * j
        for h, (metric, col) in enumerate(zip(fields, [blue, green])):
            size = 111 * curves.iloc[j][metric] / cap
            rect(x - 19 + h * 20, base_y - size, 18, size, col)
        center(x, base_y + 18, str(j + 1), 12, orange if j == 4 else grey, j == 4)
text(
    34,
    602,
    "平均分叉分数    /    在每个位置取 log[(此前缀的匹配数 + 1) / (再匹配当前词元的条数 + 1)]，然后按摘要平均。A 内部排除自身。",
    13,
    navy,
)
text(
    34,
    633,
    "不指定位置编号或说话人标签，A、B1、B2 的分叉分数都在第 5 位最高。联合模型预测这里占 12.43%，实际为 58/512，即 11.33%。",
    13,
    navy,
)
text(
    34,
    664,
    "换 B2 后，预测为 12.33%，实际为 60/512，即 11.72%。这说明统计量能找到群体热点，单条摘要还需要另测。",
    13,
    navy,
)
foot(
    [
        "A 后固定同一模型，B1、B2 各 64 条同来源新摘要，分别训练 32 步。8 组各有 64 条 A，总计 512 条。两个分支共享同一批 A。",
        "联合模型在其他七组 B1 上拟合 16 个位置的概率，留出组的 B1 和 B2 均不参与拟合。图中展示预测概率均值，未用位置编号作为输入。",
        "这一页预测 KL 最大的位置，与首错分开。第 5 位的分叉与格式一致，但没有随机改变标签长度，无法确定因果。",
    ]
)
p.showPage()
heading(
    6,
    "加入 B 的信息，能预测哪一条摘要会变吗？",
    "固定旧摘要 A。每种方法从 16 个位置猜一个 KL 峰值。颜色比较同来源的两批新摘要，右侧另列第 5 位是否成为峰值的 AUC。",
)
mtr = pd.read_csv(D / "match_metrics.csv").query("source=='dialog' & target=='peak' & slot==5")
tag(337, 138, "B1 命中率", blue)
tag(486, 138, "B2 命中率", green)
text(845, 138, "B1 AUC", 12, blue, True, True)
text(989, 138, "B2 AUC", 12, green, True, True)
for tick in range(0, 31, 10):
    x = 310 + tick * 13
    line(x, 162, x, 432, "DEEAED")
    center(x, 453, str(tick) + "%", 11, grey)
for i, (k, lab) in enumerate(
    [
        ("slot5", "固定猜第 5 位"),
        ("a_branch", "A 前缀分叉"),
        ("fit_counts_A", "只用 A 的计数特征"),
        ("fit_counts_AB", "A 与 B 的计数特征"),
        ("fit_A", "A 计数和旧模型特征"),
        ("fit_joint", "A 与 B 联合模型"),
    ]
):
    y = 181 + i * 46
    text(36, y + 4, lab, 13, navy, i == 5)
    for j, (batch, col, end) in enumerate([("own", blue, 845), ("repeat", green, 989)]):
        row = mtr.query("metric==@k & branch==@batch").iloc[0]
        yy = y - 13 + 15 * j
        rect(310, yy, row.top1 * 1300, 12, col)
        text(318 + row.top1 * 1300, yy + 10, f"{row.top1:.1%}", 11, col, True)
        text(end, y + 4, f"{row.auc:.3f}", 13, col, True, True)
line(32, 475, 1008, 475, "CADAE1")
text(34, 508, "固定 A、交换 B 后，联合模型没有稳定识别出哪一批 B 会触发变化", 16, navy, True)
for i, ln in enumerate(
    [
        "对第 5 位而言，21 条在两批 B 下都出现峰值，415 条都没有，只有 76 条在两批间发生变化。",
        "用联合模型比较这 76 条各自在 B1、B2 下的第 5 位概率，只排对 38 条。仅用 A 与 B 的计数模型排对 42 条。",
        "联合模型相对只用 A 的模型，16 选 1 命中率在 B1 提升 2.54 个百分点，B2 提升 0.78 个百分点。两组区间均覆盖 0。",
    ]
):
    text(34, 541 + 30 * i, ln, 13, navy)
rect(32, 625, 976, 68, light)
text(
    46,
    650,
    "单独以首错训练    /    只看确实遗忘的样本，B1 第 5 位首错 14/54，B2 为 12/53。",
    14,
    green,
    True,
)
text(
    46,
    677,
    "只用 A 与联合模型的首错定位分别命中 27 和 26 条（B1），24 和 25 条（B2）。只有 5 个组能在组内对比第 5 位首错，结果不稳定。",
    12,
    grey,
)
foot(
    [
        "计数模型含共享前缀数、分叉程度、下一个词的熵和频数。A 模型另用旧模型 NLL、熵、提示敏感度和表征密度。",
        "联合模型加入 B 计数、隐藏状态匹配、示范前缀及输出层梯度近似。图表数据见 match_metrics.csv，切换 B 的检验见 which_b.csv。",
        "第 5 位 AUC 是在同一轮内比较有无该峰值的样本。每种方法都用了独立留出组或无拟合的规则，分析本身仍属探索性。",
    ]
)
p.showPage()
table(
    7,
    "所有学 B 后答错的摘要    /    379 条",
    failed,
    make("failed"),
    [
        "这一页只要求有首错。学 B 后仍逐字答对的 5 条没有首错，既不填第 1 位，也不计入非 Key 均值。",
        "固定选开头命中 260/379。第 15 项命中 248/379。原本没有学完的样本也可能被正确预测到首错，因此本页不单独用来判断遗忘。",
        "各行沿用第 1 页定义，完整分母见 coverage.csv。",
    ],
)
table(
    8,
    "正确前缀缩短的摘要    /    229 条",
    short,
    make("shorter"),
    [
        "举例来说，若原来第 7 位首次答错，现在第 3 位首次答错，第 3 位纳入本页。前两位仍然正确，因此两次生成在该处共享相同前缀。",
        "首错在第 1 位的有 149/229。第 20 项修首错相对修 KL 峰值在相同的 14 位上平均多恢复 10.89 个百分点。",
        "这是一种更宽的遗忘定义。首错没有提前但后面新增错误的样本不在此组。",
    ],
)
table(
    9,
    "同一批摘要改用 KL 峰值    /    125 条",
    peak,
    make("strict", target="peak"),
    [
        "每个位置都输入相同的正确前缀，计算 KL(学完 A 后的分布 || 学完 B 后的分布)，最大的位置作为本页对照。",
        "第 3B 项预测 KL 峰值命中 30/125，预测首错命中 37/125。第 15 项从 19/125 变成 63/125，增量主要来自位置偏好。",
        "全部 384 条的历史对照、首错靠后的 59 条和按来源拆分的数据可在配套 Excel 中查阅。",
    ],
)
table(
    10,
    "四来源复核    /    首错定义，475 条",
    "Pythia-160M 同来源顺序摘要。四个来源共 2,048 条，学 A 后完全掌握 488 条，继续学 B1 32 步后其中 475 条出错。",
    make("strict", "160M"),
    [
        "本页单列复核数据。8 项已有记录，另用逐词元 NLL 补算第 6 项。其余 13 项在这个不同实验中没有完整测量，标为 Pending。",
        "主表的 CNN/DailyMail 类别增量实验已复算全部 22 项。两个实验的训练目标、步数和样本均不同。",
        "固定猜第 1 位命中 229/475，高于第 2 项和第 12 项高分方向的 223/475。先验的首位偏好需要作为对照。",
    ],
)
p.save()
doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
doc.set_toc(
    [
        [1, s, i]
        for i, s in enumerate(
            [
                "首错主表",
                "定位与位置对照",
                "首错和修复",
                "首词置信度",
                "对话前缀分叉",
                "联合预测",
                "全部首错",
                "前缀缩短",
                "KL 同样本对照",
                "四来源复核",
            ],
            1,
        )
    ]
)
doc.save(D / (base + ".pdf"), garbage=4, deflate=True)
for i, n in enumerate(["results", "locations", "repair", "confidence", "branching", "joint"]):
    doc[i].get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6)).save(D / (n + ".png"))
for i in [0, 6, 7, 8, 9]:
    assert doc[i].get_text().count("MUST") == 22
print("All 36 worksheets and five PDF tables have 22 rows.")
