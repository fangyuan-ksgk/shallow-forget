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
file = D / "Shallow-Forget-Selection.pdf"
p = Canvas(str(file), pagesize=(W, H), invariant=1)
p.setTitle("Shallow Forget 14 | 选中一个位置后，还能继续写对吗？")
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
    txt(36, 34, "SHALLOW FORGET     /     14       +       " + s, 11, teal, True)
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


def title(y, s):
    txt(36, y, s, 16, ink, True)


def data(k):
    return pd.read_csv(D / (k + ".csv"))


from labels import labels

c = data("scores").set_index(["study", "arm", "policy", "M", "idea"]).sort_index()


def get(k, m=4, study="class", arm="topics", policy="eligible"):
    return c.loc[(study, arm, policy, m, k)]


def pp(v):
    return f"{v*100:+.1f}" if abs(v) > 0.00049 else "0.0"


head(
    1,
    "RECOVERY",
    "选一个位置，给到这里，后面 4 位还能自己写对吗？",
    "原始 CNN/DailyMail 新闻实验。6 次训练，Pythia-160M，125 个原本全对、后来答错的案例。在第 1 至 12 位选分数最优的位置 k。",
)
title(151, "给到第 k 位，接下来 4 位全对的比例")
legend(663, 150, teal, "给到 k")
legend(830, 150, navy, "只给到 k - 1")
for idx, k in enumerate(["5B", "16", "12B", "fixed1", "15"]):
    q = get(k)
    y = 188 + 57 * idx
    txt(39, y + 16, ("#" + k + "    " if idx != 3 else "") + labels[k], 13, ink, True)
    for j, (v, color) in enumerate([(q.exact, teal), (q.minus, navy)]):
        box(272, y + j * 18, v * 1120, 12, color)
        txt(282 + v * 1120, y + 10 + j * 18, pc(v), 12, color, True)
rule(36, 477, 994, 477)
title(510, "具体例子  /  假设选中第 5 位，两次都只检查第 6 至 9 位")
for i, t in enumerate(["给到第 5 位", "给到第 4 位"]):
    y = 539 + 39 * i
    txt(40, y + 16, t, 13)
    for j in range(1, 17):
        col = teal if j <= 5 - i else navy if 6 <= j <= 9 else rust if j == 5 else pale
        box(217 + (j - 1) * 45, y, 41, 23, col)
        txt(237 + (j - 1) * 45, y + 16, j, 11, white if j <= 9 else grey, True, "c")
band(
    "绿色为给出的前缀，蓝色为计分部分。第二次让模型自己生成橙色位置，后面仍由模型生成。",
    "5B 有 64 / 125 个案例续写成功，其中 32 个即使不给选中的那一位也会成功。原始样本较小，完整排序仍有不确定性。",
)
p.showPage()
keys = list(labels)[:24]
for page, part in enumerate([keys[:12], keys[12:]], 2):
    head(
        page,
        "ALL IDEAS   /   " + str(page - 1),
        "全部想法按原顺序比较  ·  " + ("1 至 10" if page == 2 else "11 至 20，含 12B 及两种拥挤度方向"),
        "同一批 125 个遗忘案例。打乱列在同一次训练的案例间重分配所选位置，保持整组提示长度分布不变。差值及净增按百分点计。",
    )
    xs = [45, 404, 502, 606, 701, 793, 890, 977]
    row(157, xs, ["想法", "可用阶段", "平均 k", "后 4 位全对", "打乱", "差值", "少给一位", "净增"], True)
    for i, k in enumerate(part):
        q = get(k)
        row(
            195 + i * 36,
            xs,
            [
                ("#12" if k == "12low" else "#" + k) + "   " + labels[k],
                dict(pre="学 B 前", diagnostic="诊断", step1="学 B 一步")[q.stage],
                f"{q.k:.2f}",
                pc(q.exact),
                pc(q.null_exact),
                pp(q.lift),
                pc(q.minus),
                pp(q.net),
            ],
            i=i,
        )
    if page == 2:
        band(
            "打乱差值检验每条答案是否选到了适合它的位置。净增比较的是同一条答案、同一个 4 位窗口。",
            "两项可以差很多。例如前缀相似度的净增为 20.0 个百分点，但与打乱位置相比低 0.8 个百分点。",
        )
    else:
        band(
            "诊断行沿用原分类，按分数最高位做探索性干预。第 20 项用到事后修复结果，无法用于提前选位。",
            "第 12 项分别取最高分和最低分。第 9 项取最低分。其他想法取最高分，并列选最早位置。",
        )
    p.showPage()
head(
    4,
    "TRANSFER",
    "换一批旧摘要和新任务，哪些方法还有用？",
    "CNN/DailyMail、XSum、DialogSum、arXiv。每个 A 从同一权重分别学习两批同来源 B。加长 A 训练的 Pythia-160M，B 更新 32 步。",
)
title(148, "后 4 位全对率  /  B1 有 1,796 个遗忘案例，B2 有 1,799 个")
xs = [47, 410, 550, 670, 825, 968]
row(194, xs, ["方法", "B1 全对", "B1 减打乱", "B1 净增", "B2 全对", "B2 减打乱"], True)
for i, k in enumerate(["fixed1", "1", "2", "5B", "12", "12B", "12B_L11", "14", "15", "16"]):
    u, v = [get(k, 4, "m160", a) for a in ["own", "repeat"]]
    row(
        233 + i * 36,
        xs,
        [
            ("" if k == "fixed1" else ("#12B  " if k == "12B_L11" else "#" + k + "  ")) + labels[k],
            pc(u.exact),
            pp(u.lift),
            pp(u.net),
            pc(v.exact),
            pp(v.lift),
        ],
        i=i,
    )
txt(
    37,
    604,
    "净增与打乱差值按百分点计。B2 只从正确上下文记录推得整段全对率。B1 另做逐步生成，能直接测量少给一位的结果。",
    12.5,
    grey,
)
band(
    "12B 在 B1 比打乱高 3.1 个百分点，B2 缩小到 1.4 个百分点。",
    "在两边都忘掉的 1,744 条 A 中，直接交换 B1 与 B2 的选位，12B 的全对率只从 38.1% 降至 37.8%。匹配特定 B 的证据较弱。",
)
p.showPage()
head(
    5,
    "HORIZON",
    "接对第一个词很容易，连续写对八个词困难得多",
    "每个 M 都重新在前 16 - M 位选最优候选，保证每次都能检查完整的 M 位。下图是原始新闻实验的结果。",
)
title(150, "自由续写连续 M 位全对率")
colors = [teal, navy, rust, muted]
for i, (k, col) in enumerate(zip(["5B", "16", "12B", "fixed1"], colors)):
    legend(435 + i * 137, 148, col, "#" + k if i != 3 else "固定第 1 位")
for t in range(0, 101, 25):
    y = 418 - t * 2.3
    rule(89, y, 964, y)
    txt(79, y + 4, f"{t}%", 11, grey, a="r")
for i, m in enumerate([1, 2, 4, 8]):
    x = 123 + 222 * i
    for j, (k, col) in enumerate(zip(["5B", "16", "12B", "fixed1"], colors)):
        v = get(k, m).exact
        box(x + 42 * j, 418 - v * 230, 36, v * 230, col)
        txt(x + 42 * j + 18, 410 - v * 230, pc(v), 10, col, True, "c")
    txt(x + 79, 442, f"M = {m}", 13, grey, True, "c")
title(492, "如果坚持用原先在全部位置选出的第一名，会怎样？")
for i, k in enumerate(["5B", "16", "12B"]):
    q = get(k, policy="original")
    txt(43, 529 + 35 * i, "#" + k + "   " + labels[k], 13, ink, True)
    txt(414, 529 + 35 * i, f"可测 {int(q.n)} / 125", 13, grey)
    txt(624, 529 + 35 * i, f"后 4 位全对 {pc(q.exact)}", 13, teal, True)
    txt(862, 529 + 35 * i, f"打乱 {pc(q.null_exact)}", 12, grey)
band(
    "原始第一名落在第 13 至 16 位时，剩下的位数不够，单列为无法检验。",
    "选中的位置可能早于首错，局部窗口成功不代表整段恢复。主表按同等窗口长度比较，另外提供严格沿用原始第一名时的覆盖率。",
)
p.showPage()
head(
    6,
    "ORIGINAL TOP 1",
    "保留原始第一名，后 4 位能写对多少？",
    "先在原方法所有可选位置取第一名。若第一名晚于第 12 位就不改选，只汇报剩余长度足够的案例。各行分母不同，保留率一并列出。",
)
for j, part in enumerate([keys[:12], keys[12:]]):
    x = 36 + 491 * j
    titles = ["编号", "可测 / 125", "覆盖率", "后 4 位全对", "打乱"]
    for i, k in enumerate([""] + part):
        y = 157 + i * 35
        if not i or i % 2:
            box(x, y - 21, 467, 30, navy if not i else pale)
        if i:
            q = get(k, policy="original")
            line = [
                {"12": "12 高", "12low": "12 低"}.get(k, k),
                f"{int(q.n)} / 125",
                pc(q.n / 125),
                pc(q.exact),
                pc(q.null_exact),
            ]
        else:
            line = titles
        for a, (v, dx) in enumerate(zip(line, [14, 175, 260, 370, 455])):
            txt(x + dx, y, v, 12, ink if i else white, a == 0 or not i, "l" if a == 0 else "r")
band(
    "16 的原始第一名在 110 条中可测，58 条成功。5B 在 119 条中可测，62 条成功。",
    "这两项都是训练 B 前可计算的分数。原来只用于诊断的 4、5A、8、18、20 没有历史选位，这里用原始分数最高位补做比较。",
)
p.showPage()
p.save()
with pymupdf.open(file) as f:
    for i, name in enumerate(["main", "early", "later", "transfer", "horizon", "original"]):
        f[i].get_pixmap(matrix=pymupdf.Matrix(1.38, 1.38)).save(D / (name + ".png"))
