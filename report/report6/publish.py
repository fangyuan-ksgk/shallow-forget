"""Build complete three-column tables, positional appendix and spreadsheet."""

from tables import D, R, main, other, external, hdr, ids, na, support, read, idof
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import io, re, pymupdf, math

base = "Shallow-Forget-22-Ideas"
name = "CNN/DailyMail   /   Pythia-160M   /   类别增量"
full = "3 个种子，两种任务顺序。每轮先学 64 条 A，再学 64 条 B。A 训练 160 步，B 训练 80 步。共 384 条摘要观测，6,144 个位置。"
later = "仅保留原始 KL 峰值在第 2 至 16 位的 330 条观测。预测仍从原来 16 位中选择，保留每项原有的边界限制，未重新选峰。"
labels = ["想法与指标", "1. 可预测性 Top-1", "2. Key 词元均值", "3. 非 Key 词元均值"]
sheets = [
    ("CNN-DM 22", name, full, main),
    ("CNN-DM 2-16", name + "   /   峰值在第 2 至 16 位", later, other),
]
for m in ["160M", "70M", "160M + A"]:
    for d, dom in [
        ("all", "四来源合并"),
        ("cnn", "CNN-DM"),
        ("xsum", "XSum"),
        ("dialog", "DialogSum"),
        ("arxiv", "arXiv"),
    ]:
        n = "2,048" if d == "all" else "512"
        sheets.append(
            (
                m + " " + dom,
                m + "   /   " + dom + "   /   顺序摘要复测",
                f"同来源 B1 训练 32 步，共 {n} 条 A。复测 8 项，Pending 表示此设置下尚无完整测量。N/A 只用于不适用预测的项目。",
                external(m, d),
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
    s.sheet_properties.tabColor = green if number < 2 else blue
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
assert len(check.worksheets) == 17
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
p.setTitle("Shallow Forget 06 | 22 项完整结果与峰值位置")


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
    text(32, 32, "SHALLOW FORGET     /     06      +      ALL 22 IDEAS", 11, green, True)
    text(1008, 32, f"24 DEC 2026       /       {i:02d}     OF     04", 11, grey, True, True)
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
            if i == 4 and j >= 2 and k and v != "Pending":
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
    "CNN/DailyMail 类别增量实验   /   Pythia-160M   /   全部 22 项",
    full,
    main,
    [
        "每条 A 用相同的正确前缀计算 KL(A || B)，16 位中峰值为 Key。Top-1 的分母是该项能给真实峰值打分的摘要。均值保留各项原单位。",
        "3A 和 11 已看过 B 的一步更新。A-only 只用旧模型和旧数据。N/A 仅表示该项不适用预测。第 9 项选最小值，第 12 项同时列出两个方向。",
        "第 20 项独立修复一个词元后，其他 15 位的准确率平均提升 5.50 和 1.38 个百分点。峰值与最佳修复位重合 15.60%（平局分摊）。",
    ],
)
table(
    2,
    "峰值在第 2 至 16 位时   /   全部 22 项",
    later,
    other,
    [
        "用真实峰值分组只为复盘。预测前不知道样本属于哪组。每项在合格位置中独立选 Top-1，预测第 1 位仍记为未命中。",
        "第 2 项原来命中 48 条，其中 42 条来自第 1 位。第 3B 项原来命中 102 条，其中 80 条来自后 15 位。",
        "第 20 项直接监督峰值的平均收益为 2.85 个百分点，监督非峰值为 1.35 个百分点。两组均值分别计入所有合格的 Key 和非 Key。",
    ],
)
heading(
    3,
    "哪些预测方法主要靠选第 1 位？",
    "CNN/DailyMail 类别增量实验。每条横线连接同一方法的两个命中率。只展示有预测定义的 17 项，第 12 项分两个方向。",
)
for x, t, c in [(385, "全体摘要", blue), (559, "峰值在第 2 至 16 位", orange)]:
    rect(x, 118, 11, 11, c)
    text(x + 17, 128, t, 12, c)
text(897, 128, "全体", 12, blue, True, True)
text(990, 128, "第 2 至 16 位", 12, orange, True, True)
for n in range(0, 31, 5):
    x = 386 + n * 14.2
    rect(x, 157, 1, 535, "DAE5EB")
    text(x + 10, 151, f"{n}%", 11, grey, False, True)
index = {(v[0], v[1]): v for v in support[1:]}
i = 0
for row in main:
    k = idof(row)
    if k in na:
        continue
    for col in ([7, 9] if k == "12" else [7]):
        y = 171 + 29.6 * i
        i += 1
        title = row[0].split(" — ")[1].split(" · ")[0]
        if k == "12":
            title += "  (high)" if col == 7 else "  (low)"
        text(40, y + 4, title, 12, navy, False, False, 335)
        a, b = [index[sub, k][col] for sub in ("all", "key_2_to_16")]
        lo, hi = sorted([a, b])
        rect(386 + 1420 * lo, y - 1, 1420 * (hi - lo), 2, "95ADBA")
        for val, c, off, end in [(a, blue, -2, 897), (b, orange, 2, 990)]:
            p.setFillColor(HexColor("#" + c))
            p.circle(386 + 1420 * val, H - y - off, 4.3, fill=1, stroke=0)
            text(end, y + 4, f"{val:.2%}", 12, c, True, True)
foot(
    [
        "第 2 项在 384 条中有 333 条预测第 1 位。第 12 项选拥挤度最高的位置时有 350 条选第 1 位，第 15 项有 345 条。",
        "第 3B、13、17 项在峰值不在第 1 位时仍有较高命中率。它们都只使用 A，无法区分固定 A 后换不同 B 产生的变化。",
        "两组有重叠。第 4、5A、8、18、20 项只报告两组均值，见前两页。各项分母及排除原因见 coverage.csv 和 Report 3 的方法说明。",
    ]
)
p.showPage()
table(
    4,
    "四来源顺序摘要复测   /   8 项已测，14 项待测",
    sheets[2][2],
    sheets[2][-1],
    [
        "Pythia-160M 在 CNN/DailyMail、XSum、DialogSum 和 arXiv 上分开训练，每个来源 512 条 A。该实验取消了类别分类头。",
        "第 1 页的完整数据来自原始 CNN/DailyMail 类别增量实验。这一页只填入四来源复测值。Excel 为每个模型和来源保留相同的 22 行。",
        "附录保留 Report 5 的五页位置图，单独编号。附录与本页使用同一批旧摘要。",
    ],
)
p.save()
doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
doc.insert_pdf(pymupdf.open(R / "report5/Shallow-Forget-KL-Positions.pdf"))
doc.set_toc(
    [
        [1, t, i]
        for i, t in enumerate(
            [
                "全部 22 项",
                "峰值在第 2 至 16 位",
                "位置对照",
                "四来源复测",
                "附录 A 位置分布",
                "附录 B 来源方向",
                "附录 C 首错",
                "附录 D 开头格式",
                "附录 E 稳定性",
            ],
            1,
        )
    ]
)
doc.save(D / (base + ".pdf"), garbage=4, deflate=True)
for i in (0, 1, 3):
    assert doc[i].get_text().count("MUST") == 22
for i, n in [(0, "results"), (2, "position")]:
    doc[i].get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6)).save(D / (n + ".png"))
print("Verified 22 rows per sheet, 17 sheets, 9 PDF pages.")
