"""Optional three-column spreadsheet export. Run in report4 with openpyxl installed."""

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.page import PageMargins
import csv
from pathlib import Path

expected = {}
book = Workbook()
book.remove(book.active)


def table(name, title, remark, rows):
    expected[name] = rows
    s = book.create_sheet(name)
    s.sheet_view.showGridLines = False
    s.freeze_panes = "B5"
    s.sheet_view.zoomScale = 85
    s.sheet_properties.pageSetUpPr.fitToPage = True
    s.page_setup.orientation = "landscape"
    s.page_setup.paperSize = s.PAPERSIZE_A4
    s.page_setup.fitToWidth = 1
    s.page_setup.fitToHeight = 1
    s.page_margins = PageMargins(left=0.35, right=0.35, top=0.42, bottom=0.42, header=0.18, footer=0.18)
    s.sheet_properties.tabColor = "057969" if "160M" in name else "255779"
    for letter, width in zip("ABCD", [70, 30, 23, 23]):
        s.column_dimensions[letter].width = width
    for i, v in enumerate([title, remark], 1):
        s.merge_cells(start_row=i, start_column=1, end_row=i, end_column=4)
        cell = s.cell(i, 1, v)
        cell.font = Font(
            name="Calibri",
            size=16 if i == 1 else 11,
            bold=i == 1,
            color="FFFFFF" if i == 1 else "334B5D",
        )
        cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        for cell in s[i]:
            cell.fill = PatternFill("solid", fgColor="112F43" if i == 1 else "EDF2F5")
        s.row_dimensions[i].height = 37 if i == 1 else 34
    s.row_dimensions[3].height = 8
    for line, vals in enumerate(
        [["想法与指标", "1. 可预测性 Top-1", "2. Key 词元均值", "3. 非 Key 词元均值"]] + rows, 4
    ):
        head = line == 4
        focus = "Idea 20," in vals[0]
        s.row_dimensions[line].height = 29 if head else 26
        for j, v in enumerate(vals, 1):
            if j == 2 and v.endswith("%") and not v.startswith("High"):
                v = float(v.strip("%")) / 100
            if j >= 3 and not head:
                v = float(v)
            a = s.cell(line, j, v)
            a.fill = PatternFill(
                "solid",
                fgColor="066D63" if head else "DCF0EA" if focus else "F1F5F7" if line % 2 else "FFFFFF",
            )
            a.font = Font(
                name="Calibri", size=11, bold=head or focus, color="FFFFFF" if head else "123147"
            )
            a.alignment = Alignment(
                horizontal="left" if j == 1 else "right", vertical="center", indent=1, wrap_text=True
            )
            if isinstance(v, float):
                a.number_format = (
                    "0.00%" if j == 2 else ("0.0000E+00" if abs(v) >= 10000 else "0.000000")
                )
    s.auto_filter.ref = "A4:D" + str(4 + len(rows))
    s.print_area = "A1:D" + str(4 + len(rows))
    s.print_title_rows = "1:4"


with open("ordered.csv") as f:
    entries = list(csv.reader(f))[1:]
with open("previous.csv") as f:
    old = list(csv.reader(f))[1:]
names = {"all": "四来源合并", "cnn": "CNN-DM", "dialog": "DialogSum", "arxiv": "arXiv", "xsum": "XSum"}


def external(m, d):
    title = {"160M": "160M", "160M + A": "160M 延长 A", "70M": "70M"}[m]
    rows = [v[2:] for v in entries if v[:2] == [m, d]]
    assert len(rows) == 8
    n = "2,048" if d == "all" else "512"
    table(
        title + " " + names[d],
        f"Report 4    /    {title}    /    {names[d]}",
        f"同来源 B1 共 32 步，{n} 条旧摘要，每条 16 个词元。第 20 项为独立修复在其余 15 位的正确率增益。N/A 为回顾性指标。",
        rows,
    )


external("160M", "all")
table(
    "Report 3 原始 22 行",
    "Report 3    /    原始 CNN/DailyMail 类别增量实验",
    "上轮 160M，3 个种子 × 2 种任务顺序，共 384 条旧摘要，B 训练 80 步。与本轮分开阅读。",
    old,
)
for m in ["160M", "160M + A", "70M"]:
    for d in ["all", "cnn", "xsum", "dialog", "arxiv"]:
        if m != "160M" or d != "all":
            external(m, d)
p = Path("Shallow-Forget-Report-4-Tables.xlsx")
book.save(p)
a = load_workbook(p)
assert len(a.worksheets) == 16 and all(s.max_column == 4 for s in a)
assert [s.max_row - 4 for s in a] == [8, 22] + [8] * 14
import math

for sheet in a:
    for i, ref in enumerate(expected[sheet.title], 5):
        observed = [c.value for c in sheet[i]]
        assert observed[0] == ref[0]
        if isinstance(observed[1], (int, float)):
            assert math.isclose(observed[1], float(ref[1].strip("%")) / 100, abs_tol=1e-14)
        else:
            assert observed[1] == ref[1]
        for j in [2, 3]:
            assert math.isclose(observed[j], float(ref[j]), rel_tol=1e-13)

assert [s["A5"].value for s in a] == ["MUST — Idea 1, B surprise"] * 16

print(p, len(a.worksheets), "sheets, all verified")
