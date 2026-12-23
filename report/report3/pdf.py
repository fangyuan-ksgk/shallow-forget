"""Typeset the checked score table first, followed by ordered per-idea notes."""

from publish import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pymupdf
import re

for n, face in [("R", "DejaVuSans"), ("B", "DejaVuSans-Bold"), ("T", "DejaVuSerif-Bold")]:
    pdfmetrics.registerFont(TTFont(n, "/usr/share/fonts/truetype/dejavu/" + face + ".ttf"))
W, H = 720, 984
left = 34
wide = W - left * 2
ink = "#123342"
muted = "#425D6C"
green = "#006B61"
tint = "#E1F1EB"
gray = "#ECF1F2"
gold = "#AB421D"
white = "#FFFFFF"
path = root / "Shallow-Forget-Report-3.pdf"


def text(x, y, s, size=11, font="R", color=ink, right=False, maxw=None):
    width = pdfmetrics.stringWidth(s, font, size)
    if maxw and width > maxw:
        size *= maxw / width
        width = maxw
    assert size >= 7.5 and y < H - 14 and x + width * (not right) <= W, (pg, s, size)
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    (c.drawRightString if right else c.drawString)(x, H - y, s)


def box(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H - y - h, w, h, fill=True, stroke=False)


def para(y, body, size=11, step=16, color=ink):
    body = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", body)
    line = ""
    for word in body.split() + [""]:
        trial = (line + " " + word).strip()
        if not word or pdfmetrics.stringWidth(trial, "R", size) > wide:
            text(left, y, line, size, "R", color)
            y += step
            line = word
        else:
            line = trial
    assert y <= 958, (pg, y, body)
    return y


def begin(n, section, title):
    global pg
    pg = n
    c.bookmarkPage(str(n))
    c.addOutlineEntry(title, str(n))
    box(0, 0, W, H, "#FCFCFA")
    text(left, 32, "SHALLOW FORGET    /    03       •       " + section, 9, "B", green)
    text(W - left, 32, "CNN / DAILYMAIL     ·     PYTHIA-160M", 9, "B", muted, True)
    box(left, 47, wide, 1, "#CEDCDC")
    text(left, 85, title, 23, "T", ink, maxw=wide)
    box(left, 947, wide, 1, "#CEDCDC")
    text(left, 967, "CLASS-INCREMENTAL LEARNING    /    3 SEEDS    ×    2 TASK ORDERS", 8.5, "B", muted)
    text(W - left, 967, f"{n:02d}   /   07", 9, "B", green, True)


def grid(y, rows, widths, h=26, size=10):
    assert sum(widths) == wide
    for i, row in enumerate(rows):
        shade = (
            ink
            if i == 0
            else (tint if row[0].startswith("Metric ranked") else gray if i % 2 == 0 else white)
        )
        box(left, y, wide, h, shade)
        x = left
        for j, (w, s) in enumerate(zip(widths, row)):
            ty = y + h / 2 + 3.5
            text(
                x + w - 7 if j else x + 7,
                ty,
                s,
                size if i else 9.2,
                "B" if not i or j == 1 else "R",
                white if not i else green if j == 1 and s != "N/A" else ink,
                j > 0,
                w - 14,
            )
            x += w
        y += h
    return y


def render():
    global c
    d = assemble()
    c = Canvas(str(path), pagesize=(W, H))
    c.setTitle("Shallow forgetting on CNN/DailyMail | Report 3")
    begin(1, "RESULTS", "Shallow forgetting on CNN/DailyMail")
    text(left, 117, "Required checks before reporting any experiment", 12, "B", green)
    y = para(138, d["quality"], 10.3, 14)
    text(left, y + 12, "Final results table — CNN/DailyMail only", 12, "B", green)
    y = grid(y + 24, d["rows"], [270, 142, 111, 129], 26, 10)
    y = para(y + 22, d["explanation"], 10, 14)
    para(
        y + 10,
        "Page 2 shows the position baseline. Pages 3–6 give the measurements in order. Page 7 compares joint and independent repairs.",
        10,
        14,
        muted,
    )
    c.showPage()
    begin(2, "DESIGN", "What are we trying to predict?")
    y = para(120, d["question"])
    y = para(y + 12, d["example"])
    text(left, y + 26, "Does a rule beat its position preference?", 14, "B", green)
    y = para(
        y + 50,
        "Each green bar shows Top-1 accuracy on highlights with eligible keys. The orange mark gives the expected accuracy after randomly reassigning predicted positions among eligible highlights in the same run. A rule that always selects position 1 scores exactly its reference rate.",
        10.7,
        15,
    )
    z = read("baseline")
    start = y + 12
    for i, r in z.iterrows():
        y = start + i * 29
        text(left, y + 12, labels[r.idea].replace("MUST — Idea ", ""), 10, "B", ink, maxw=203)
        x = 252
        scale = 335 / (max(0.35, z.eligible_rate.max(), z.shuffled.max()) * 1.03)
        box(x, y, 335, 13, gray)
        box(x, y, scale * r.eligible_rate, 13, green)
        box(x + scale * r.shuffled - 1, y - 2, 2.6, 17, gold)
        text(W - left, y + 11, pct(r.eligible_rate), 10, "B", ink, True)
    y = para(
        y + 46,
        "Early forecasts have access to one B update. A-only rows cannot respond to changes in the incoming dataset. Descriptive rows are omitted here. The tables in the repository give per-run denominators and all scores.",
        10,
        15,
        muted,
    )
    c.showPage()
    groups = [ideas[:4], ideas[4:10], ideas[10:15], ideas[15:21]]
    for page, group in enumerate(groups, 3):
        begin(
            page,
            "MEASUREMENTS",
            [
                "Incoming data and the first update",
                "Recall, timing and local edits",
                "Skip effects and sensitivity",
                "Branches, units and retrieval",
            ][page - 3],
        )
        y = (
            para(
                118,
                "Paired means are shown in key, then non-key order. Top-1 is conditional on the original peak being eligible.",
                10,
                14,
                muted,
            )
            + 16
        )
        for k in group:
            text(left, y, schema["sections"][ideas.index(k)], 12, "B", green, maxw=wide)
            y = para(y + 23, d["notes"][k], 10.7, 15)
            a = d["s"].loc[k]
            text(
                left,
                y + 6,
                f"Eligible observations     {int(a.n):,} keys     /     {int(a.other_n):,} non-keys",
                9,
                "B",
                muted,
            )
            y += 39
        c.showPage()
    begin(7, "IDEA 20", "Does the most forgotten token restore the most memory?")
    text(
        left, 119, "Primary comparison — joint repair across all 64 A sequences per run", 12, "B", green
    )
    y = para(143, d["setup"], 10.5, 15)
    repair = [["Repair strategy", "Targets / pass", "Exact recall gain (pp)"]] + d["repair"][1:]
    y = grid(y + 9, repair, [323, 128, 201], 26, 10.4)
    y = para(y + 21, d["selections_text"], 10.5, 15)
    y = grid(y + 5, d["foldrows"], [148, 126, 126, 126, 126], 22, 10)
    y = para(y + 22, d["random_text"], 10.5, 15)
    y = para(y + 10, d["valtext"], 10.5, 15)
    text(left, y + 22, "Complementary test — independent repairs within each sequence", 12, "B", green)
    y = para(y + 46, d["notes"]["20"], 10.5, 15)
    para(
        y + 13,
        "Repair gains and localization accuracy answer separate questions. Validation is evaluated on held-out old-topic articles. Zero exact recall there leaves generalization unresolved.",
        10.5,
        15,
        muted,
    )
    c.showPage()
    c.save()
    pdf = pymupdf.open(path)
    assert len(pdf) == 7
    for page in pdf:
        for x0, y0, x1, y1, *_ in page.get_text("blocks"):
            assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
    assert pdf[0].get_text().count("MUST") == 22


if __name__ == "__main__":
    render()
