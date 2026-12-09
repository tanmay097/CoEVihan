"""PDF report for one NeuroScan analysis (A4, single page, print-friendly)."""

import io
from datetime import datetime

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

INK = HexColor("#14181d")
INK_2 = HexColor("#4a525d")
INK_3 = HexColor("#8a929d")
LINE = HexColor("#e3e6ea")
PANEL = HexColor("#f5f6f8")
ACCENT = HexColor("#0f9b84")
GOOD = HexColor("#2e9e5b")
BAD = HexColor("#d1453b")

SEVERITY = {  # clinical order + print colours
    "No Impairment": (0, "None", HexColor("#2e9e5b")),
    "Very Mild Impairment": (1, "Very mild", HexColor("#a3a21f")),
    "Mild Impairment": (2, "Mild", HexColor("#d9822b")),
    "Moderate Impairment": (3, "Moderate", HexColor("#d1453b")),
}


def _tint(c, k):
    """Mix colour c with white (k = share of c)."""
    return HexColor("#%02x%02x%02x" % tuple(int(255 - (255 - v * 255) * k) for v in (c.red, c.green, c.blue)))


def build_report(entry, class_names, seeds, thresholds, img_size):
    r = entry["result"]
    buf = io.BytesIO()
    W, H = A4
    M = 40
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle(f"NeuroScan report {entry['id']}")
    c.setAuthor("NeuroScan UI")
    c.setSubject("MRI impairment analysis (research prototype)")
    c.setFillColor(white)
    c.rect(0, 0, W, H, stroke=0, fill=1)

    def text(x, y, s, size=9, color=INK, font="Helvetica", align="left"):
        c.setFont(font, size)
        c.setFillColor(color)
        {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](x, y, s)

    def label(x, y, s):
        text(x, y, s.upper(), 7, INK_3, "Helvetica-Bold")

    def rule(y):
        c.setStrokeColor(LINE)
        c.setLineWidth(0.8)
        c.line(M, y, W - M, y)

    def fit(s, size, width, font="Helvetica"):
        if c.stringWidth(s, font, size) <= width:
            return s
        while s and c.stringWidth(s + "…", font, size) > width:
            s = s[:-1]
        return s + "…"

    # ── Header ──────────────────────────────────────────────────
    y = H - M
    c.setStrokeColor(ACCENT)
    c.setLineWidth(1.6)
    c.circle(M + 11, y - 11, 10)
    c.setLineWidth(1.2)
    c.circle(M + 11, y - 11, 5)
    c.setFillColor(ACCENT)
    c.circle(M + 11, y - 11, 1.6, stroke=0, fill=1)
    text(M + 30, y - 9, "NeuroScan", 15, INK, "Helvetica-Bold")
    text(M + 30, y - 22, "MRI Impairment Analysis Report", 9, INK_2)
    when = datetime.fromtimestamp(entry["created"])
    text(W - M, y - 9, f"Report {entry['id']}", 9, INK, "Helvetica-Bold", "right")
    text(W - M, y - 22, when.strftime("%d %b %Y · %H:%M"), 9, INK_2, align="right")
    y -= 38
    rule(y)

    # ── Scan details ────────────────────────────────────────────
    y -= 18
    cols = [
        ("Source image", fit(entry.get("file_name") or "Uploaded image", 9, 150)),
        ("Analysed", when.strftime("%d %b %Y, %H:%M:%S")),
        ("Processing time", f"{r['elapsed_ms']} ms"),
        ("Dataset label", entry.get("truth") or "Not provided"),
    ]
    cw = (W - 2 * M) / 4
    for i, (k, v) in enumerate(cols):
        label(M + i * cw, y, k)
        text(M + i * cw, y - 13, v, 9, INK)
    y -= 30
    rule(y)

    # ── Images ──────────────────────────────────────────────────
    y -= 16
    size = 246
    gap = W - 2 * M - 2 * size
    x2 = M + size + gap
    label(M, y, f"Input · {img_size}×{img_size} greyscale")
    label(x2, y, f"Grad-CAM attention · seed {seeds[0]} model")
    y -= 8 + size
    for x, png in ((M, entry["png_input"]), (x2, entry["png_overlay"])):
        c.drawImage(ImageReader(io.BytesIO(png)), x, y, size, size)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.8)
        c.rect(x, y, size, size)
    box = r.get("focus_box")
    if box and box[2] * box[3] <= 0.8:
        bx, by, bw, bh = box
        c.setStrokeColor(HexColor("#39d98a"))
        c.setLineWidth(1.4)
        c.setDash(4, 3)
        c.rect(x2 + bx * size, y + (1 - by - bh) * size, bw * size, bh * size)
        c.setDash()
    y -= 14
    text(x2, y, "Warmer colours mark regions that most influenced the model's output.", 7.5, INK_3)
    y -= 12
    rule(y)

    # ── Assessment ──────────────────────────────────────────────
    y -= 18
    rank, short, col = SEVERITY.get(r["class_name"], (0, r["class_name"], INK))
    label(M, y, "Predicted stage")
    text(M, y - 24, r["class_name"], 20, col, "Helvetica-Bold")
    text(M, y - 42, f"{r['confidence']:.1f}%", 13, INK, "Helvetica-Bold")
    text(M + c.stringWidth(f"{r['confidence']:.1f}%", "Helvetica-Bold", 13) + 5, y - 42, "confidence", 9, INK_2)

    truth = entry.get("truth")
    if truth:
        ok = truth == r["class_name"]
        pill = "Matches dataset label" if ok else f"Dataset label: {truth}"
        pc = GOOD if ok else BAD
        pw = c.stringWidth(pill, "Helvetica-Bold", 8) + 16
        px = M + 150 + 18
        c.setFillColor(_tint(pc, 0.12))
        c.setStrokeColor(_tint(pc, 0.5))
        c.roundRect(px, y - 47, pw, 15, 7.5, stroke=1, fill=1)
        text(px + 8, y - 42.5, pill, 8, pc, "Helvetica-Bold")

    sx = M + 300
    sw = (W - M - sx - 3 * 6) / 4
    label(sx, y, "Impairment scale")
    ordered = sorted(class_names, key=lambda n: SEVERITY[n][0])
    for i, n in enumerate(ordered):
        _, s, cc = SEVERITY[n]
        active = n == r["class_name"]
        xx = sx + i * (sw + 6)
        c.setFillColor(cc if active else _tint(cc, 0.25))
        c.roundRect(xx, y - 22, sw, 7, 3.5, stroke=0, fill=1)
        text(xx, y - 36, s, 8.5, INK if active else INK_3, "Helvetica-Bold" if active else "Helvetica")
    y -= 62
    rule(y)

    # ── Class probabilities ─────────────────────────────────────
    y -= 18
    label(M, y, "Class probabilities")
    label(W / 2 + 10, y, "Ensemble agreement")
    py = y - 16
    bar_x, bar_w = M + 120, W / 2 - 10 - M - 120 - 44
    for n in ordered:
        _, _, cc = SEVERITY[n]
        p = r["class_probs"][class_names.index(n)]
        active = n == r["class_name"]
        text(M, py, n, 8.5, INK if active else INK_2, "Helvetica-Bold" if active else "Helvetica")
        c.setFillColor(PANEL)
        c.roundRect(bar_x, py - 1, bar_w, 7, 3.5, stroke=0, fill=1)
        if p > 0:
            c.setFillColor(cc if active else _tint(cc, 0.55))
            c.roundRect(bar_x, py - 1, max(7, bar_w * p), 7, 3.5, stroke=0, fill=1)
        text(bar_x + bar_w + 44, py, f"{p * 100:.1f}%", 8.5, INK if active else INK_2,
             "Helvetica-Bold" if active else "Helvetica", "right")
        py -= 17

    # ── Ensemble table ──────────────────────────────────────────
    tx = W / 2 + 10
    tw = W - M - tx
    colx = [tx, tx + 62, tx + 108, tx + 154, tx + 200]
    ty = y - 16
    for i, h in enumerate(["Model", "Bin 1", "Bin 2", "Bin 3", "Prediction"]):
        text(colx[i], ty, h, 7.5, INK_3, "Helvetica-Bold")
    ty -= 4
    c.setStrokeColor(LINE)
    c.line(tx, ty, tx + tw, ty)
    rows = [(f"Seed {m['seed']}", m["ordinal"], class_names[m["label"]]) for m in r["models"]]
    rows.append(("Mean", r["ordinal"], r["class_name"]))
    for j, (name, ordv, pred) in enumerate(rows):
        ty -= 13
        last = j == len(rows) - 1
        if last:
            c.setFillColor(PANEL)
            c.rect(tx, ty - 4, tw, 14, stroke=0, fill=1)
        f = "Helvetica-Bold" if last else "Helvetica"
        text(colx[0] + (3 if last else 0), ty, name, 8.5, INK, f)
        for k, v in enumerate(ordv):
            text(colx[k + 1], ty, f"{v:.3f}", 8.5, INK if v > thresholds[k] else INK_3, f)
        _, s, cc = SEVERITY[pred]
        c.setFillColor(cc)
        c.circle(colx[4] + 3, ty + 3, 2.6, stroke=0, fill=1)
        text(colx[4] + 10, ty, s, 8.5, INK, f)
    ty -= 13
    text(colx[0], ty, "Threshold", 8, INK_3)
    for k, t in enumerate(thresholds):
        text(colx[k + 1], ty, f"{t:.2f}", 8, INK_3)
    agree = sum(m["label"] == r["label"] for m in r["models"])
    ty -= 14
    text(tx, ty, f"{agree} of {len(r['models'])} models agree with the ensemble prediction.", 8, INK_2)

    y = min(py, ty) - 10
    rule(y)

    # ── Method ──────────────────────────────────────────────────
    y -= 16
    label(M, y, "Method")
    method = (
        f"Ensemble of {len(seeds)} DenseNet121 + EfficientNetB0 models (seeds {', '.join(map(str, seeds))}) with an "
        f"ordinal (CORAL) head of {len(thresholds)} outputs. The image is resized to {img_size}×{img_size}, scaled to "
        f"0–1 and passed through every model; outputs are averaged. Each mean output above its threshold adds one to "
        f"the class index. Confidence is the difference between adjacent ordinal outputs for the predicted class. "
        f"Grad-CAM is computed on layer conv5_block16_concat of the seed {seeds[0]} model."
    )
    lines, cur = [], ""
    for word in method.split():
        trial = f"{cur} {word}".strip()
        if c.stringWidth(trial, "Helvetica", 8) > W - 2 * M:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    for i, s in enumerate(lines):
        text(M, y - 13 - i * 11, s, 8, INK_2)
    y -= 13 + len(lines) * 11 + 6
    rule(y)

    # ── Reviewer notes ──────────────────────────────────────────
    y -= 16
    label(M, y, "Reviewer notes")
    bottom = M + 60
    c.setStrokeColor(LINE)
    c.setLineWidth(0.6)
    ly = y - 20
    while ly > bottom + 30:
        c.line(M, ly, W - M, ly)
        ly -= 18
    half = (W - 2 * M - 30) / 2
    for i, k in enumerate(("Reviewed by", "Date")):
        x = M + i * (half + 30)
        c.setStrokeColor(INK_3)
        c.line(x, bottom + 4, x + half, bottom + 4)
        text(x, bottom - 6, k, 7.5, INK_3)

    # ── Footer ──────────────────────────────────────────────────
    c.setFillColor(_tint(BAD, 0.07))
    c.setStrokeColor(_tint(BAD, 0.3))
    c.roundRect(M, M - 6, W - 2 * M, 30, 6, stroke=1, fill=1)
    text(M + 10, M + 11, "Research prototype — not a medical device.", 8, BAD, "Helvetica-Bold")
    text(M + 10, M + 0,
         "This report is not a diagnosis. Results must be reviewed by a qualified clinician alongside other clinical information.",
         7.5, INK_2)
    text(W - M, M - 18, f"Generated by NeuroScan UI · {entry['id']}", 7, INK_3, align="right")

    c.showPage()
    c.save()
    return buf.getvalue()
