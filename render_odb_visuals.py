"""Draw the two figures from verified paired outputs. Coordinates are original-image xywh."""

import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import cv2
import matplotlib as mpl
import numpy as np
from PIL import Image
from pypdf import PdfReader
from reportlab import Version as reportlab_version
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from scan_odb_visuals import (
    ARCHIVE,
    CONF,
    CONTROL,
    IOA,
    IOU,
    KEYS,
    OUT,
    PREFIX,
    ROOT,
    WORK,
    af,
    annotations,
    dump,
    maps,
    match,
    objects,
    read_cache,
    require,
    vp,
)

SELECT = ROOT / "odb_visuals_selection.json"
WIDTH = 178 * mm
MARGIN, GUTTER, TOP = 1.6, 4.0, 16.0
INK, GRAY, RULE = "#141b26", "#364353", "#b8bfc7"
AQUA, WHITE, RED, GOLD, YELLOW = "#23f2f2", "#ffffff", "#ff5141", "#ffad18", "#fff052"
LINE = "#10141a"
DPI = 600
CMAPS = ["viridis", "magma"]
GAIN_MAX = 0.8
FONT, BOLD = "LiberationSerif", "LiberationSerif-Bold"


def font_setup():
    for family, weight in [(FONT, "normal"), (BOLD, "bold")]:
        path = mpl.font_manager.findfont(
            mpl.font_manager.FontProperties(family="Liberation Serif", weight=weight), fallback_to_default=False
        )
        pdfmetrics.registerFont(TTFont(family, path))


def inside(b, r):
    x, y, w, h = b
    u, v, a, c = r
    return u <= x and v <= y and x + w <= u + a and y + h <= v + c


def center_in(b, r):
    x, y, w, h = b
    u, v, a, c = r
    return u <= x + w / 2 < u + a and v <= y + h / 2 < v + c


def load_item(row, reader):
    key = row["image"]
    data = read_cache(key)
    h, w = data["hw"].tolist()
    rgb = cv2.cvtColor(af.read_bgr(vp.DATA.parent / key), cv2.COLOR_BGR2RGB)
    require(rgb.shape[:2] == (h, w) and inside(row["roi"], (0, 0, w, h)), "Image/ROI mismatch")
    ann = annotations(reader, key, (h, w))
    return data, rgb, ann, dict(**row, image_sha256=str(data["sha256"]), original_hw=[h, w])


def mean(arr, mask):
    return float(arr[mask].mean(dtype=np.float64))


def features(row, reader):
    data, rgb, ann, log = load_item(row, reader)
    gt = next(a for a in ann if a.index == row["target_id"] and not a.ignored)
    box, ref, roi = gt.xywh, row["reference"], row["roi"]
    require(box[2] * box[3] < 1024 and inside(box, roi) and inside(ref, roi), "Invalid target or reference")
    hw = rgb.shape[:2]
    raw = maps(data, 5)
    (b, o, pos), clip = af.shared_display(*raw, [1, 99])
    t = af.box_slice(af.raster_box(box, hw))
    r = af.box_slice(af.raster_box(ref, hw))
    ring = af.box_slice(af.raster_box(af.expanded(box, 2), hw))
    ignore, busy = np.zeros(hw, bool), np.zeros(hw, bool)
    for a in ann:
        s = af.box_slice(af.raster_box(a.xywh, hw))
        busy[s] = True
        if a.ignored:
            ignore[s] = True
    fg, bg = ~ignore[t], ~busy[ring]
    require(fg.any() and bg.sum() >= 16 and not busy[r].any(), "Insufficient mask or occupied reference")
    masks = {name: np.zeros(hw, bool) for name in ("target", "reference", "ring")}
    masks["target"][t], masks["reference"][r], masks["ring"][ring] = fg, True, bg
    log.update(
        target_xywh=box,
        visdrone_category=gt.category,
        class_name=af.CLASSES[gt.category - 1],
        shared_limits=clip,
        layer="model.5",
        regions={},
        lc={},
        scr={},
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for name, mask in masks.items():
        region = {
            "pixels": int(mask.sum()),
            "mean_gray": mean(gray, mask),
            "std_gray": float(gray[mask].std()),
            "raw": {k: mean(f, mask) for k, f in zip(KEYS, raw)},
            "displayed": {k: mean(f, mask) for k, f in zip(KEYS, (b, o))},
            "signed_change": mean(o - b, mask),
            "mean_positive_diff": mean(pos, mask),
        }
        log["regions"][name] = region
    for k, f in zip(KEYS, raw):
        lc, scr = af.local_metrics(f, fg, bg, t, ring, max(1e-12, f.mean(dtype=np.float64) * 1e-6))[3:]
        log["lc"][k], log["scr"][k] = lc, scr
    s = af.box_slice(af.raster_box(roi, hw))
    log["max_positive_diff_in_roi"] = float(pos[s].max())
    require(log["max_positive_diff_in_roi"] <= GAIN_MAX, "Enlarge shared gain scale to avoid saturation")
    print(
        row["image"],
        "model.5 | P1/P99",
        clip,
        "| LC",
        log["lc"],
        "| signed changes",
        [round(log["regions"][m]["signed_change"], 5) for m in ["target", "reference"]],
    )
    return log, [f[s] for f in (rgb, b, o, pos)]


def detections(row, reader):
    data, rgb, ann, log = load_item(row, reader)
    roi = row["roi"]
    gt = [g for g in objects(ann) if center_in(g["box"], roi)]
    log.update(gt=gt, models={})
    for k in KEYS:
        pred, missed = match(data[k], rgb.shape[:2], ann)
        pred = [p for p in pred if center_in(p["box"], roi) and p["status"] != "ignored"]
        missed = [g for g in missed if center_in(g["box"], roi)]
        counts = {
            "TP": sum(p["status"] == "TP" for p in pred),
            "FN": len(missed),
            "FP": sum(p["status"] == "FP" for p in pred),
        }
        require(
            {p["gt_id"] for p in pred if p["status"] == "TP"} == {g["id"] for g in gt} - {g["id"] for g in missed},
            "ROI cuts through a match, adjust the crop",
        )
        require(all(inside(p["box"], roi) for p in gt + pred), "A counted box would be clipped")
        log["models"][k] = {"counts": counts, "predictions": pred, "missed_gt": missed}
        print(row["image"], k, "confidence >", CONF, "IoU >=", IOU, counts)
    return log, rgb


def hexcolor(color):
    return colors.HexColor(color)


class Plate:
    """Top-left origin and point measurements. Only source images and feature fields are rasters."""

    def __init__(self, name, height, title):
        self.height = height
        self.path = OUT / f"{name}.pdf"
        self.c = Canvas(str(self.path), pagesize=(WIDTH, height), initialFontName=FONT, pageCompression=1)
        self.c.setTitle(title)
        self.c.setAuthor("ODB-DETR")
        self.c.setCreator("render_odb_visuals.py")
        self.fill(0, 0, WIDTH, height, WHITE)

    def fill(self, x, y, w, h, color):
        c = self.c
        c.setFillColor(hexcolor(color))
        c.rect(x, self.height - y - h, w, h, stroke=0, fill=1)

    def text(self, x, y, string, size=8.5, bold=False, color=INK, align="center"):
        face = BOLD if bold else FONT
        c = self.c
        c.setFont(face, size)
        c.setFillColor(hexcolor(color))
        {"center": c.drawCentredString, "left": c.drawString, "right": c.drawRightString}[align](
            x, self.height - y, string
        )

    def stroke(self, rect, color, lw=0.85, dash=(), halo=0.38):
        x, y, w, h = rect
        c = self.c
        c.saveState()
        c.setLineJoin(0)
        c.setDash(list(dash))
        for clr, thickness in ([(LINE, lw + 2 * halo)] if halo else []) + [(color, lw)]:
            c.setStrokeColor(hexcolor(clr))
            c.setLineWidth(thickness)
            c.rect(x, self.height - y - h, w, h, stroke=1, fill=0)
        c.restoreState()

    def photo(self, array, rect, cmap=None, upper=1):
        x, y, w, h = rect
        require(abs(array.shape[1] / array.shape[0] - w / h) < 1e-5, "Image distortion")
        size = (round(w * DPI / 72), round(h * DPI / 72))
        resampled = cv2.resize(
            array, size, interpolation=cv2.INTER_LINEAR if size[0] >= array.shape[1] else cv2.INTER_AREA
        )
        if cmap:
            resampled = mpl.colormaps[cmap](resampled / upper, bytes=True)[:, :, :3]
        img = ImageReader(Image.fromarray(resampled))
        self.c.drawImage(img, x, self.height - y - h, width=w, height=h)

    def bar(self, x, y, w, palette, upper):
        for j, col in enumerate(mpl.colormaps[palette](np.linspace(0.0, 1.0, 256))):
            self.fill(x + j * w / 256, y, w / 256 + 0.03, 4.4, mpl.colors.to_hex(col))
        for j in range(5):
            pos = x + w * j / 4
            self.fill(pos - 0.17, y + 4.4, 0.34, 1.7, GRAY)
            self.text(pos, y + 13.4, f"{j * upper / 4:.2f}".rstrip("0").rstrip("."), 7.7, color=GRAY)

    def finish(self):
        self.c.showPage()
        self.c.save()
        path = self.path
        converter = "/usr/bin/pdftoppm" if Path("/usr/bin/pdftoppm").is_file() else "pdftoppm"
        subprocess.run(
            [converter, "-png", "-singlefile", "-r", str(DPI), str(path), str(path.with_suffix(""))], check=True
        )
        reader = PdfReader(path)
        require(len(reader.pages) == 1, "Expected single page")
        strings = reader.pages[0].extract_text()
        require("RT-DETR-R18" in strings and "ODB-DETR" in strings, "PDF text missing")
        dims = Image.open(path.with_suffix(".png")).size
        print(path, "PNG", dims)
        return {
            "dimensions_mm": [WIDTH / mm, self.height / mm],
            "png_pixels": dims,
            "dpi": DPI,
            "sha256": {ext: af.fingerprint(path.with_suffix("." + ext)) for ext in ["pdf", "png"]},
        }


def mapped(box, roi, rect):
    u, v, rw, rh = roi
    x, y, w, h = rect
    l, t, a, b = box
    return (x + (l - u) * w / rw, y + (t - v) * h / rh, a * w / rw, b * h / rh)


def header(page, widths, labels):
    left, result = MARGIN, []
    for w, label in zip(widths, labels):
        page.text(left + w / 2, 10.55, label, 10.6, True)
        result.append(left)
        left += w + GUTTER
    return result


def keybox(page, x, y, label, color, dash=(), lw=0.9):
    page.stroke((x, y - 6.4, 11, 6.4), color, lw, dash, 0.41)
    page.text(x + 15, y - 0.35, label, 8.15, color=INK, align="left")


def fig5(rows, reader):
    require(len(rows) == 2, "Select two feature cases")
    w = (WIDTH - 2 * MARGIN - 3 * GUTTER) / 4
    h, step = w * 2 / 3, w * 2 / 3 + 18.2
    foot = TOP + step * 2
    p = Plate("fig5", foot + 28.2, "Backbone P3 responses and positive differences on VisDrone2019-val")
    left = header(p, [w] * 4, ["Input ROI", "RT-DETR-R18", "ODB-DETR", "Positive gain"])
    logs = []
    for i, row in enumerate(rows):
        log, fields = features(row, reader)
        logs.append(log)
        y = TOP + i * step
        for j, f in enumerate(fields):
            rect = left[j], y, w, h
            p.photo(f, rect, None if j == 0 else CMAPS[int(j == 3)], GAIN_MAX if j == 3 else 1.0)
            p.stroke(mapped(log["target_xywh"], row["roi"], rect), AQUA, 0.82)
            p.stroke(mapped(row["reference"], row["roi"], rect), WHITE, 0.75, (2.3, 1.55))
        line = y + h + 10.3
        p.text(left[0] + w / 2, line, f"({chr(97 + i)})  {row['label']}", 8.65, True)
        for j, k in enumerate(KEYS, 1):
            p.text(left[j] + w / 2, line, f"LC = {log['lc'][k]:.3f}", 8.7)
        dt, dr = [log["regions"][s]["signed_change"] for s in ("target", "reference")]
        p.text(left[3] + w / 2, line, f"ΔT = {dt:+.2f}     ΔR = {dr:+.2f}".replace("-", "−"), 8.4)
    p.fill(MARGIN, foot - 0.6, WIDTH - 2 * MARGIN, 0.38, RULE)
    keybox(p, 5, foot + 11, "Target (T)", AQUA)
    keybox(p, 5, foot + 23, "Reference (R)", WHITE, (2, 1.25))
    p.text(87, foot + 15, "Backbone P3", 8.5, True, align="left")
    p.bar(146, foot + 6.8, 146, CMAPS[0], 1.0)
    p.text(314, foot + 15, "Positive gain", 8.5, True, align="left")
    p.bar(371, foot + 6.8, 124, CMAPS[1], GAIN_MAX)
    return {"cases": logs, "output": p.finish()}


def scoreline(p, x, y, c):
    for dx, kind in zip((-30, 0, 30), ("TP", "FN", "FP")):
        col = {"FN": "#b62321", "FP": "#955300"}.get(kind, INK) if c[kind] else GRAY
        p.text(x + dx, y, f"{c[kind]} {kind}", 8.35, kind != "TP" and bool(c[kind]), col)


def fig6(rows, reader):
    h = (WIDTH - 2 * MARGIN - 3 * GUTTER) / (16 / 9 + 3 * 8 / 7)
    widths = [h * 16 / 9] + [h * 8 / 7] * 3
    step = h + 17.0
    foot = TOP + step * len(rows)
    p = Plate("fig6", foot + 19, "Detection examples in selected VisDrone2019-val regions")
    left = header(p, widths, ["Full image", "Ground truth", "RT-DETR-R18", "ODB-DETR"])
    logs = []
    for i, row in enumerate(rows):
        log, rgb = detections(row, reader)
        logs.append(log)
        roi = row["roi"]
        h0, w0 = rgb.shape[:2]
        y = TOP + i * step
        crop = rgb[af.box_slice(af.raster_box(roi, (h0, w0)))]
        for j, (x, w) in enumerate(zip(left, widths)):
            rect = x, y, w, h
            p.photo(rgb if j == 0 else crop, rect)
            line = y + h + 10.0
            if j == 0:
                p.stroke(mapped(roi, (0, 0, w0, h0), rect), YELLOW, 1.05, (3.6, 1.25), halo=0.45)
                p.text(x + w / 2, line, f"({chr(97 + i)})  {row['label']}", 8.75, True)
            elif j == 1:
                for gt in log["gt"]:
                    p.stroke(mapped(gt["box"], roi, rect), WHITE, 0.78)
                n = len(log["gt"])
                names = {af.CLASSES[g["cls"] - 1] for g in log["gt"]}
                noun = next(iter(names)) if len(names) == 1 else "object"
                p.text(x + w / 2, line, f"{n} {noun}{'s' if n != 1 else ''}", 8.4)
            else:
                record = log["models"][KEYS[j - 2]]
                for pred in record["predictions"]:
                    box = mapped(pred["box"], roi, rect)
                    if pred["status"] == "TP":
                        p.stroke(box, AQUA, 0.85)
                    else:
                        p.stroke(box, GOLD, 0.68, halo=0.23)
                for gt in record["missed_gt"]:
                    p.stroke(mapped(gt["box"], roi, rect), RED, 1.0, (2.6, 1.35))
                scoreline(p, x + w / 2, line, record["counts"])
    p.fill(MARGIN, foot, WIDTH - 2 * MARGIN, 0.38, RULE)
    for x, label, color, dash in [
        (9, "Crop area", YELLOW, (3.6, 1.25)),
        (86, "Ground truth", WHITE, ()),
        (178, "True positive (TP)", AQUA, ()),
        (288, "Missed target (FN)", RED, (2.6, 1.35)),
        (402, "False positive (FP)", GOLD, ()),
    ]:
        keybox(p, x, foot + 13, label, color, dash)
    return {"cases": logs, "output": p.finish()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=SELECT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    font_setup()
    cases = json.loads(args.selection.read_text())
    report = json.loads((WORK / "scan.json").read_text())
    hashes = report.pop("cache_sha256")
    require(len(hashes) == report["seen"] == 548, "Incomplete scan")
    require(report["archive_sha256"] == af.fingerprint(ARCHIVE), "Annotation archive changed")
    require(CONTROL == {k: af.fingerprint(vp.PATHS[k]) for k in KEYS}, "Checkpoint mismatch")
    require(
        (CONF, IOU, IOA) == (report["confidence_gt"], report["match_iou_gte"], report["ignore_ioa_gte"]),
        "Run scan again after changing thresholds",
    )
    report.update(
        cache_sha256={r["image"]: hashes[r["image"]] for rows in cases.values() for r in rows},
        units="All boxes and ROIs are x,y,width,height in the original image. Class IDs start at 1.",
        class_names_by_id={i + 1: name for i, name in enumerate(af.CLASSES)},
        fonts=[FONT, BOLD],
        reportlab=reportlab_version,
        opencv=cv2.__version__,
        numpy=np.__version__,
        matplotlib=mpl.__version__,
        selection="Purposive qualitative examples, selected after paired inference.",
    )
    report["checkpoint_labels_zero_based"] = report.pop("classes")
    with ExitStack() as stack:
        reader = af.AnnotationReader(ARCHIVE, "visdrone", "val", PREFIX, stack)
        report["fig5"] = fig5(cases["fig5"], reader)
        report["fig6"] = fig6(cases["fig6"], reader)
    report["fig5"].update(
        description="model.5 absmean. Bilinear to 640 then original. Both full maps pooled "
        "per image for P1/P99 before cropping. Shared linear transform clipped to [0,1].",
        difference="max(normalized_joint - normalized_baseline, 0)",
        signed="Mean of normalized_joint minus mean of normalized_baseline in each box before rectification.",
        LC="Raw, unclipped (mean_target-mean_ring)/mean_ring. 2x box excludes all annotations and ignore areas.",
        colormaps={CMAPS[0]: [0, 1], CMAPS[1]: [0, GAIN_MAX]},
    )
    report["fig6"].update(
        description="Full-image class-aware greedy one-to-one matching by descending score "
        "to the highest-IoU available GT. Ignore unmatched detections with intersection/prediction area >= 0.5 "
        "on any individual ignored annotation. Display and count non-ignored predictions and ground truth "
        "with center in crop. FN rectangles use GT geometry. No NMS. These counts are not AP."
    )
    dump(OUT / "manifest.json", report)


if __name__ == "__main__":
    main()
