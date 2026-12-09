"""Rank and visualize images where r18 detects more far targets than exp42."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "dataset/images/test"
GT_DIR = ROOT / "dataset/labels/test"
COMPARE_DIR = ROOT / "runs/compare"
EXP_DIR = COMPARE_DIR / "exp42/labels"
R18_DIR = COMPARE_DIR / "r18/labels"
OUTPUT_DIR = COMPARE_DIR / "far_comparison"
FINAL_DIR = OUTPUT_DIR / "final"

# COCO's common small-object convention: square root of box area <= 32 px.
FAR_SIZE_PX = 32.0
MATCH_IOU = 0.30
MIN_FAR_TARGETS = 8

CLASS_NAMES = [
    "pedestrian", "person", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

# Selected after metric ranking and visual review. These examples show a real,
# spatially coherent far-target coverage advantage rather than merely more
# false-positive boxes.
FINAL_SELECTION = [
    "9999938_00000_d_0000106.jpg",
    "9999952_00000_d_0000274.jpg",
    "0000294_00000_d_0000053.jpg",
    "9999993_00000_d_0000011.jpg",
    "9999952_00000_d_0000288.jpg",
    "9999938_00000_d_0000328.jpg",
    "9999941_00000_d_0000014.jpg",
]


def read_yolo(path: Path) -> list[tuple[int, float, float, float, float]]:
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        cls, cx, cy, width, height = fields[:5]
        boxes.append((int(cls), float(cx), float(cy), float(width), float(height)))
    return boxes


def xyxy(box: tuple[int, float, float, float, float]) -> tuple[float, float, float, float]:
    _, cx, cy, width, height = box
    return cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2


def iou(a: tuple[int, float, float, float, float],
        b: tuple[int, float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = xyxy(a)
    bx1, by1, bx2, by2 = xyxy(b)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    if intersection == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return intersection / (area_a + area_b - intersection)


def matched_gt_indices(gt_boxes: list[tuple[int, float, float, float, float]],
                       pred_boxes: list[tuple[int, float, float, float, float]]) -> set[int]:
    pairs = []
    for gt_index, gt_box in enumerate(gt_boxes):
        for pred_index, pred_box in enumerate(pred_boxes):
            if gt_box[0] != pred_box[0]:
                continue
            overlap = iou(gt_box, pred_box)
            if overlap >= MATCH_IOU:
                pairs.append((overlap, gt_index, pred_index))
    pairs.sort(reverse=True)
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for _, gt_index, pred_index in pairs:
        if gt_index not in used_gt and pred_index not in used_pred:
            used_gt.add(gt_index)
            used_pred.add(pred_index)
    return used_gt


def far_indices(boxes: list[tuple[int, float, float, float, float]],
                image_width: int, image_height: int) -> set[int]:
    result = set()
    for index, (_, _, _, width, height) in enumerate(boxes):
        area_px = width * image_width * height * image_height
        if math.sqrt(area_px) <= FAR_SIZE_PX:
            result.add(index)
    return result


def focus_crop(boxes: list[tuple[int, float, float, float, float]],
               indices: set[int], image_width: int, image_height: int) -> tuple[int, int, int, int]:
    if not indices:
        return 0, 0, image_width, image_height

    centers = [(boxes[index][1], boxes[index][2]) for index in indices]
    window_w, window_h = 0.48, 0.48
    best_center = centers[0]
    best_members = centers[:1]
    for center_x, center_y in centers:
        members = [
            (x, y) for x, y in centers
            if abs(x - center_x) <= window_w / 2 and abs(y - center_y) <= window_h / 2
        ]
        if len(members) > len(best_members):
            best_center, best_members = (center_x, center_y), members

    member_indices = {
        index for index in indices
        if abs(boxes[index][1] - best_center[0]) <= window_w / 2
        and abs(boxes[index][2] - best_center[1]) <= window_h / 2
    }
    selected = [xyxy(boxes[index]) for index in member_indices]
    left = min(box[0] for box in selected)
    top = min(box[1] for box in selected)
    right = max(box[2] for box in selected)
    bottom = max(box[3] for box in selected)

    width = max(0.34, right - left + 0.12)
    height = max(0.34, bottom - top + 0.12)
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    left = min(max(0.0, center_x - width / 2), 1.0 - width)
    top = min(max(0.0, center_y - height / 2), 1.0 - height)
    right = min(1.0, left + width)
    bottom = min(1.0, top + height)
    return (
        round(left * image_width), round(top * image_height),
        round(right * image_width), round(bottom * image_height),
    )


def best_region(gt_boxes: list[tuple[int, float, float, float, float]], far: set[int],
                exp_matches: set[int], r18_matches: set[int],
                image_width: int, image_height: int) -> dict[str, object]:
    """Find a dense far-target region with the clearest r18 recall advantage."""
    best: dict[str, object] = {
        "score": -1.0, "far": 0, "exp": 0, "r18": 0,
        "gain": 0, "exp_recall": 0.0, "r18_recall": 0.0,
        "crop": (0, 0, image_width, image_height),
    }
    for window_w, window_h in ((0.30, 0.34), (0.40, 0.42), (0.50, 0.50)):
        for anchor in far:
            center_x, center_y = gt_boxes[anchor][1], gt_boxes[anchor][2]
            left = min(max(0.0, center_x - window_w / 2), 1.0 - window_w)
            top = min(max(0.0, center_y - window_h / 2), 1.0 - window_h)
            members = {
                index for index in far
                if left <= gt_boxes[index][1] <= left + window_w
                and top <= gt_boxes[index][2] <= top + window_h
            }
            count = len(members)
            if count < MIN_FAR_TARGETS:
                continue
            exp_count = len(members & exp_matches)
            r18_count = len(members & r18_matches)
            gain = r18_count - exp_count
            exp_recall = exp_count / count
            r18_recall = r18_count / count
            score = gain * r18_recall * (1.20 - exp_recall) * math.log1p(count)
            if score > best["score"]:
                best = {
                    "score": score,
                    "far": count,
                    "exp": exp_count,
                    "r18": r18_count,
                    "gain": gain,
                    "exp_recall": exp_recall,
                    "r18_recall": r18_recall,
                    "crop": (
                        round(left * image_width), round(top * image_height),
                        round((left + window_w) * image_width),
                        round((top + window_h) * image_height),
                    ),
                }
    return best


def draw_boxes(image: Image.Image,
               boxes: list[tuple[int, float, float, float, float]],
               crop: tuple[int, int, int, int], color: str) -> Image.Image:
    image_width, image_height = image.size
    output = image.crop(crop)
    draw = ImageDraw.Draw(output)
    crop_left, crop_top, crop_right, crop_bottom = crop
    line_width = max(2, round(min(output.size) / 220))
    for box in boxes:
        left, top, right, bottom = xyxy(box)
        pixel_box = (
            round(left * image_width) - crop_left,
            round(top * image_height) - crop_top,
            round(right * image_width) - crop_left,
            round(bottom * image_height) - crop_top,
        )
        if pixel_box[2] < 0 or pixel_box[3] < 0 or pixel_box[0] > output.width or pixel_box[1] > output.height:
            continue
        draw.rectangle(pixel_box, outline=color, width=line_width)
    return output


def header_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    return ImageFont.truetype(font_path, size) if font_path.exists() else ImageFont.load_default()


def make_pair(image: Image.Image,
              exp_boxes: list[tuple[int, float, float, float, float]],
              r18_boxes: list[tuple[int, float, float, float, float]],
              crop: tuple[int, int, int, int], title: str) -> Image.Image:
    exp_image = draw_boxes(image, exp_boxes, crop, "#ff9f0a")
    r18_image = draw_boxes(image, r18_boxes, crop, "#00c853")
    panel_width = 700
    scale = panel_width / exp_image.width
    panel_height = round(exp_image.height * scale)
    exp_image = exp_image.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
    r18_image = r18_image.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
    header_height = 96
    canvas = Image.new("RGB", (panel_width * 2, panel_height + header_height), "#17191c")
    canvas.paste(exp_image, (0, header_height))
    canvas.paste(r18_image, (panel_width, header_height))
    draw = ImageDraw.Draw(canvas)
    font = header_font(28)
    small_font = header_font(20)
    exp_label_width = draw.textbbox((0, 0), "exp42", font=font)[2]
    r18_label_width = draw.textbbox((0, 0), "r18", font=font)[2]
    draw.text(((panel_width - exp_label_width) / 2, 8), "exp42", fill="#ffb74d", font=font)
    draw.text((panel_width + (panel_width - r18_label_width) / 2, 8), "r18", fill="#69f0ae", font=font)
    text_width = draw.textbbox((0, 0), title, font=small_font)[2]
    draw.text(((canvas.width - text_width) / 2, 55), title, fill="#f4f5f6", font=small_font)
    draw.line((panel_width, 0, panel_width, canvas.height), fill="#f4f5f6", width=2)
    return canvas


def mark_focus(comparison: Image.Image, crop: tuple[int, int, int, int],
               image_size: tuple[int, int]) -> None:
    """Mark the zoomed region on both halves of a full-image comparison."""
    draw = ImageDraw.Draw(comparison)
    image_width, image_height = image_size
    panel_width = comparison.width // 2
    header_height = 96
    displayed_height = comparison.height - header_height
    scale_x = panel_width / image_width
    scale_y = displayed_height / image_height
    left, top, right, bottom = crop
    for offset in (0, panel_width):
        rectangle = (
            round(left * scale_x) + offset,
            round(top * scale_y) + header_height,
            round(right * scale_x) + offset,
            round(bottom * scale_y) + header_height,
        )
        draw.rectangle(rectangle, outline="#ffffff", width=3)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    details = {}
    for image_path in sorted(IMAGE_DIR.glob("*.jpg")):
        stem = image_path.stem
        with Image.open(image_path) as source_image:
            image_width, image_height = source_image.size
        gt_boxes = read_yolo(GT_DIR / f"{stem}.txt")
        exp_boxes = read_yolo(EXP_DIR / f"{stem}.txt")
        r18_boxes = read_yolo(R18_DIR / f"{stem}.txt")
        far = far_indices(gt_boxes, image_width, image_height)
        exp_matches = matched_gt_indices(gt_boxes, exp_boxes) & far
        r18_matches = matched_gt_indices(gt_boxes, r18_boxes) & far
        r18_only = r18_matches - exp_matches
        exp_only = exp_matches - r18_matches
        far_count = len(far)
        exp_recall = len(exp_matches) / far_count if far_count else 0.0
        r18_recall = len(r18_matches) / far_count if far_count else 0.0
        gain = len(r18_matches) - len(exp_matches)
        recall_gain = r18_recall - exp_recall
        score = gain * (0.5 + r18_recall) * math.log1p(far_count)
        region = best_region(
            gt_boxes, far, exp_matches, r18_matches, image_width, image_height
        )
        row = {
            "filename": image_path.name,
            "far_gt": far_count,
            "exp42_tp": len(exp_matches),
            "r18_tp": len(r18_matches),
            "gain": gain,
            "exp42_recall": round(exp_recall, 4),
            "r18_recall": round(r18_recall, 4),
            "recall_gain": round(recall_gain, 4),
            "r18_only": len(r18_only),
            "exp42_only": len(exp_only),
            "score": round(score, 4),
            "region_far_gt": region["far"],
            "region_exp42_tp": region["exp"],
            "region_r18_tp": region["r18"],
            "region_gain": region["gain"],
            "region_exp42_recall": round(float(region["exp_recall"]), 4),
            "region_r18_recall": round(float(region["r18_recall"]), 4),
            "region_score": round(float(region["score"]), 4),
        }
        rows.append(row)
        details[image_path.name] = (
            gt_boxes, exp_boxes, r18_boxes, r18_only,
            image_width, image_height, region["crop"],
        )

    rows.sort(
        key=lambda row: (row["region_score"], row["region_gain"], row["region_r18_recall"]),
        reverse=True,
    )
    csv_path = OUTPUT_DIR / "ranking.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    candidates = [
        row for row in rows
        if row["region_far_gt"] >= MIN_FAR_TARGETS
        and row["region_gain"] >= 4
        and row["region_r18_recall"] >= 0.55
        and row["region_r18_recall"] - row["region_exp42_recall"] >= 0.18
    ][:30]
    for rank, row in enumerate(candidates, 1):
        filename = row["filename"]
        gt_boxes, exp_boxes, r18_boxes, r18_only, image_width, image_height, crop = details[filename]
        with Image.open(IMAGE_DIR / filename) as source_image:
            image = source_image.convert("RGB")
        title = (
            f"region far GT {row['region_far_gt']}  |  correct: "
            f"{row['region_exp42_tp']} vs {row['region_r18_tp']}"
            f"  |  gain +{row['region_gain']}"
        )
        comparison = make_pair(image, exp_boxes, r18_boxes, crop, title)
        comparison.save(OUTPUT_DIR / f"candidate_{rank:02d}_{Path(filename).stem}.jpg", quality=94)

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    rows_by_filename = {row["filename"]: row for row in rows}
    selected_rows = []
    for rank, filename in enumerate(FINAL_SELECTION, 1):
        row = rows_by_filename[filename]
        selected_rows.append(row)
        gt_boxes, exp_boxes, r18_boxes, r18_only, image_width, image_height, crop = details[filename]
        with Image.open(IMAGE_DIR / filename) as source_image:
            image = source_image.convert("RGB")
        title = (
            f"far-target region: correct {row['region_exp42_tp']} vs "
            f"{row['region_r18_tp']} of {row['region_far_gt']}"
        )
        full = make_pair(
            image, exp_boxes, r18_boxes,
            (0, 0, image_width, image_height), title,
        )
        mark_focus(full, crop, (image_width, image_height))
        zoom = make_pair(image, exp_boxes, r18_boxes, crop, title)
        stem = Path(filename).stem
        full.save(FINAL_DIR / f"{rank:02d}_{stem}_full.jpg", quality=95)
        zoom.save(FINAL_DIR / f"{rank:02d}_{stem}_zoom.jpg", quality=95)

    with (FINAL_DIR / "selected.csv").open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(selected_rows)

    print(f"Analyzed {len(rows)} image pairs")
    print(f"Saved ranking to {csv_path}")
    print(f"Saved {len(candidates)} candidate comparisons to {OUTPUT_DIR}")
    print(f"Saved {len(selected_rows)} reviewed final pairs to {FINAL_DIR}")
    for rank, row in enumerate(candidates[:15], 1):
        print(
            f"{rank:2d}. {row['filename']} far={row['far_gt']} "
            f"region={row['region_far_gt']} "
            f"exp42={row['region_exp42_tp']} r18={row['region_r18_tp']} "
            f"gain=+{row['region_gain']}"
        )


if __name__ == "__main__":
    main()
