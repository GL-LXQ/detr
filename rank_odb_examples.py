"""Rank VisDrone crops by foreground selectivity and by paired FN/TP transitions."""

import json
from contextlib import ExitStack

import cv2
import numpy as np
import pandas as pd

from scan_odb_visuals import (
    ARCHIVE,
    KEYS,
    PREFIX,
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


def review_sheet(frame, examples):
    """Inspect candidates before fixing publication ROIs. Tiles use unmodified RGB and one focus box."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from matplotlib.patches import Rectangle

    active = frame[frame.admissible & ~frame.lost].copy()
    active["scene"] = active.image.str.split("/").str[-1].str.split("_").str[0]
    active["rank_gain"] = active.score - 0.0015 * active.brightness_gap
    active["rank_recovery"] = active.joint_conf + active.joint_iou - 0.003 * active.fg
    picks = []
    for name, group, field in (
        ("Car", active[(active.cls == 4) & (active.fg < 125) & (active.fg < active.bg)], "rank_gain"),
        ("Low contrast", active[(active.cls != 4) & (active.brightness_gap < 16)], "rank_gain"),
        ("Recovered", active[active.recovered & (active.fg < 100)], "rank_recovery"),
    ):
        for r in group.sort_values(field, ascending=False).drop_duplicates("scene").head(5).itertuples():
            picks.append(
                {
                    "image": r.image,
                    "roi": [r.rx, r.ry, r.rw, r.rh],
                    "box": [r.x, r.y, r.w, r.h],
                    "focus_id": int(r.object_id),
                    "focus": "GT",
                    "group": name,
                    "legend": (
                        f"FN to TP, score {r.joint_conf:.2f}"
                        if name == "Recovered"
                        else f"{name}, ΔT {r.gain:+.2f}"
                    ),
                }
            )
    # Separate false positives from near misses and class switches for visual review.
    extras = []
    for image, case in examples.items():
        for p in case["pred"][0]:
            if p["status"] != "FP" or p["max_iou_any"] > 0.05 or p["ignore_ioa"] > 0.05:
                continue
            x, y, w, h = p["box"]
            if min(w, h) < 5 or max(w, h) > 70:
                continue
            if any(
                abs(q["box"][0] + 0.5 * q["box"][2] - x - w / 2) < w
                and abs(q["box"][1] + 0.5 * q["box"][3] - y - h / 2) < h
                for q in case["pred"][1]
            ):
                continue
            sw = 8 * round(max(128, 6 * w, 6 * h) / 8)
            sh = sw * 5 // 8
            rx, ry = round(x + (w - sw) / 2), round(y + (h - sh) / 2)
            if rx < 0 or ry < 0 or rx + sw > case["hw"][1] or ry + sh > case["hw"][0]:
                continue
            extras.append(
                {
                    "image": image,
                    "roi": [rx, ry, sw, sh],
                    "box": p["box"],
                    "focus_id": p["query"],
                    "focus": "baseline query",
                    "group": "Isolated FP",
                    "legend": f"Baseline FP, score {p['score']:.2f}",
                    "score": p["score"],
                }
            )
    seen = set()
    for item in sorted(extras, key=lambda a: -a["score"]):
        scene = item["image"].split("/")[-1].split("_")[0]
        if scene not in seen:
            picks.append(item)
            seen.add(scene)
        if len(seen) == 5:
            break
    dump(WORK / "shortlist.json", picks)
    with plt.rc_context({"font.family": "Liberation Serif", "font.size": 11}):
        fig, axes = plt.subplots(4, 5, figsize=(14.6, 9.45))
        fig.subplots_adjust(left=0.012, right=0.988, top=0.95, bottom=0.04, hspace=0.34, wspace=0.065)
        for ax, p in zip(axes.flat, picks):
            rx, ry, sw, sh = p["roi"]
            x, y, w, h = p["box"]
            rgb = af.read_bgr(vp.DATA.parent / p["image"])[ry : ry + sh, rx : rx + sw, ::-1]
            ax.imshow(rgb, extent=(0, sw, sh, 0), interpolation="bilinear")
            color = "#ffad18" if p["group"] == "Isolated FP" else "#23f2f2"
            rect = Rectangle(
                (x - rx, y - ry),
                w,
                h,
                fill=False,
                edgecolor=color,
                lw=1.1,
                path_effects=[pe.withStroke(linewidth=2.1, foreground="#0e1419")],
            )
            ax.add_patch(rect)
            ax.axis("off")
            ax.set_title(p["legend"], fontsize=11.5, fontweight="bold", pad=4)
            ax.text(
                0.5, -0.04, p["image"].split("/")[-1], ha="center", va="top", transform=ax.transAxes, fontsize=10
            )
        fig.savefig(WORK / "shortlist.png", dpi=140, facecolor="white")
        plt.close(fig)


def rank():
    cv2.setNumThreads(1)
    info = json.loads((WORK / "scan.json").read_text())
    metrics, examples = [], {}
    with ExitStack() as stack:
        reader = af.AnnotationReader(ARCHIVE, "visdrone", "val", PREFIX, stack)
        for i, key in enumerate(info["cache_sha256"], 1):
            data = read_cache(key)
            h, w = data["hw"].tolist()
            anns = annotations(reader, key, (h, w))
            gt = objects(anns)
            preds = [match(data[k], (h, w), anns)[0] for k in KEYS]
            tp = [{p["gt_id"]: p for p in pred if p["status"] == "TP"} for pred in preds]
            examples[key] = {
                "gt": gt,
                "pred": preds,
                "hw": [h, w],
                "ignored": [list(a.xywh) for a in anns if a.ignored],
            }
            raw = maps(data, 5)
            disp, _ = af.shared_display(*raw, [1, 99])
            a, b, diff = disp
            gray = cv2.cvtColor(af.read_bgr(vp.DATA.parent / key), cv2.COLOR_BGR2GRAY)
            ignore, busy = np.zeros((h, w), bool), np.zeros((h, w), bool)
            for ann in anns:
                s = af.box_slice(af.raster_box(ann.xywh, (h, w)))
                busy[s] = True
                if ann.ignored:
                    ignore[s] = True
            for g in gt:
                x, y, bw, bh = g["box"]
                if bw * bh >= 1024:
                    continue
                fg = af.box_slice(af.raster_box(g["box"], (h, w)))
                bg = af.box_slice(af.raster_box(af.expanded(g["box"], 2), (h, w)))
                fgok, bgok = ~ignore[fg], ~busy[bg]
                if not fgok.any() or bgok.sum() < 16:
                    continue
                cx, cy = x + bw / 2, y + bh / 2
                sw = round(max(112, 6 * bw, 7 * bh, w / 10) / 8) * 8
                sh = sw * 5 // 8
                rx, ry = round(cx - sw / 2), round(cy - sh / 2)
                rr = np.s_[max(0, ry) : ry + sh, max(0, rx) : rx + sw]
                scale = max(1, sw // 120)
                free = ~busy[rr][::scale, ::scale]
                if not free.any():
                    free = np.ones_like(free)
                off = diff[rr][::scale, ::scale][free]
                base = a[fg][fgok].mean()
                joint = b[fg][fgok].mean()
                gray_fg, gray_bg = gray[fg][fgok].mean(), gray[bg][bgok].mean()
                gain = joint - base
                back = off.mean()
                lc = [af.local_metrics(m, fgok, bgok, fg, bg, 1e-10)[3] for m in raw]
                o = g["id"]
                recovered = o not in tp[0] and o in tp[1]
                lost = o in tp[0] and o not in tp[1]
                selectivity = gain - 1.4 * back + 0.6 * (lc[1] - lc[0]) - 0.3 * base
                metrics.append(
                    {
                        "image": key,
                        "object_id": o,
                        "cls": g["cls"],
                        "x": x,
                        "y": y,
                        "w": bw,
                        "h": bh,
                        "rx": rx,
                        "ry": ry,
                        "rw": sw,
                        "rh": sh,
                        "fg": gray_fg,
                        "bg": gray_bg,
                        "brightness_gap": abs(gray_fg - gray_bg),
                        "base": base,
                        "joint": joint,
                        "gain": gain,
                        "background_gain": back,
                        "lc_b": lc[0],
                        "lc_o": lc[1],
                        "score": selectivity,
                        "recovered": recovered,
                        "lost": lost,
                        "joint_conf": tp[1].get(o, {}).get("score", 0),
                        "joint_iou": tp[1].get(o, {}).get("iou", 0),
                        "baseline_conf": tp[0].get(o, {}).get("score", 0),
                        "admissible": rx >= 0 and ry >= 0 and rx + sw <= w and ry + sh <= h,
                    }
                )
            if i % 100 == 0:
                print(i, len(metrics), flush=True)
    frame = pd.DataFrame(metrics)
    require(len(frame) == 26353, "Unexpected small-object set")
    prior = vp.OUT / "targets.csv"
    if prior.exists():
        old = pd.read_csv(prior)
        paired = frame.merge(old, on=["image", "object_id"], validate="1:1")
        require(len(paired) == len(frame), "Different object IDs")
        for k, metric in zip(KEYS, ["lc_b", "lc_o"]):
            err = (paired[metric] - paired["backbone_p3_lc_" + k]).abs().max()
            print(k, "maximum LC discrepancy", err)
            require(err < 1e-5, "Mismatch with paper results")
    print(frame.groupby("cls")[["recovered", "lost"]].sum(), frame[["recovered", "lost"]].sum())
    frame.sort_values("score", ascending=False).to_csv(WORK / "candidates.csv", index=False)
    dump(WORK / "boxes.json", examples)
    review_sheet(frame, examples)


if __name__ == "__main__":
    rank()
