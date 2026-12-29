"""Paired, full-frame inference for Figs. 5 and 6. Run from the project root."""

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

import analyze_odb_features as af
import verify_odb_paper as vp
from visdrone_ablation import ROOT, require

WORK = ROOT / "runs/analysis/odb_visuals"
CACHE = WORK / "paired"
OUT = ROOT / "output/pdf/odb_visuals"
KEYS = ("baseline", "joint")
LAYERS = (5, 19)
CONF, IOU, IOA = 0.30, 0.50, 0.50
ARCHIVE = ROOT / "dataset/visdrone2019.zip"
PREFIX = "VisDrone2019-DET-val/annotations"
CONTROL = {
    "baseline": "a58a75c9a8bafde23755e42f67b9e18c74f11a653a9e317a54ece8db3868cf1b",
    "joint": "b87b01c829f2dc423b7a0fa4315826ff59e14391fd32e7217456499e025a11af",
}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def filename(key):
    return CACHE / (Path(key).stem + ".npz")


def read_cache(key):
    info = json.loads((WORK / "scan.json").read_text())
    require(info["weights_sha256"] == CONTROL, "Checkpoint conflict")
    require(af.fingerprint(filename(key)) == info["cache_sha256"][key], "Unverified cache")
    with np.load(filename(key), allow_pickle=False) as data:
        require(
            str(data["image"]) == key and str(data["sha256"]) == af.fingerprint(vp.DATA.parent / key),
            "Image or ID conflict",
        )
        return dict(data)


def annotations(reader, key, hw):
    return reader.read(vp.DATA.parent / key, hw)[1]


def objects(anns):
    return [{"id": a.index, "cls": a.category, "box": list(a.xywh)} for a in anns if not a.ignored]


def intersections(box, boxes):
    x, y, w, h = box
    return np.maximum(0.0, np.minimum(x + w, boxes[:, 0] + boxes[:, 2]) - np.maximum(x, boxes[:, 0])) * np.maximum(
        0.0, np.minimum(y + h, boxes[:, 1] + boxes[:, 3]) - np.maximum(y, boxes[:, 1])
    )


def match(raw, hw, anns, conf=CONF):
    """Full image, highest class per query, same-class greedy matches by score. No NMS."""
    gt = objects(anns)
    boxes = np.asarray([g["box"] for g in gt], float).reshape(-1, 4)
    ignore = np.asarray([a.xywh for a in anns if a.ignored], float).reshape(-1, 4)
    cats = np.array([g["cls"] for g in gt], int)
    free = np.ones(len(gt), dtype=bool)
    scores = raw[:, 4:].max(axis=-1)
    pred = []
    for q in np.argsort(-scores, kind="stable"):
        if scores[q] <= np.float32(conf):
            break
        cls = int(raw[q, 4:].argmax()) + 1
        cx, cy, w, h = raw[q, :4].astype(float) * np.array([hw[1], hw[0]] * 2)
        box = [cx - w / 2, cy - h / 2, w, h]
        inter = intersections(box, boxes)
        ious = inter / np.maximum(1e-12, w * h + boxes[:, 2] * boxes[:, 3] - inter)
        ioa = float(intersections(box, ignore).max(initial=0.0) / max(w * h, 1e-12))
        candidates = np.where(free & (cls == cats) & (ious >= IOU))[0]
        best = int(candidates[ious[candidates].argmax()]) if candidates.size else None
        if best is not None:
            free[best] = False
        pred.append(
            {
                "query": int(q),
                "cls": cls,
                "score": float(scores[q]),
                "box": box,
                "status": "TP" if best is not None else "ignored" if ioa >= IOA else "FP",
                "gt_id": gt[best]["id"] if best is not None else None,
                "iou": float(ious[best]) if best is not None else None,
                "max_iou_any": float(ious.max(initial=0.0)),
                "ignore_ioa": ioa,
            }
        )
    return pred, [g for g, f in zip(gt, free) if f]


def maps(data, layer):
    h, w = data["hw"].tolist()
    geom = af.Geometry((h, w), (640, 640), (0, 0, 640, 640))
    return tuple(geom.restore(data[f"{k}_{layer}"]) for k in KEYS)


def hook_for(buf, name):
    def store(module, args, value):
        require(value.dtype == torch.float32 and value.shape[-2:] == (80, 80), "Wrong P3")
        buf[name] = value.detach().abs().mean(1)[0].cpu().numpy()

    return store


@torch.inference_mode()
def scan():
    vp.setup()
    CACHE.mkdir(parents=True, exist_ok=True)
    report = vp.metadata(KEYS, 1)
    hashes = {k: report["weights"][k]["sha256"] for k in KEYS}
    require(hashes == CONTROL, "Unexpected control weights")
    report.update(
        weights_sha256=hashes,
        fused=False,
        layers=[f"model.{i}" for i in LAYERS],
        aggregation="absmean",
        percentiles=[1, 99],
        confidence_gt=CONF,
        match_iou_gte=IOU,
        ignore_ioa_gte=IOA,
        nms=False,
        annotations=str(ARCHIVE),
        prefix=PREFIX,
        archive_sha256=af.fingerprint(ARCHIVE),
        cache_sha256={},
    )
    print(json.dumps(report, indent=2), flush=True)
    _, images = af.dataset_images(vp.DATA, "val")
    require(len(set(map(filename, images))) == len(images) == 548, "Nonunique IDs")
    models = {k: vp.load(k)[0] for k in KEYS}
    require(models["baseline"].names == models["joint"].names, "Class ordering mismatch")
    report["classes"] = models["baseline"].names
    buf, summaries = {}, []
    with ExitStack() as stack:
        reader = af.AnnotationReader(ARCHIVE, "visdrone", "val", PREFIX, stack)
        for key, model in models.items():
            for layer in LAYERS:
                stack.enter_context(model.model[layer].register_forward_hook(hook_for(buf, f"{key}_{layer}")))
        for i, (key, path) in enumerate(images.items(), 1):
            x, geom = af.prepare_image(af.read_bgr(path), 640, "stretch", vp.DEVICE)
            require(tuple(x.shape) == (1, 3, 640, 640), "Wrong input size")
            anns = annotations(reader, key, geom.original_hw)
            row = {"image": key, "valid_gt": len(objects(anns))}
            buf.clear()
            for k, model in models.items():
                raw = model(x)[0][0].detach().cpu().numpy()
                require(raw.shape == (300, 14) and raw.dtype == np.float32, "Unexpected decoder output")
                buf[k] = raw
                pred, missed = match(raw, geom.original_hw, anns)
                row[k + "_fn"] = len(missed)
                for v in ("TP", "FP", "ignored"):
                    row[k + "_" + v.lower()] = sum(d["status"] == v for d in pred)
                require(row[k + "_fn"] + row[k + "_tp"] == row["valid_gt"], "GT count mismatch")
            require(len(buf) == 6 and all(np.isfinite(v).all() for v in buf.values()), "Missing/invalid data")
            np.savez(filename(key), image=key, hw=geom.original_hw, sha256=af.fingerprint(path), **buf)
            report["cache_sha256"][key] = af.fingerprint(filename(key))
            summaries.append(row)
            if i == 1 or i % 50 == 0 or i == len(images):
                print(i, key, row, flush=True)
    af.write_csv(WORK / "detections.csv", summaries)
    report["total"] = {k: sum(row[k] for row in summaries) for k in summaries[0] if k != "image"}
    report["seen"] = len(summaries)
    print(report["total"])
    dump(WORK / "scan.json", report)


if __name__ == "__main__":
    scan()
