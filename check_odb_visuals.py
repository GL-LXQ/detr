"""Audit published cases against a fresh forward pass and the VisDrone archive, without touching the figures."""

import json
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pypdf import PdfReader

from scan_odb_visuals import ARCHIVE, KEYS, OUT, WORK, af, dump, read_cache, vp


@torch.inference_mode()
def main():
    vp.setup()
    report = json.loads((OUT / "manifest.json").read_text())
    checks = {}
    with ZipFile(ARCHIVE) as z:
        keys = list(json.loads((WORK / "scan.json").read_text())["cache_sha256"])
        assert len(keys) == 548
        for key in keys:
            assert (vp.DATA.parent / key).read_bytes() == z.read(
                "VisDrone2019-DET-val/images/" + key.split("/")[-1]
            )
    checks["byte_identical_archive_jpegs"] = len(keys)
    boxes = json.loads((WORK / "boxes.json").read_text())
    models = {k: vp.load(k)[0] for k in KEYS}
    errs = {k: 0.0 for k in ("decoder", "model.5", "model.19")}
    for f in ("fig5", "fig6"):
        for ext, sha in report[f]["output"]["sha256"].items():
            assert sha == af.fingerprint(OUT / f"{f}.{ext}")
        pdf = PdfReader(OUT / f"{f}.pdf")
        assert len(pdf.pages) == 1
        page = pdf.pages[0]
        assert abs(float(page.mediabox.width) * 25.4 / 72 - 178) < 0.001
        fonts = page["/Resources"]["/Font"].get_object()
        assert len(fonts) == 2 and all("/FontFile2" in o.get_object()["/FontDescriptor"] for o in fonts.values())
        with Image.open(OUT / f"{f}.png") as png:
            assert tuple(report[f]["output"]["png_pixels"]) == png.size and abs(png.info["dpi"][0] - 600) < 0.1
            png.verify()
        for row in report[f]["cases"]:
            key = row["image"]
            cache = read_cache(key)
            img = cv2.imread(str(vp.DATA.parent / key))
            rgb = cv2.cvtColor(cv2.resize(img, (640, 640), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).to(vp.DEVICE).float() / 255
            for k, m in models.items():
                buf = {}
                handles = [
                    m.model[i].register_forward_hook(
                        lambda mod, inputs, output, i=i, buf=buf: buf.update({i: output.clone()})
                    )
                    for i in (5, 19)
                ]
                q = m(x)[0][0].cpu().numpy()
                for hook in handles:
                    hook.remove()
                errs["decoder"] = max(errs["decoder"], float(abs(q - cache[k]).max()))
                for i in (5, 19):
                    feat = buf[i].abs().mean(1)[0].cpu().numpy()
                    errs[f"model.{i}"] = max(errs[f"model.{i}"], float(abs(feat - cache[f"{k}_{i}"]).max()))
                if f == "fig6":
                    record = row["models"][k]
                    xx, yy, ww, hh = row["roi"]
                    h, w = img.shape[:2]
                    selected = {
                        j
                        for j, pred in enumerate(q)
                        if pred[4:].max() > np.float32(0.30)
                        and xx <= pred[0] * w < xx + ww
                        and yy <= pred[1] * h < yy + hh
                    }
                    saved = {p["query"] for p in record["predictions"]}
                    assert saved <= selected
                    # Any additional query over the cutoff must be an ignored detection.
                    logged = boxes[key]["pred"][KEYS.index(k)]
                    assert selected - saved <= {p["query"] for p in logged if p["status"] == "ignored"}
                    for p in record["predictions"]:
                        raw = q[p["query"]]
                        cx, cy, bw, bh = raw[:4].astype(float) * [w, h, w, h]
                        np.testing.assert_allclose(p["box"], [cx - bw / 2, cy - bh / 2, bw, bh], rtol=1e-7)
                        assert p["cls"] == int(raw[4:].argmax() + 1) and p["score"] == raw[4:].max()
                print(f, key, k, "checked")
    assert max(errs.values()) < 1e-6, errs
    checks["max_abs_repeat_errors"] = errs
    checks["png_and_pdf"] = (
        "Both single-page, 178 mm wide, embedded regular and bold TrueType fonts. PNG previews at 600 dpi."
    )
    cases = report["fig6"]["cases"]
    for k in KEYS:
        checks[k + "_selected_counts"] = {
            name: sum(c["models"][k]["counts"][name] for c in cases) for name in ["TP", "FP", "FN"]
        }
    stats = pd.read_csv(WORK / "candidates.csv")
    prior = pd.read_csv(vp.OUT / "targets.csv")
    pair = stats.merge(prior, on=["image", "object_id"], validate="1:1")
    assert len(pair) == len(stats) == len(prior) == 26353
    checks["paired_gt"] = len(pair)
    checks["max_lc_discrepancy"] = {
        key: float(abs(pair["backbone_p3_lc_" + key] - pair[col]).max())
        for key, col in zip(KEYS, ["lc_b", "lc_o"])
    }
    assert max(checks["max_lc_discrepancy"].values()) < 1e-6
    checks["small_transitions"] = {k: int(stats[k].sum()) for k in ["recovered", "lost"]}
    frame = pd.read_csv(WORK / "detections.csv")
    assert frame.image.is_unique and len(frame) == 548
    assert frame.drop(columns=["image"]).sum().to_dict() == report["total"]
    dump(OUT / "audit.json", checks)
    print(checks)


if __name__ == "__main__":
    main()
