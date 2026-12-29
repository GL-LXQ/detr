"""Draw matched examples and full-val medians after verify_odb_paper.py features."""
import csv
import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from matplotlib import colormaps

from verify_odb_paper import ROOT, OUT, PATHS, LAYERS, af, setup, extract_maps, load, require, save
try:
    import reportlab
except ModuleNotFoundError:
    sys.path.append('/usr/lib/python3/dist-packages')
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Fixed examples from the original Figure 3 and its alternate view. No ranking by the new results.
EXAMPLES = [
    ('0000316_01001_d_0000524.jpg', 16, (756, 543, 192, 108)),
    ('0000153_01201_d_0000001.jpg', 49, (552, 265, 128, 72)),
    ('0000360_00785_d_0000717.jpg', 43, (190, 406, 272, 153)),
]
LIMIT = 0.16
H = 546
X = [26, 174, 334, 482, 642, 790]
PW = 142
PH = PW*9/16
W = X[-1]+PW+10
INK, MUTED, ACCENT = '#152638', '#3b5060', '#00695f'


def text(c, x, top, string, size=12, font='Reg', color=INK, align='center'):
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    fn = {'center': c.drawCentredString, 'left': c.drawString, 'right': c.drawRightString}[align]
    fn(x, H-top, string)


def line(c, x1, x2, top, color='#becad0', width=.7):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.line(x1, H-top, x2, H-top)


def place(c, pixels, x, top, w=PW, h=PH):
    c.drawImage(ImageReader(Image.fromarray(np.ascontiguousarray(pixels))), x, H-top-h,
                width=w, height=h, preserveAspectRatio=False)


def mark(c, x, top, rect, view, dashed=False):
    vx, vy, vw, vh = view
    bx, by, bw, bh = rect
    c.saveState()
    for weight, col in [(2.1, '#172237'), (1.0, '#ffffff' if dashed else '#32fff4')]:
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(weight)
        if dashed:
            c.setDash(3, 1.9)
        c.rect(x+PW*(bx-vx)/vw, H-top-PH*(by+bh-vy)/vh, PW*bw/vw, PH*bh/vh, stroke=1, fill=0)
    c.restoreState()


def colors(values):
    return colormaps['RdBu_r'](np.clip(values/(2*LIMIT)+0.5, 0., 1.), bytes=True)[:, :, :3]


def draw_scene(c, i, spec, models, reader, row):
    filename, obj_id, roi = spec
    path = ROOT/'dataset/images/val'/filename
    rgb, geom, maps = extract_maps(models, path)
    height, width = geom.original_hw
    _, annotations = reader.read(path, geom.original_hw)
    target = next(a for a in annotations if a.index == obj_id)
    mask = np.zeros((height, width), bool)
    for a in annotations:
        mask[af.box_slice(af.raster_box(a.xywh, mask.shape))] = True
    ring = af.box_slice(af.raster_box(af.expanded(target.xywh, 2), mask.shape))
    require((~mask[ring]).sum() == int(row['background_pixels']), 'Background mask mismatch')
    crop = af.box_slice(af.raster_box(roi, mask.shape))
    y = 55 + 106*i
    text(c, 12, y+13, f'({chr(97+i)})', 12, 'Bold')
    # Fit original RGB image without changing its aspect ratio.
    require(abs(width/height-16/9) < 0.003, 'Update scene layout for a different aspect ratio')
    place(c, rgb, X[0], y)
    mark(c, X[0], y, roi, (0, 0, width, height), True)
    place(c, rgb[crop], X[1], y)
    mark(c, X[1], y, target.xywh, roi)
    text(c, X[0]+PW/2, y+PH+14, 'Scene '+filename.split('_')[0], 11, color=MUTED)
    text(c, X[1]+PW/2, y+PH+14, '%d × %d px' % target.xywh[2:], 11, color=MUTED)
    entry = dict(image=row['image'], object_id=obj_id, roi_xywh=roi, focus_xywh=target.xywh, contrasts={})
    for j, (layer, key) in enumerate((l, m) for l in LAYERS for m in ('baseline','joint')):
        raw = maps[layer, key]
        bg = raw[ring][~mask[ring]].mean(dtype=np.float64)
        contrast = (raw[crop].astype(np.float64)-bg)/bg
        lc = float(row[f'{layer}_lc_{key}'])
        local_box = af.box_slice(af.raster_box(target.xywh, mask.shape))
        require(abs((raw[local_box].mean(dtype=np.float64)-bg)/bg-lc) < 1e-7, 'LC mismatch')
        entry['contrasts'][f'{layer}_{key}'] = dict(lc=lc, background=bg)
        x = X[2+j]
        place(c, colors(contrast), x, y)
        mark(c, x, y, target.xywh, roi)
        text(c, x+PW/2, y+PH+14, f'LC {lc:+.4f}', 11.6, 'Reg', INK)
    return entry


@torch.inference_mode()
def main():
    setup()
    for name, variant in [('Reg', 'Regular'), ('Bold', 'Bold')]:
        pdfmetrics.registerFont(TTFont(name, f'/usr/share/fonts/truetype/liberation2/LiberationSans-{variant}.ttf'))
    report = json.loads((OUT/'features.json').read_text())
    keys = ('baseline','joint')
    for k in keys:
        require(report['weights'][k]['sha256'] == af.fingerprint(PATHS[k]), 'Model changed')
    models = {k: load(k)[0] for k in keys}
    ids = {(f, i) for f, i, _ in EXAMPLES}
    with (OUT/'targets.csv').open() as f:
        rows = {(Path(r['image']).name, int(r['object_id'])): r for r in csv.DictReader(f)
                if (Path(r['image']).name, int(r['object_id'])) in ids}
    pdf = ROOT/'output/pdf/figure3.pdf'
    pdf.parent.mkdir(parents=True, exist_ok=True)
    c = Canvas(str(pdf), pagesize=(W,H), pageCompression=1)
    c.setTitle('Small-object contrast at two P3 outputs on VisDrone2019-val')
    c.setAuthor('ODB-DETR')
    for j, title in enumerate(['VisDrone2019-val', 'Backbone P3', 'Neck P3']):
        xl, xr = X[2*j], X[2*j+1]+PW
        text(c, (xl+xr)/2, 19, title, 15, 'Bold')
        line(c, xl, xr, 26, '#6b808e', 1)
    for j, title in enumerate(['Full image', 'Target crop'] + ['RT-DETR-R18', 'ODB-DETR']*2):
        text(c, X[j]+PW/2, 45, title, 13, 'Bold' if j in (3,5) else 'Reg')
    with ExitStack() as stack:
        reader = af.AnnotationReader(ROOT/'dataset/visdrone2019.zip', 'visdrone', 'val', None, stack)
        examples = [draw_scene(c, i, s, models, reader, rows[s[:2]]) for i, s in enumerate(EXAMPLES)]
    save('figure3_selection.json', dict(rows=examples, weights={k:report['weights'][k] for k in keys},
         display='Per-pixel (response - local background)/local background, clipped for display only',
         range=[-LIMIT, LIMIT], colormap='RdBu_r', selection='Two prior regions and alternate crossroad'))
    line(c, X[0], X[-1]+PW, 373)
    text(c, X[0], 397, 'Pixel contrast relative to the local background', 12, 'Reg', INK, 'left')
    bar = colors(np.linspace(-LIMIT,LIMIT,640)[None, :].repeat(8,axis=0))
    place(c, bar, 326, 385, 288, 10)
    for j, label in enumerate(['−0.16','−0.08','0','+0.08','+0.16']):
        text(c, 326+72*j, 408, label, 10, 'Reg', MUTED)
    mark(c, 663, 386, (0,0,10,10), (0,0,PW,PH))
    text(c, 680, 396, 'Ground truth', 11, align='left')
    mark(c, 798, 386, (0,0,16,10), (0,0,PW,PH), True)
    text(c, 821, 396, 'Crop region', 11, align='left')
    line(c, X[0], X[-1]+PW, 418, '#687f8b', 1)
    for x, title in zip(X[::2], ['All 26,353 small targets', 'Backbone P3', 'Neck P3']):
        text(c, x+PW+3, 440, title, 13, 'Bold')
    line(c, X[0], X[-1]+PW, 449)
    for i, met in enumerate(('LC','SCR')):
        y = 471+i*28
        text(c, X[0]+PW+3, y, 'Median '+met, 12.5, 'Reg')
        for j, layer in enumerate(LAYERS):
            s = next(s for s in report['summary'] if s['stage']==layer and s['metric']==met)
            x = X[2+j*2]
            text(c, x+98, y, f"{s['reference_median']:.6f}   →   {s['candidate_median']:.6f}", 13)
            text(c, x+244, y, f"{s['median_change_pct']:+.2f}%", 13, 'Bold', ACCENT)
            if met == 'LC':
                text(c, x+98, 527, f"{s['improved']:,} of {s['n_targets']:,}", 13)
                text(c, x+244, 527, f"{s['improved_pct']:.2f}%", 13, 'Bold')
    text(c, X[0]+PW+3, 527, 'Targets with higher LC in ODB-DETR', 12.5)
    line(c, X[0], X[-1]+PW, 537, '#687f8b', 1)
    c.showPage()
    c.save()
    shutil.copyfile(pdf, OUT/'figure3.pdf')
    subprocess.run(['/usr/bin/pdftoppm','-singlefile','-png','-r','260',str(pdf),str(OUT/'figure3')], check=True)


if __name__ == '__main__':
    main()
