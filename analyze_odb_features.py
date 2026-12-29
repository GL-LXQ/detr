r"""Offline paired P3 feature analysis for the RT-DETR-R18 ODB-Block figure.

Run from the project environment with two trusted, locally trained .pt files:

    python analyze_odb_features.py analyze --baseline baseline.pt --odb odb.pt \
        --data dataset/data.yaml --annotations dataset/visdrone2019.zip \
        --output runs/analysis/odb_figure3 --check-deploy
    python analyze_odb_features.py render --report runs/analysis/odb_figure3/report.json

To override the two suggested views, pass --selection with a JSON array of two
objects. Each takes an image ID from images.csv and an optional roi_xywh in
original image pixels and object_id from targets.csv. An example is written to
suggested_selection.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Tuple
from zipfile import ZipFile

import cv2
import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use('Agg')
from matplotlib import font_manager, patheffects, pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

# The analysis accepts only existing local files. Disable Ultralytics auto-install.
os.environ['YOLO_AUTOINSTALL'] = 'false'
from ultralytics.data.augment import LetterBox
from ultralytics.data.utils import IMG_FORMATS, img2label_paths
from ultralytics.nn.extra_modules.myModules.odb_block import ODBBlock
from ultralytics.nn.tasks import RTDETRDetectionModel, attempt_load_one_weight


CLASSES = ('pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
           'tricycle', 'awning-tricycle', 'bus', 'motor')
TITLES = ('Input (ROI)', 'Baseline (BasicBlock)', 'Ours (ODB-Block)', 'PositiveDiff (Ours - Baseline)+')
PAPER_TITLES = (*TITLES[:3], 'PositiveDiff (Ours − Baseline)⁺')
POSITIVE_GAIN_MAX = 0.50
POSITIVE_GAIN_CMAP = 'magma'
METRICS = ('lc_baseline', 'lc_odb', 'lc_delta', 'scr_baseline', 'scr_odb', 'scr_delta',
           'target_delta', 'background_delta', 'target_positive', 'background_positive')
PixelBox = Tuple[int, int, int, int]


@dataclass(frozen=True)
class Annotation:
    index: int
    category: int
    ignored: bool
    xywh: tuple[float, float, float, float]


@dataclass(frozen=True)
class Geometry:
    original_hw: tuple[int, int]
    input_hw: tuple[int, int]
    content: PixelBox  # xyxy window in the network canvas, excluding padding

    def restore(self, feature: np.ndarray) -> np.ndarray:
        """Map cell centers to the network canvas, crop padding, then recover image pixels."""
        input_h, input_w = self.input_hw
        h, w = self.original_hw
        x0, y0, x1, y1 = self.content
        canvas = cv2.resize(feature, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(canvas[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR)


@dataclass
class Frame:
    rgb: np.ndarray
    geometry: Geometry
    raw: tuple[np.ndarray, np.ndarray]
    display: tuple[np.ndarray, np.ndarray, np.ndarray]
    clip: tuple[float, float]


def existing_file(path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'Local file missing: {path}')
    return path


def fingerprint(path: Path) -> str:
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def file_under(root: Path, name: str) -> Path:
    return (root / Path(name).expanduser()).resolve()


def dataset_images(data: Path, split: str) -> tuple[Path, dict[str, Path]]:
    """Resolve local Ultralytics YAML, a VisDrone split root, or an images directory."""
    data = data.expanduser().resolve()
    if data.is_file():
        manifest = yaml.safe_load(data.read_text(encoding='utf-8'))
        if not isinstance(manifest, dict) or not manifest.get(split):
            raise ValueError(f'{data} has no image paths for split {split!r}')
        root = file_under(data.parent, manifest.get('path') or '.')
        names = manifest[split] if isinstance(manifest[split], list) else [manifest[split]]
        sources = [file_under(root, name) for name in names]
    elif data.is_dir():
        root = data
        native_split = 'test-dev' if split == 'test' else split
        options = (root / f'VisDrone2019-DET-{native_split}' / 'images',
                   root / 'images' / split, root / 'images', root / split, root)
        sources = [next(path for path in options if path.is_dir())]
    else:
        raise ValueError(f'Dataset missing: {data}')

    all_paths = set()
    for source in sources:
        if source.is_dir():
            all_paths.update(path.resolve() for path in source.rglob('*')
                             if path.suffix.lower().lstrip('.') in IMG_FORMATS and path.is_file())
        elif source.suffix.lower() == '.txt' and source.is_file():
            all_paths.update(file_under(source.parent, name.strip()) for name in source.read_text().splitlines() if name.strip())
        elif source.is_file() and source.suffix.lower().lstrip('.') in IMG_FORMATS:
            all_paths.add(source)
        else:
            raise ValueError(f'Invalid image source: {source}')
    if not all_paths:
        raise ValueError(f'No images found for split {split!r} in {data}')
    return data, {str(path.relative_to(root) if root in path.parents else path): path
                  for path in sorted(all_paths)}


def sample_id(name: str, images: dict) -> str:
    if name in images:
        return name
    matches = [key for key in images if name in (Path(key).name, Path(key).stem)]
    if len(matches) != 1:
        raise ValueError(f'Image {name!r} is missing or ambiguous. Use its full image ID.')
    return matches[0]


class AnnotationReader:
    def __init__(self, source, label_format, split, prefix, stack):
        self.source = Path(source).expanduser().resolve() if source else None
        self.label_format = label_format
        self.archive = None
        self.prefix = prefix.strip('/') if prefix else None
        if self.source and self.source.is_file() and self.source.suffix.lower() == '.zip':
            self.archive = stack.enter_context(ZipFile(self.source))
            native_split = 'test-dev' if split == 'test' else split
            self.prefix = self.prefix or f'VisDrone2019-DET-{native_split}/annotations'
        elif self.source and not self.source.is_dir():
            raise ValueError(f'Annotations must be a directory or ZIP: {self.source}')

    def read(self, image, shape):
        name = image.with_suffix('.txt').name
        if self.archive:
            location = f'{self.prefix}/{name}'
            try:
                text = self.archive.read(location).decode('utf-8-sig')
            except KeyError as exc:
                raise ValueError(f'Annotation missing in {self.source}: {location}') from exc
            default_format = 'visdrone'
        else:
            native = image.parent.parent / 'annotations' / name
            normal = Path(img2label_paths([str(image)])[0])
            location = self.source / name if self.source else native if native.is_file() else normal
            if not location.is_file():
                if self.source:
                    raise ValueError(f'Annotation missing: {location}')
                return 'missing', []
            text = location.read_text(encoding='utf-8-sig')
            default_format = 'visdrone' if location == native else 'yolo'
        lines = [(index, row.strip()) for index, row in enumerate(text.splitlines(), start=1) if row.strip()]
        actual = self.label_format
        if actual == 'auto':
            actual = ('visdrone' if ',' in lines[0][1] else 'yolo') if lines else default_format
        h, w = shape
        annotations = []
        for index, line in lines:
            try:
                if actual == 'visdrone':
                    x, y, bw, bh, score, category = map(float, line.split(',')[:6])
                    category = int(category)
                    ignored = score <= 0 or category in (0, 11)
                else:
                    category, cx, cy, nw, nh = map(float, line.split())
                    category = int(category) + 1  # Preserve official VisDrone category IDs in the CSV.
                    bw, bh = nw * w, nh * h
                    x, y = cx * w - bw / 2, cy * h - bh / 2
                    ignored = category in (0, 11)
                if not 0 <= category <= 11 or not all(map(math.isfinite, (x, y, bw, bh))):
                    raise ValueError
            except (ValueError, OverflowError) as exc:
                raise ValueError(f'Invalid {actual} annotation at {location}, line {index}') from exc
            if bw > 0 and bh > 0:
                annotations.append(Annotation(index, category, ignored, (x, y, bw, bh)))
        return actual, annotations


def device_for(name):
    if name == 'auto':
        name = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Device must be auto, cpu or cuda[:index].')
    if device.type == 'cuda' and (not torch.cuda.is_available()
                                  or (device.index is not None and device.index >= torch.cuda.device_count())):
        raise ValueError(f'CUDA device unavailable: {device}')
    return device


def read_bgr(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Failed to read image: {path}')
    return image


def prepare_image(bgr, imgsz, mode, device):
    h, w = bgr.shape[:2]
    stretch = mode == 'stretch'
    image = LetterBox((imgsz, imgsz), auto=False, scaleFill=stretch)(image=bgr)
    if stretch:
        content = (0, 0, imgsz, imgsz)
    else:
        scale = min(imgsz / w, imgsz / h)
        rw, rh = round(w * scale), round(h * scale)
        x0, y0 = (imgsz - rw) // 2, (imgsz - rh) // 2
        content = (x0, y0, x0 + rw, y0 + rh)
    rgb_chw = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb_chw).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255)
    return tensor, Geometry((h, w), image.shape[:2], content)


def load_model(path, layer, device):
    if path.suffix.lower() != '.pt':
        raise ValueError(f'Expected a trusted local RT-DETR .pt checkpoint: {path}')
    model, checkpoint = attempt_load_one_weight(str(path), device=device, fuse=False)
    if not isinstance(model, RTDETRDetectionModel):
        raise ValueError(f'Checkpoint is not an RTDETRDetectionModel: {path}')
    model.eval()
    layer = f'model.{layer}' if layer.isdecimal() else layer
    hook = dict(model.named_modules()).get(layer)
    if hook is None:
        raise ValueError(f'Layer {layer!r} missing in {path}. Use a named_modules() path or model index.')
    train_args = checkpoint.get('train_args') or {}
    info = {'path': str(path), 'yaml': model.yaml.get('yaml_file'), 'layer': layer,
            'stage_modules': [type(block).__name__ for block in getattr(hook, 'blocks', [hook])],
            'using_ema': checkpoint.get('ema') is not None,
            'epoch': (checkpoint.get('epoch', -1) + 1) or None,
            'training_args': {key: train_args.get(key) for key in
                              ('model', 'data', 'epochs', 'imgsz', 'batch', 'optimizer', 'lr0', 'lrf', 'seed', 'resume')}}
    return model, hook, info


def capture_feature(model, layer, tensor):
    captured = []

    def hook(_module, _args, value):
        if not isinstance(value, torch.Tensor) or value.ndim != 4 or value.shape[0] != 1:
            raise ValueError('The hook layer must return one BCHW tensor with batch size one.')
        # Protect the captured feature against in-place layers later in the forward pass.
        captured.append(value.detach().float().clone())

    with torch.inference_mode(), layer.register_forward_hook(hook):
        model(tensor)
    if len(captured) != 1:
        raise ValueError(f'Expected one hook call per forward, got {len(captured)}.')
    return captured[0]


def check_deploy(model, tensor):
    """Test each ODBBlock at its real input using an in-memory copy of that block."""
    blocks = {name: block for name, block in model.named_modules() if isinstance(block, ODBBlock)}
    captured, errors = {}, {}
    deployed = [name for name, block in blocks.items() if block.deploy]

    def record(name, args, output):
        captured[name] = args[0].detach().clone(), output.detach().clone()

    with torch.inference_mode():
        with ExitStack() as stack:
            for name, block in blocks.items():
                if not block.deploy:
                    hook = lambda _module, args, out, name=name: record(name, args, out)
                    stack.enter_context(block.register_forward_hook(hook))
            if len(deployed) < len(blocks):
                model(tensor)
        for name, (inputs, before) in captured.items():
            folded = deepcopy(blocks[name]).eval()
            folded.switch_to_deploy()
            errors[name] = float((folded(inputs) - before).abs().max())
    return {'per_block_max_abs': errors, 'max_abs': max(errors.values(), default=None), 'already_deployed': deployed}


def check_fused_forward(pair, selection, records):
    """Compare the same checkpoint at the paper hook before and after BaseModel.fuse()."""
    model, hook, info = pair.models[1]
    blocks = {name: block for name, block in model.named_modules() if isinstance(block, ODBBlock)}
    if model.is_fused() or any(block.deploy for block in blocks.values()):
        raise ValueError('The forward deployment check needs an unfused ODB checkpoint.')
    fused = deepcopy(model).eval().fuse(verbose=False).eval()
    modules = dict(fused.named_modules())
    if not fused.is_fused() or not all(modules[name].deploy for name in blocks):
        raise ValueError('BaseModel.fuse() did not deploy every ODBBlock.')
    fused_hook = modules[info['layer']]

    samples = []
    error_sum = 0.0
    for view in selection:
        image = view['image']
        tensor, _ = prepare_image(read_bgr(records[image]['path']), pair.config['imgsz'],
                                  pair.config['preprocess'], pair.device)
        before = capture_feature(model, hook, tensor)
        after = capture_feature(fused, fused_hook, tensor)
        if before.shape != after.shape:
            raise ValueError(f'Fusion changed the hook shape on {image}: {before.shape} vs {after.shape}')
        difference = (before - after).abs()
        count = difference.numel()
        max_abs = float(difference.max())
        abs_sum = float(difference.sum(dtype=torch.float64))
        if not math.isfinite(max_abs) or not math.isfinite(abs_sum):
            raise ValueError(f'Nonfinite fusion error on {image}')
        error_sum += abs_sum
        samples.append({'image': image, 'shape': list(before.shape), 'elements': count,
                        'max_abs': max_abs, 'mean_abs': abs_sum / count})

    count = sum(sample['elements'] for sample in samples)
    return {'method': 'FP32 eval hook output before and after BaseModel.fuse(), including ODBBlock.switch_to_deploy().',
            'hook': info['layer'], 'device': str(pair.device), 'elements': count, 'samples': samples,
            'folded_odb_blocks': list(blocks), 'max_abs': max(sample['max_abs'] for sample in samples),
            'mean_abs': error_sum / count}


class ModelPair:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.models = [load_model(existing_file(config[side]), config[f'{side}_layer'], device)
                       for side in ('baseline', 'odb')]
        if any(isinstance(m, ODBBlock) for m in self.models[0][0].modules()):
            raise ValueError('The Baseline checkpoint contains ODBBlock modules.')
        if not any(isinstance(m, ODBBlock) for m in self.models[1][0].modules()):
            raise ValueError('The ODB checkpoint contains no ODBBlock modules.')

    def configure_fusion(self):
        for model, _, info in self.models:
            if self.config['fuse']:
                model.fuse(verbose=False).eval()
            info['fused'] = model.is_fused()
        if self.models[0][2]['fused'] != self.models[1][2]['fused']:
            raise ValueError('Checkpoint deployment states differ. Use two unfused checkpoints or pass --fuse.')

    def extract(self, path, audit=None, *, border_cells=0):
        bgr = read_bgr(path)
        tensor, geometry = prepare_image(bgr, self.config['imgsz'], self.config['preprocess'], self.device)
        responses, shapes = [], []
        for side, (model, hook, _) in zip(('baseline', 'odb'), self.models):
            feature = capture_feature(model, hook, tensor)
            shapes.append(tuple(feature.shape))
            if audit is not None:
                abs_channel = feature.abs().mean(dim=(0, 2, 3)).cpu().numpy()
                audit[side] = {'shape': shapes[-1], 'negative_fraction': float((feature < 0).float().mean()),
                               'channel_abs_mean_p50': float(np.median(abs_channel)),
                               'channel_abs_mean_max': float(abs_channel.max())}
            if self.config['aggregation'] == 'absmean':
                response = feature.abs().mean(dim=1)
            else:
                response = feature.square().mean(dim=1).sqrt()
            response = response[0].cpu().numpy()
            if not np.isfinite(response).all():
                raise ValueError(f'Nonfinite {side} response on {path}')
            responses.append(geometry.restore(response))
        if shapes[0][-2:] != shapes[1][-2:]:
            raise ValueError(f'Hook grids differ: {shapes[0]} vs {shapes[1]}. Choose matched feature levels.')
        valid = feature_interior_mask(geometry, shapes[0][-2:], border_cells) if border_cells else None
        display, clip = shared_display(*responses, self.config['percentiles'], valid=valid)
        return Frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), geometry, tuple(responses), display, clip)


def feature_interior_mask(geometry, shape, border_cells):
    """Keep only original-image pixels whose interpolation uses interior feature cells."""
    if 2 * border_cells >= min(shape):
        raise ValueError(f'A {border_cells}-cell border leaves no usable interior on the {shape} hook grid.')
    interior = np.zeros(shape, dtype=np.float32)
    interior[border_cells:-border_cells, border_cells:-border_cells] = 1.0
    # Use the same interpolation and inverse image transform as the responses.
    return geometry.restore(interior) >= 1.0 - 1e-6


def shared_display(baseline, odb, percentiles, valid=None):
    if valid is None:
        samples = np.concatenate((baseline.ravel(), odb.ravel()))
    else:
        if not valid.any():
            raise ValueError('The rendered feature border mask leaves no usable image pixels.')
        samples = np.concatenate((baseline[valid], odb[valid]))
    lo, hi = map(float, np.percentile(samples, percentiles))
    if hi <= lo:
        lo, hi = float(samples.min()), float(samples.max())
    if hi > lo:
        b, o = (np.clip((raw - lo) / (hi - lo), 0.0, 1.0) for raw in (baseline, odb))
    else:
        b, o = np.zeros_like(baseline), np.zeros_like(odb)
    if valid is not None:
        b[~valid], o[~valid] = np.nan, np.nan
    return (b, o, np.maximum(o - b, 0.0)), (lo, hi)


def raster_box(xywh, shape) -> PixelBox:
    """Rasterize with pixel-center inclusion and half-open xyxy bounds."""
    x, y, w, h = xywh
    height, width = shape
    return tuple(max(0, min(limit, math.ceil(edge - 0.5)))
                 for edge, limit in zip((x, y, x + w, y + h), (width, height, width, height)))


def box_slice(box: PixelBox):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def expanded(xywh, factor):
    x, y, w, h = xywh
    return x - w * (factor - 1) / 2, y - h * (factor - 1) / 2, w * factor, h * factor


def relative_delta(baseline, odb):
    return 100 * (odb - baseline) / abs(baseline) if abs(baseline) > 1e-8 else None


def local_metrics(raw, foreground, bg, foreground_box, background_box, minimum):
    target = float(raw[foreground_box][foreground].mean(dtype=np.float64))
    background = raw[background_box][bg]
    mean = float(background.mean(dtype=np.float64))
    std = float(background.std(dtype=np.float64))
    if min(mean, std) <= minimum:
        return None
    dc = target - mean
    return target, mean, std, dc / mean, abs(dc) / std


def measure_targets(frame, annotations, config):
    shape = frame.geometry.original_hw
    occupied = np.zeros(shape, dtype=bool)
    ignored = np.zeros(shape, dtype=bool)
    boxes = [raster_box(item.xywh, shape) for item in annotations]
    for item, box in zip(annotations, boxes):
        occupied[box_slice(box)] = True
        if item.ignored:
            ignored[box_slice(box)] = True

    b, o, positive = frame.display
    delta = o - b
    scene_bg = ~occupied
    scene = {'scene_background_delta': float(delta[scene_bg].mean()),
             'scene_background_positive': float(positive[scene_bg].mean())} if scene_bg.any() else {}
    floors = [max(1e-12, float(raw.mean(dtype=np.float64)) * 1e-6) for raw in frame.raw]
    rows, skipped = [], Counter()
    for item, box in zip(annotations, boxes):
        if item.ignored or item.xywh[2] * item.xywh[3] >= config['small_area']:
            continue
        foreground_box = box_slice(box)
        background_box = box_slice(raster_box(expanded(item.xywh, config['ring_scale']), shape))
        foreground = ~ignored[foreground_box]
        bg = ~occupied[background_box]  # Mask the central GT, its neighbors, and ignored regions.
        fg_n, bg_n = int(foreground.sum()), int(bg.sum())
        if fg_n == 0 or bg_n < config['min_background']:
            skipped['too_few_pixels'] += 1
            continue
        pair = [local_metrics(raw, foreground, bg, foreground_box, background_box, floor)
                for raw, floor in zip(frame.raw, floors)]
        if any(metrics is None for metrics in pair):
            skipped['degenerate_background'] += 1
            continue

        x0, y0, x1, y1 = box
        row = {'object_id': item.index, 'category_id': item.category, 'class_name': CLASSES[item.category - 1],
               'x': x0, 'y': y0, 'w': x1 - x0, 'h': y1 - y0, 'area_px2': item.xywh[2] * item.xywh[3],
               'foreground_pixels': fg_n, 'background_pixels': bg_n}
        for side, values in zip(('baseline', 'odb'), pair):
            row.update({f'{key}_{side}': value for key, value in zip(
                ('target_mean', 'background_mean', 'background_std', 'lc', 'scr'), values)})
        for metric in ('lc', 'scr'):
            baseline, odb = row[f'{metric}_baseline'], row[f'{metric}_odb']
            row[f'{metric}_delta'] = odb - baseline
            row[f'{metric}_relative_pct'] = relative_delta(baseline, odb)
        row.update(target_delta=float(delta[foreground_box][foreground].mean()),
                   background_delta=float(delta[background_box][bg].mean()),
                   target_positive=float(positive[foreground_box][foreground].mean()),
                   background_positive=float(positive[background_box][bg].mean()))
        rows.append(row)
    return rows, scene, skipped


def object_score(row):
    return (row['lc_delta'] > 0 and row['target_delta'] > 0 and row['background_delta'] < 0,
            row['target_positive'] - row['background_positive'], row['lc_delta'])


def image_score(row):
    background = row.get('scene_background_delta', 0.0)
    return (row['lc_delta'] > 0 and row['target_delta'] > 0 and background < 0,
            row['target_positive'] - row.get('scene_background_positive', row['background_positive']),
            -row['background_positive'], row['lc_delta'])


def suggested_roi(row, shape):
    height, width = shape
    w = min(width, max(112, 5 * row['w'], round(6 * row['h'])))
    h = min(height, max(68, 4 * row['h'], round(w / 1.7)))
    x = max(0, min(width - w, round(row['x'] + (row['w'] - w) / 2)))
    y = max(0, min(height - h, round(row['y'] + (row['h'] - h) / 2)))
    return [x, y, w, h]


def image_record(image_id, path, frame, rows, scene, label_format, annotations):
    h, w = frame.geometry.original_hw
    x0, y0, x1, y1 = frame.geometry.content
    record = {'image': image_id, 'path': str(path), 'height': h, 'width': w,
              'content_left': x0, 'content_top': y0, 'content_width': x1 - x0, 'content_height': y1 - y0,
              'annotation_format': label_format, 'ignored_regions': sum(item.ignored for item in annotations),
              'n_targets': len(rows), 'clip_low': frame.clip[0], 'clip_high': frame.clip[1], **scene}
    if rows:
        record.update({name: float(np.mean([row[name] for row in rows])) for name in METRICS})
        best = max(rows, key=object_score)
        record['suggested_roi_xywh'] = suggested_roi(best, (h, w))
        record['focus_xywh'] = [best[c] for c in ('x', 'y', 'w', 'h')]
        record['focus_object_id'] = best['object_id']
        for metric in ('lc', 'scr'):
            record[f'{metric}_relative_pct'] = relative_delta(record[f'{metric}_baseline'], record[f'{metric}_odb'])
    return record


def summarize(targets):
    summary = []
    for metric in ('lc', 'scr'):
        baseline = np.array([row[f'{metric}_baseline'] for row in targets])
        odb = np.array([row[f'{metric}_odb'] for row in targets])
        delta = odb - baseline
        b_mean, o_mean = float(baseline.mean()), float(odb.mean())
        summary.append({'metric': metric.upper(), 'n_targets': len(targets),
                        'baseline_mean': b_mean, 'odb_mean': o_mean, 'mean_delta': float(delta.mean()),
                        'relative_pct': relative_delta(b_mean, o_mean),
                        'baseline_median': float(np.median(baseline)), 'odb_median': float(np.median(odb)),
                        'median_paired_delta': float(np.median(delta)), 'fraction_improved': float((delta > 0).mean())})
    return summary


def gallery_rows(ranked, size):
    # Keep repeated VisDrone frames from filling the shortlist with one viewpoint.
    first_per_scene, repeats, seen = [], [], set()
    for row in ranked:
        scene = Path(row['image']).stem.split('_')[0]
        (repeats if scene in seen else first_per_scene).append(row)
        seen.add(scene)
    return (first_per_scene + repeats)[:size]


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def select_font(requested):
    if Path(requested).expanduser().is_file():
        font_path = Path(requested).expanduser().resolve()
        font_manager.fontManager.addfont(font_path)
        return font_manager.FontProperties(fname=font_path).get_name()
    fonts = {item.name for item in font_manager.fontManager.ttflist}
    return next(name for name in (requested, 'Times New Roman', 'Liberation Serif', 'DejaVu Serif') if name in fonts)


def draw_view(ax, array, box, is_image, canvas_aspect=None, *, positive_gain=False):
    x0, y0, x1, y1 = box
    if is_image:
        style = {}
    elif positive_gain:
        style = {'cmap': POSITIVE_GAIN_CMAP, 'vmin': 0.0, 'vmax': POSITIVE_GAIN_MAX}
    else:
        style = {'cmap': 'viridis', 'vmin': 0.0, 'vmax': 1.0}
    ax.imshow(array[y0:y1, x0:x1], extent=(x0, x1, y1, y0), aspect='equal', interpolation='nearest', **style)
    if canvas_aspect is not None:
        width, height = x1 - x0, y1 - y0
        pad_x = max(0.0, (canvas_aspect * height - width) / 2)
        pad_y = max(0.0, (width / canvas_aspect - height) / 2)
        ax.set_xlim(x0 - pad_x, x1 + pad_x)
        ax.set_ylim(y1 + pad_y, y0 - pad_y)
    ax.set_axis_off()


def outline(ax, xywh, lw, *, color='#fff9df', dashed=False):
    mark = Rectangle(xywh[:2], *xywh[2:], fill=False, edgecolor=color, linewidth=lw,
                     linestyle=(0, (3, 2)) if dashed else 'solid')
    mark.set_path_effects([patheffects.withStroke(linewidth=lw + 0.8, foreground='#1a2630')])
    ax.add_patch(mark)


def draw_colorbar(fig, slot, *, cmap, upper, ticks, label, inset, extend='neither'):
    parent = fig.add_subplot(slot)
    parent.set_axis_off()
    axes = parent.inset_axes(inset)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(0, upper), cmap=cmap), cax=axes,
                       ticks=ticks, format=FormatStrFormatter('%.2f'), extend=extend)
    bar.ax.tick_params(labelsize=9, length=2, width=0.6, pad=2)
    bar.set_label(label, fontsize=10, labelpad=4)
    bar.outline.set_linewidth(0.55)


def draw_figure(pair, selections, records, font, output, gallery=False, *, border_cells=0):
    """Show a full frame and its ROI on matching 16:9 canvases in the paper figure."""
    n = len(selections)
    canvas_aspect = None if gallery else 16 / 9
    panel_heights = (1.53, 1) if gallery else (1, 1)
    titles = TITLES if gallery else PAPER_TITLES
    columns = (0, 1, 2, 3) if gallery else (0, 1, 2, 4)
    widths = (1, 1, 1, 1, 0.050) if gallery else (1, 1, 1, 0.27, 1, 0.20)
    settings = {'font.family': [font, 'DejaVu Serif'], 'pdf.fonttype': 42,
                'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                'text.color': '#17232d', 'axes.labelcolor': '#17232d', 'ytick.color': '#17232d'}
    display_rows = []
    with matplotlib.rc_context(settings):
        fig = plt.figure(figsize=(11.7, 3.45 * n + 0.36))
        try:
            grid = fig.add_gridspec(n, len(widths), width_ratios=widths, left=0.043, right=0.951 if gallery else 0.977,
                                   bottom=0.035 / max(1, n / 2), top=1 - 0.12 / (n + 0.8), hspace=0.18, wspace=0.075)
            captions = []
            for i, entry in enumerate(selections):
                record = records[entry['image']]
                full = (0, 0, record['width'], record['height'])
                roi = raster_box(entry['roi_xywh'], (record['height'], record['width']))
                focus = entry.get('focus_xywh')
                frame = pair.extract(Path(record['path']), border_cells=border_cells)
                if frame.geometry.original_hw != (record['height'], record['width']):
                    raise ValueError(f'Image dimensions changed since analysis: {entry["image"]}')
                if not gallery:
                    gain = frame.display[2]
                    valid = np.isfinite(gain)
                    valid_count = int(valid.sum())
                    if border_cells:
                        columns_valid = np.flatnonzero(valid.any(axis=0))
                        rows_valid = np.flatnonzero(valid.any(axis=1))
                        x0, x1 = int(columns_valid[0]), int(columns_valid[-1]) + 1
                        y0, y1 = int(rows_valid[0]), int(rows_valid[-1]) + 1
                        if inside_roi(entry['roi_xywh'], (x0, y0, x1 - x0, y1 - y0)):
                            full = (x0, y0, x1, y1)  # Crop every view in the same original-pixel coordinates.
                    display_rows.append({'normalization_bounds': list(frame.clip), 'valid_pixels': valid_count,
                                         'full_view_xyxy': list(full),
                                         'max_positive_gain': float(np.nanmax(gain)),
                                         'fraction_gain_above_cap': float((gain > POSITIVE_GAIN_MAX).sum() / valid_count)})
                for col, (slot, array) in enumerate(zip(columns, (frame.rgb, *frame.display))):
                    panel = grid[i, slot].subgridspec(2, 1, height_ratios=panel_heights, hspace=0.065)
                    main, zoom = fig.add_subplot(panel[0]), fig.add_subplot(panel[1])
                    positive_gain = col == 3 and not gallery
                    draw_view(main, array, full, col == 0, canvas_aspect, positive_gain=positive_gain)
                    draw_view(zoom, array, roi, col == 0, canvas_aspect, positive_gain=positive_gain)
                    outline(main, entry['roi_xywh'], 0.95, color='#fff9df' if gallery else 'white', dashed=not gallery)
                    if focus:
                        outline(zoom, focus, 0.75, color='#fff9df' if gallery else '#40e8ef')
                    if i == 0:
                        main.set_title(titles[col], fontsize=11.5, pad=7, fontweight='semibold')
                    if col == 0:
                        caption = f'{record["rank"]}. {Path(record["image"]).stem}' if gallery else f'({chr(97 + i)})'
                        captions.append((zoom if gallery else main, caption))

            draw_colorbar(fig, grid[:, -1 if gallery else 3], cmap='viridis', upper=1,
                          ticks=(0, 0.25, 0.5, 0.75, 1), label='Normalized response',
                          inset=(0.05, 0.33, 0.58, 0.34) if gallery else (0.06, 0.13, 0.23, 0.74))
            if not gallery:
                clipped = any(row['max_positive_gain'] > POSITIVE_GAIN_MAX for row in display_rows)
                draw_colorbar(fig, grid[:, -1], cmap=POSITIVE_GAIN_CMAP, upper=POSITIVE_GAIN_MAX,
                              ticks=np.linspace(0.0, POSITIVE_GAIN_MAX, 6), label='Positive gain',
                              inset=(0.06, 0.13, 0.23, 0.74), extend='max' if clipped else 'neither')
            fig.canvas.draw()
            for ax, caption in captions:
                pos = ax.get_position()
                if gallery:
                    fig.text(0.043, pos.y0 - 0.014 / n, caption, fontsize=9, va='top')
                else:
                    fig.text(0.014, pos.y1 - 0.003, caption, fontsize=11.5, fontweight='semibold', va='top')
            fig.savefig(output.with_suffix('.png'), dpi=135 if gallery else 300)
            if not gallery:
                fig.savefig(output.with_suffix('.pdf'), dpi=300)
        finally:
            plt.close(fig)
    return display_rows


def inside_roi(box, roi):
    x, y, w, h = roi
    bx, by, bw, bh = box
    return x <= bx and y <= by and bx + bw <= x + w and by + bh <= y + h


def resolve_selection(entries, records):
    if not isinstance(entries, list):
        raise ValueError('Selection must be a JSON array of image objects.')
    selection = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('image'), str):
            raise ValueError('Each selection must be an object with an image ID.')
        key = sample_id(entry['image'], records)
        record = records[key]
        roi = entry.get('roi_xywh', record.get('suggested_roi_xywh'))
        if not isinstance(roi, list) or len(roi) != 4 or any(type(value) is not int for value in roi):
            raise ValueError(f'Provide roi_xywh as four original-pixel integers for {key}.')
        x, y, w, h = roi
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > record['width'] or y + h > record['height']:
            raise ValueError(f'ROI lies outside the original image {key}: {roi}')
        focus = record.get('focus_xywh')
        selection.append({'image': key, 'roi_xywh': roi, 'object_id': entry.get('object_id'),
                          'focus_xywh': focus if focus and inside_roi(focus, roi) else None})
    return selection


def choose_focus(selection, target_csv):
    """Place a real paired GT inside each custom crop, or honor the requested GT ID."""
    by_image = {view['image']: [] for view in selection}
    with target_csv.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['image'] in by_image:
                by_image[row['image']].append(row)
    for view in selection:
        candidates = []
        for row in by_image[view['image']]:
            box = [int(row[c]) for c in ('x', 'y', 'w', 'h')]
            if inside_roi(box, view['roi_xywh']):
                fields = ('lc_delta', 'target_delta', 'background_delta', 'target_positive', 'background_positive')
                candidates.append((int(row['object_id']), box, object_score({f: float(row[f]) for f in fields})))
        if view['object_id'] is not None:
            candidates = [candidate for candidate in candidates if candidate[0] == view['object_id']]
            if not candidates:
                raise ValueError(f'Object {view["object_id"]} is not a paired target inside the ROI for {view["image"]}.')
        if candidates:
            view['object_id'], view['focus_xywh'], _ = max(candidates, key=lambda candidate: candidate[2])


def analyze(args):
    data, images = dataset_images(args.data, args.split)
    if args.sample:
        images = {key: images[key] for key in dict.fromkeys(sample_id(name, images) for name in args.sample)}
    if args.limit:
        images = dict(list(images.items())[:args.limit])
    output = args.output.expanduser().resolve()
    device = device_for(args.device)
    font = select_font(args.font)
    config = {key: getattr(args, key) for key in ('imgsz', 'preprocess', 'fuse', 'aggregation', 'percentiles',
                                                 'small_area', 'ring_scale', 'min_background')}
    config.update(baseline=str(existing_file(args.baseline)), odb=str(existing_file(args.odb)),
                  baseline_layer=args.baseline_layer or args.layer, odb_layer=args.odb_layer or args.layer)
    hashes = {side: fingerprint(Path(config[side])) for side in ('baseline', 'odb')}
    pair = ModelPair(config, device)
    first_image = next(iter(images.values()))
    deploy = None
    if args.check_deploy:
        tensor, _ = prepare_image(read_bgr(first_image), args.imgsz, args.preprocess, device)
        deploy = {'image': next(iter(images)), **check_deploy(pair.models[1][0], tensor)}
    pair.configure_fusion()
    for (_, _, info), digest in zip(pair.models, hashes.values()):
        info['sha256'] = digest
    print(f'FP32 eval on {device} with fuse={pair.models[0][2]["fused"]}, {args.imgsz} px {args.preprocess}, '
          f'RGB/255, aggregation={args.aggregation}.')
    for _, _, info in pair.models:
        print(f'{info["path"]}  {info["layer"]}  {" + ".join(info["stage_modules"])}')
    print(f'Per-image shared percentiles {args.percentiles[0]:g}/{args.percentiles[1]:g} from both aligned maps. '
          'All heatmaps use [0, 1]. PositiveDiff = max(0, OdbNorm - BaselineNorm).')
    print('Metrics use unclipped aligned maps. LC=(target_mean-bg_mean)/bg_mean. '
          'SCR=abs(target_mean-bg_mean)/bg_std.')
    print(f'Font {font}. Analyzing {len(images)} images.')

    records, targets, skipped, audit = {}, [], Counter(), {}
    with ExitStack() as stack:
        annotations = AnnotationReader(args.annotations, args.annotation_format, args.split, args.annotation_prefix, stack)
        for index, (key, path) in enumerate(images.items(), start=1):
            frame = pair.extract(path, audit if index == 1 else None)
            actual, boxes = annotations.read(path, frame.geometry.original_hw)
            rows, scene, skip = measure_targets(frame, boxes, config)
            records[key] = image_record(key, path, frame, rows, scene, actual, boxes)
            targets.extend({'image': key, **row} for row in rows)
            skipped.update(skip)
            if index == 1 or index % 50 == 0 or index == len(images):
                print(f'[{index}/{len(images)}] {len(targets)} paired small targets', flush=True)

    if not targets:
        raise ValueError('No paired small targets with usable background. Verify annotation paths and mask settings.')
    ranked = sorted((row for row in records.values() if row['n_targets']), key=image_score, reverse=True)
    for rank, row in enumerate(ranked, start=1):
        row['rank'] = rank
    gallery = gallery_rows(ranked, args.gallery_size)
    selections = [{'image': row['image'], 'roi_xywh': row['suggested_roi_xywh']} for row in gallery]
    suggested = [{'image': row['image'], 'roi_xywh': row['suggested_roi_xywh'], 'object_id': row['focus_object_id']}
                 for row in gallery_rows(ranked, 2)]
    summary = summarize(targets)
    coverage = dict(Counter(row['annotation_format'] for row in records.values()))
    if coverage.get('yolo') or coverage.get('missing'):
        print('Annotation coverage includes YOLO/missing labels. Pass native annotations to include dropped ignore regions.')
    report = {
        'config': config, 'data': str(data), 'split': args.split, 'device': str(device), 'torch_version': str(torch.__version__),
        'font': font, 'models': [info for _, _, info in pair.models],
        'annotations': {'source': str(annotations.source) if annotations.source else None,
                        'zip_prefix': annotations.prefix, 'images_by_format': coverage,
                        'ignored_regions': sum(row['ignored_regions'] for row in records.values())},
        'n_images': len(images), 'n_images_with_targets': len(ranked), 'n_paired_targets': len(targets),
        'skipped_small_targets': dict(skipped), 'summary': summary,
        'feature_audit': {'image': next(iter(images)), **audit}, 'deploy_check': deploy,
        'measurement': {
            'geometry': 'BGR->RGB FP32/255. Bilinear feature->input canvas, crop padding, bilinear->original size.',
            'display': 'Pooled equal-pixel per-image quantiles of both aligned responses; clip both maps to [0,1]. '
                       'If percentiles coincide, use the pooled min/max (constant paired maps display as zero).',
            'positive_diff': 'max(0, Norm(ODB) - Norm(Baseline)); same colorbar as both responses.',
            'lc': '(target mean - background mean) / background mean, signed Weber contrast.',
            'scr': 'abs(target mean - background mean) / background population standard deviation, linear.',
            'relative_pct': '100*(odb-baseline)/abs(baseline), null if abs(baseline) <= 1e-8.',
            'summary': 'Paired per-target means and medians on unclipped responses. Relative pct uses the paired means.',
            'masks': 'GT area < small_area in original pixels. Pixel-center rasterization; foreground excludes ignores. '
                     'Background is the clipped ring_scale box minus all GT and ignore regions. '
                     'Pairs are omitted for insufficient pixels or a denominator <= max(1e-12,1e-6*map_mean).',
            'ranking': 'Prioritize positive mean LC and target changes with scene background suppression. Break ties by '
                       'target PositiveDiff minus unoccupied scene PositiveDiff, lower ring PositiveDiff, and LC change. '
                       'The gallery takes distinct filename sequence prefixes first. Ranking is descriptive.',
            'references': {'visdrone': 'https://github.com/VisDrone/VisDrone2018-DET-toolkit',
                           'scr': 'https://www.mdpi.com/2072-4292/12/9/1520'}},
        'gallery': selections, 'suggested_selection': suggested, 'images': records,
    }

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.odb_analysis_', dir=output) as folder:
        stage = Path(folder)
        draw_figure(pair, resolve_selection(selections, records), records, font, stage / 'gallery', gallery=True)
        for side in hashes:
            if fingerprint(Path(config[side])) != hashes[side]:
                raise ValueError(f'{side} checkpoint changed while analyzing. Use a stable checkpoint.')
        write_csv(stage / 'targets.csv', targets)
        write_csv(stage / 'images.csv', ranked + [row for row in records.values() if not row['n_targets']])
        write_csv(stage / 'summary.csv', summary)
        write_json(stage / 'suggested_selection.json', suggested)
        write_json(stage / 'report.json', report)
        for name in ('targets.csv', 'images.csv', 'summary.csv', 'gallery.png', 'suggested_selection.json', 'report.json'):
            (stage / name).replace(output / name)
    for row in summary:
        relative = row['relative_pct']
        pct = f'{relative:+.2f}%' if relative is not None else 'undefined'
        print(f'{row["metric"]} {row["baseline_mean"]:.5f} -> {row["odb_mean"]:.5f} ({pct})')
    if deploy:
        print(f'ODB switch_to_deploy max absolute error {deploy["max_abs"]}')
    print(f'Saved analysis to {output}')


def render(args):
    report_path = existing_file(args.report)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    entries = (json.loads(existing_file(args.selection).read_text(encoding='utf-8'))
               if args.selection else report['suggested_selection'])
    if isinstance(entries, dict) and 'rows' in entries:
        entries = entries['rows']
    chosen = resolve_selection(entries, report['images'])
    if len(chosen) != 2 or chosen[0]['image'] == chosen[1]['image']:
        raise ValueError('Figure 3 requires two distinct analyzed images.')
    choose_focus(chosen, report_path.parent / 'targets.csv')
    output = args.output.expanduser().resolve() if args.output else report_path.parent
    font = select_font(args.font or report['font'])
    config = report['config']
    for model in report['models']:
        if fingerprint(existing_file(model['path'])) != model['sha256']:
            raise ValueError(f'Checkpoint changed since analysis: {model["path"]}')
    pair = ModelPair(config, device_for(args.device))
    deploy = check_fused_forward(pair, chosen, report['images']) if args.check_deploy else None
    pair.configure_fusion()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.odb_figure_', dir=output) as folder:
        stage = Path(folder)
        display_rows = draw_figure(pair, chosen, report['images'], font, stage / 'figure3',
                                   border_cells=args.border_cells)
        write_json(stage / 'figure3_selection.json',
                   {'font': font, 'device': str(pair.device), 'report': str(report_path),
                    'rendering': {'masked_border_feature_cells': args.border_cells,
                                  'normalization_percentiles': config['percentiles'],
                                  'response_range': [0.0, 1.0], 'response_colormap': 'viridis',
                                  'positive_gain_range': [0.0, POSITIVE_GAIN_MAX],
                                  'positive_gain_colormap': POSITIVE_GAIN_CMAP},
                    'rows': [{**view, 'display': display} for view, display in zip(chosen, display_rows)]})
        for name in ('figure3.png', 'figure3.pdf', 'figure3_selection.json'):
            (stage / name).replace(output / name)
    if deploy is not None:
        report['deploy_check'] = {**(report.get('deploy_check') or {}), 'fuse_false_vs_true': deploy}
        with TemporaryDirectory(prefix='.odb_deploy_', dir=report_path.parent) as folder:
            stage = Path(folder) / report_path.name
            write_json(stage, report)
            stage.replace(report_path)
        print(f'ODB {deploy["hook"]} fuse=False vs fuse=True max abs {deploy["max_abs"]:.6g}, '
              f'mean abs {deploy["mean_abs"]:.6g}')
    print(f'Paper render masks {args.border_cells} outer feature cells. Positive gain uses [0.00, {POSITIVE_GAIN_MAX:.2f}].')
    print(f'Rendered Figure 3 in {font} at {output}')


def parse_args():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = cli.add_subparsers(dest='command', required=True)
    scan = commands.add_parser('analyze', help='Measure paired small targets and export a ranked gallery.')
    scan.add_argument('--baseline', required=True, type=Path, help='Trusted local BasicBlock checkpoint.')
    scan.add_argument('--odb', required=True, type=Path, help='Trusted local ODB-Block checkpoint.')
    scan.add_argument('--data', required=True, type=Path, help='Dataset YAML, VisDrone split root or image directory.')
    scan.add_argument('--output', required=True, type=Path)
    scan.add_argument('--split', default='val')
    scan.add_argument('--annotations', type=Path, help='Annotation directory or raw VisDrone ZIP. Auto-detect siblings when omitted.')
    scan.add_argument('--annotation-format', choices=('auto', 'visdrone', 'yolo'), default='auto')
    scan.add_argument('--annotation-prefix', help='Annotation path within ZIP, e.g. VisDrone2019-DET-val/annotations.')
    scan.add_argument('--layer', default='model.5', help='Named module path or top-level layer index, default model.5 (P3/8).')
    scan.add_argument('--baseline-layer', help='Override the Baseline hook path.')
    scan.add_argument('--odb-layer', help='Override the ODB hook path.')
    scan.add_argument('--sample', action='append', help='Restrict to an image ID or filename. Repeat for multiple images.')
    scan.add_argument('--limit', type=int, help='Analyze only the first N selected images.')
    scan.add_argument('--imgsz', type=int, default=640)
    scan.add_argument('--preprocess', choices=('stretch', 'letterbox'), default='stretch')
    scan.add_argument('--aggregation', choices=('absmean', 'rms'), default='absmean')
    scan.add_argument('--percentiles', type=float, nargs=2, metavar=('LOW', 'HIGH'), default=(1, 99))
    scan.add_argument('--small-area', type=float, default=32 ** 2, help='Strict upper limit on GT area in original px².')
    scan.add_argument('--ring-scale', type=float, default=2.0)
    scan.add_argument('--min-background', type=int, default=16)
    scan.add_argument('--gallery-size', type=int, default=8)
    scan.add_argument('--fuse', action='store_true', help='Fuse both models in memory before measuring.')
    scan.add_argument('--check-deploy', action='store_true', help='Measure ODBBlock folding error on the first image.')
    scan.add_argument('--font', default='Times New Roman', help='Serif family name or font file; falls back if unavailable.')
    scan.add_argument('--device', default='auto', help='auto, cpu or cuda[:index].')
    paper = commands.add_parser('render', help='Export a two-row Figure 3 at 300 DPI and as a one-page PDF.')
    paper.add_argument('--report', type=Path, required=True)
    paper.add_argument('--selection', type=Path, help='JSON array of two image/roi_xywh objects.')
    paper.add_argument('--output', type=Path, help='Output directory. Defaults to the report directory.')
    paper.add_argument('--device', default='auto')
    paper.add_argument('--font', help='Serif family name or font file. Defaults to the analysis font.')
    paper.add_argument('--border-cells', type=int, choices=(0, 1, 2), default=2,
                       help='Outer hook-grid cells to mask on each edge for the paper rendering only.')
    paper.add_argument('--check-deploy', action='store_true',
                       help='Compare unfused and fused ODB hook features on the paper images and update the report.')
    args = cli.parse_args()
    if args.command == 'analyze':
        lo, hi = args.percentiles
        if not (args.imgsz > 0 and args.imgsz % 32 == 0 and 0 <= lo < hi <= 100
                and math.isfinite(args.small_area) and args.small_area > 0
                and math.isfinite(args.ring_scale) and args.ring_scale > 1
                and args.min_background >= 2 and args.gallery_size > 0 and (args.limit is None or args.limit > 0)):
            cli.error('Invalid size, percentiles, ring scale, minimum background pixels, gallery size or image limit.')
    return args, cli


if __name__ == '__main__':
    arguments, parser = parse_args()
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        (analyze if arguments.command == 'analyze' else render)(arguments)
    except (ValueError, OSError) as error:
        parser.exit(2, f'error: {error}\n')
