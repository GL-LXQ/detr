"""Reproduce Sections 4.3.4 and 4.4 with the local joint and baseline best.pt files.

Run .venv/bin/python verify_odb_paper.py [accuracy | folding | features | all]
from the project root. No training, checkpoint edits, or automatic backend fusion.
"""
import argparse
import json
import os
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from unittest.mock import patch

os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2
import numpy as np
import torch
import analyze_odb_features as af
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.tasks import attempt_load_one_weight
from visdrone_ablation import P0, ROOT, check_layout, require

DATA = ROOT / 'dataset/data.yaml'
OUT = ROOT / 'runs/analysis/odb_detr_final'
DEVICE = torch.device('cuda:0')
PATHS = {k: ROOT/'runs/train'/P0[k]/'weights/best.pt' for k in ('baseline', 'joint', 'odb', 'su')}
BLOCKS = ['model.5.blocks.1', 'model.6.blocks.1', 'model.7.blocks.1',
          'model.13', 'model.18', 'model.21', 'model.24']
LAYERS = {'backbone_p3': 5, 'neck_p3': 19}


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    require(not torch.is_autocast_enabled() and not torch.backends.cudnn.allow_tf32
            and not torch.backends.cuda.matmul.allow_tf32, 'Need strict FP32')
    require(len(af.dataset_images(DATA, 'val')[1]) == 548, 'Wrong dataset')


def metadata(keys, bs):
    return dict(device=torch.cuda.get_device_name(DEVICE), torch=str(torch.__version__),
                cuda=torch.version.cuda, dtype='FP32', tf32=False, amp=False, eval=True,
                split='val', imgsz=640, batch=bs, data=str(DATA), preprocess='stretch RGB/255',
                weights={k: dict(path=str(PATHS[k]), sha256=af.fingerprint(PATHS[k])) for k in keys})


def save(name, content):
    (OUT/name).write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def verify_model(model, folded):
    require(model.is_fused() == folded and not any(m.training for m in model.modules()), 'Wrong eval/fuse state')
    require(all(t.dtype == torch.float32 and t.device == DEVICE for t in model.parameters()), 'FP32 GPU required')
    require(all(t.dtype == torch.float32 for t in model.buffers() if t.is_floating_point()), 'Buffer dtype')


def load(key):
    model, ckpt = attempt_load_one_weight(str(PATHS[key]), device=DEVICE, fuse=False)
    model.float().eval()
    check_layout(model, key)
    verify_model(model, False)
    require(model.yaml['nc'] == 10, 'Wrong class count')
    return model, ckpt['train_args']


def joint_pair():
    original, _ = load('joint')
    folded = deepcopy(original).fuse(verbose=False).eval()
    verify_model(folded, True)
    verify_model(original, False)
    require([sum(p.numel() for p in m.parameters()) for m in (original, folded)] ==
            [14094776, 13884664], 'Unexpected parameter counts')
    return original, folded


def accuracy():
    result = metadata(['joint'], 4)
    model, _ = load('joint')
    for state in ('before', 'after'):
        folded = state == 'after'
        if folded:
            model.fuse(verbose=False).eval()
        verify_model(model, folded)
        args = dict(data=str(DATA), split='val', task='detect', mode='val', imgsz=640,
                    device='0', batch=4, workers=4, half=False, augment=False, plots=False,
                    save_json=False, save_txt=False, verbose=False, max_det=300, rect=False)
        validator = RTDETRValidator(args=args, save_dir=OUT/'val'/state)
        # The unmodified backend otherwise invokes fuse() implicitly. Fail on any such attempt.
        with patch('ultralytics.engine.validator.AutoBackend', partial(AutoBackend, fuse=False)), \
                patch.object(model, 'fuse', side_effect=AssertionError('Unexpected auto-fusion')):
            scores = validator(model=model)
        verify_model(model, folded)
        require(validator.seen == 548 and validator.nc == 10, 'Incomplete validation')
        row = dict(fused=folded, seen=validator.seen, instances=int(validator.nt_per_class.sum()),
                   params=sum(p.numel() for p in model.parameters()),
                   map50_pct=100*float(scores['metrics/mAP50(B)']),
                   map5095_pct=100*float(scores['metrics/mAP50-95(B)']))
        print(state, row, flush=True)
        row['class_ap_pct'] = (validator.metrics.box.all_ap * 100).tolist()
        result[state] = row
        save('accuracy.json', result)
    result['after_minus_before_pp'] = {m: result['after'][m] - result['before'][m]
                                       for m in ('map50_pct', 'map5095_pct')}
    save('accuracy.json', result)


def store_tensor(cache, name, module, args, output):
    require(output.dtype == torch.float32, 'Non-FP32 feature')
    cache[name] = output.detach().clone()


def compare_block(cache, name, standalone, module, args, output):
    # Original timing graph is untouched. A deployed copy sees the very same argument objects.
    other = standalone(*args)
    require(other.dtype == output.dtype == torch.float32, 'Non-FP32 block')
    cache[name] = (output - other).abs().amax()


@torch.inference_mode()
def folding():
    result = metadata(['joint'], 1)
    before, after = joint_pair()
    _, images = af.dataset_images(DATA, 'val')
    stats, per_image, isolated = {}, [], {}
    feats = [{}, {}]
    changed_images = set_changes = moved = replaced = 0
    with ExitStack() as stack:
        for name in BLOCKS:
            orig = before.get_submodule(name)
            standalone = deepcopy(orig).switch_to_deploy().eval()
            require(not orig.deploy and standalone.deploy and after.get_submodule(name).deploy, 'Block state')
            stack.enter_context(orig.register_forward_hook(partial(compare_block, isolated, name, standalone)))
        for cache, model in zip(feats, [before, after]):
            for name, idx in LAYERS.items():
                stack.enter_context(model.model[idx].register_forward_hook(partial(store_tensor, cache, name)))
            stack.enter_context(model.model[-1].enc_score_head.register_forward_hook(
                partial(store_tensor, cache, 'encoder')))
        for i, (key, path) in enumerate(images.items(), 1):
            x, _ = af.prepare_image(af.read_bgr(path), 640, 'stretch', DEVICE)
            isolated.clear()
            for cache in feats:
                cache.clear()
            outputs = [before(x), after(x)]
            pred0, pred1 = (output[0][0] for output in outputs)
            require(pred0.shape == pred1.shape == (300, 14) and pred0.dtype == pred1.dtype == torch.float32, 'Decoder')
            require(len(isolated) == 7, 'Missing block hook')
            row = dict(image=key, **{name: float(v) for name, v in isolated.items()})

            def record(name, left, right):
                diff = (left - right).abs()
                peak = float(diff.max())
                total = float(diff.sum(dtype=torch.float64))
                state = stats.setdefault(name, dict(elements=0, absolute_sum=0., max_abs=-1.))
                state['elements'] += diff.numel()
                state['absolute_sum'] += total
                if peak > state['max_abs']:
                    state.update(max_abs=peak, peak_image=key)
                row[name+'_mae'], row[name+'_max'] = total/diff.numel(), peak

            for name in LAYERS:
                record(name, feats[0][name], feats[1][name])
            # The primary comparison preserves raw decoder row order, before any postprocessing.
            record('boxes', pred0[:, :4], pred1[:, :4])
            record('scores', pred0[:, 4:], pred1[:, 4:])
            # Audit order changes using exactly the same top-k operation on encoder logits as the head.
            ids = []
            for cache, output in zip(feats, outputs):
                indices = torch.topk(cache['encoder'].max(-1).values, 300, dim=1).indices[0]
                require(torch.equal(cache['encoder'][0, indices], output[1][3][0]), 'Unexpected query order')
                ids.append(indices.cpu().numpy())
            ids0, ids1 = ids
            common, a, b = np.intersect1d(ids0, ids1, assume_unique=True, return_indices=True)
            row['changed_slots'] = int((ids0 != ids1).sum())
            row['replaced_queries'] = int(300-len(common))
            moved += row['changed_slots']
            replaced += row['replaced_queries']
            changed_images += int(row['changed_slots'] > 0)
            set_changes += int(row['replaced_queries'] > 0)
            record('boxes_by_encoder_id', pred0[a, :4], pred1[b, :4])
            record('scores_by_encoder_id', pred0[a, 4:], pred1[b, 4:])
            per_image.append(row)
            if i % 100 == 0:
                print('Folding', i, 'of', len(images), flush=True)
    for state in stats.values():
        state['mae'] = state.pop('absolute_sum') / state['elements']
    result.update(seen=len(per_image), layers=LAYERS, blocks={
        name: dict(max_abs=max(r[name] for r in per_image),
                   peak_image=max(per_image, key=lambda r: r[name])['image'] if any(r[name] for r in per_image) else None)
        for name in BLOCKS}, network=stats, decoder=dict(
            format='300 normalized cx,cy,w,h and 10 sigmoid scores per image; direct order and matched encoder IDs',
            total_slots=len(images)*300, changed_slots=moved, images_with_changed_slots=changed_images,
            replaced_queries=replaced, images_with_changed_set=set_changes))
    save('folding.json', result)
    af.write_csv(OUT/'folding_per_image.csv', per_image)
    print(json.dumps(result, indent=2), flush=True)


def extract_maps(models, path):
    bgr = af.read_bgr(path)
    x, geom = af.prepare_image(bgr, 640, 'stretch', DEVICE)
    maps = {}
    for key, model in models.items():
        cache = {}
        with ExitStack() as hooks:
            for name, idx in LAYERS.items():
                hooks.enter_context(model.model[idx].register_forward_hook(partial(store_tensor, cache, name)))
            model(x)
        for name in LAYERS:
            require(cache[name].shape[-2:] == (80, 80), 'Unexpected P3 shape')
            response = cache[name].abs().mean(1)[0].cpu().numpy()
            require(np.isfinite(response).all(), 'Nonfinite feature')
            maps[name, key] = geom.restore(response)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), geom, maps


def matched_targets(key, annotations, geom, maps, skips):
    """Share GT masks across every model and stage. Same local metric functions as the original figure."""
    shape = geom.original_hw
    ignored = np.zeros(shape, bool)
    occupied = np.zeros(shape, bool)
    boxes = [af.raster_box(a.xywh, shape) for a in annotations]
    for a, box in zip(annotations, boxes):
        occupied[af.box_slice(box)] = True
        if a.ignored:
            ignored[af.box_slice(box)] = True
    floors = {k: max(1e-12, v.mean(dtype=np.float64)*1e-6) for k, v in maps.items()}
    for a, box in zip(annotations, boxes):
        if a.ignored or a.xywh[2]*a.xywh[3] >= 1024:
            continue
        fg_box = af.box_slice(box)
        bg_box = af.box_slice(af.raster_box(af.expanded(a.xywh, 2), shape))
        fg, bg = ~ignored[fg_box], ~occupied[bg_box]
        nf, nb = int(fg.sum()), int(bg.sum())
        if not nf or nb < 16:
            skips['too_few_pixels'] += 1
            continue
        x, y, x1, y1 = box
        row = dict(image=key, object_id=a.index, category=a.category, class_name=af.CLASSES[a.category-1],
                   x=x, y=y, w=x1-x, h=y1-y, foreground_pixels=nf, background_pixels=nb)
        for (layer, model_name), raw in maps.items():
            values = af.local_metrics(raw, fg, bg, fg_box, bg_box, floors[layer, model_name])
            require(values is not None, f'Undefined contrast {key} GT {a.index} at {layer} {model_name}')
            for metric, value in zip(('lc', 'scr'), values[3:]):
                row[f'{layer}_{metric}_{model_name}'] = value
        yield row


def summary(rows, reference, candidate):
    measures = []
    for layer, idx in LAYERS.items():
        for metric in ('lc', 'scr'):
            a, b = [np.array([r[f'{layer}_{metric}_{k}'] for r in rows]) for k in (reference, candidate)]
            left, right = float(np.median(a)), float(np.median(b))
            measures.append(dict(stage=layer, layer=f'model.{idx}', metric=metric.upper(),
                                 n_targets=len(rows), reference=reference, candidate=candidate,
                                 reference_median=left, candidate_median=right,
                                 median_change_pct=100*(right/left-1), improved=int((b > a).sum()),
                                 improved_pct=100*float((b > a).mean())))
    return measures


@torch.inference_mode()
def features():
    result = metadata(PATHS, 1)
    models, skips, targets = {}, Counter(), []
    fields = ('data', 'epochs', 'imgsz', 'batch', 'optimizer', 'lr0', 'lrf', 'seed', 'weight_decay',
              'mosaic', 'warmup_epochs', 'fliplr', 'amp', 'split', 'resume')
    for k in PATHS:
        models[k], args = load(k)
        settings = {field: args[field] for field in fields}
        require(settings == result.setdefault('settings', settings), 'Mismatched training settings')
    _, images = af.dataset_images(DATA, 'val')
    with ExitStack() as stack:
        reader = af.AnnotationReader(ROOT/'dataset/visdrone2019.zip', 'visdrone', 'val', None, stack)
        for i, (key, path) in enumerate(images.items(), 1):
            _, geom, maps = extract_maps(models, path)
            _, annotations = reader.read(path, geom.original_hw)
            targets.extend(matched_targets(key, annotations, geom, maps, skips))
            del maps
            if i == 1 or i % 100 == 0 or i == len(images):
                print('Features', i, len(targets), skips, flush=True)
    require(len(targets) == len({(r['image'], r['object_id']) for r in targets}) == 26353, 'GT mismatch')
    main = summary(targets, 'baseline', 'joint')
    controls = [r for a, b in [('baseline','odb'), ('baseline','su'), ('odb','joint'), ('su','joint')]
                for r in summary(targets, a, b)]
    af.write_csv(OUT/'targets.csv', targets)
    af.write_csv(OUT/'summary.csv', main)
    af.write_csv(OUT/'controls.csv', controls)
    result.update(seen=len(images), images_with_targets=len({r['image'] for r in targets}),
                  skipped=dict(skips), targets=len(targets), summary=main, controls=controls,
                  fused=False, layers=LAYERS, annotations=str(reader.source), prefix=reader.prefix,
                  aggregation='Channel mean of absolute response, bilinear to 640x640 then original pixels',
                  masks='area < 1024; use GT excluding ignores and 2x ring excluding all GT and ignores; min bg 16',
                  LC='(target-bg)/bg', SCR='abs(target-bg)/std(bg) linear, population standard deviation',
                  changes='100*(candidate median/reference median - 1); improvement uses strict per-target >')
    save('features.json', result)
    print(json.dumps(main, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = dict(accuracy=accuracy, folding=folding, features=features)
    parser.add_argument('step', choices=[*jobs, 'all'], nargs='?', default='all')
    step = parser.parse_args().step
    setup()
    for name, job in jobs.items():
        if step in ('all', name):
            job()
