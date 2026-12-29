"""Report parameters and project THOP GFLOPs for VisDrone architectures, without training."""
from pathlib import Path

import torch
import yaml

from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parent
CFG = ROOT / "ultralytics/cfg/models/rt-detr-2026"
OUT = ROOT / "runs/visdrone_ablation"
P0 = dict(baseline="rtdetr-r18", odb="rtdetr-r18_odb_p3_p4_p5",
          su="rtdetr-r18_sufusion", joint="rtdetr-r18_odb_p3_p4_p5_sufusion")
ODB = ("no_ba", "no_od", "post_bn", "p2_p5")
SU = ("no_peak", "unsigned", "no_anchor", "fpn_only")
P1 = ODB + SU
ALL = (*P0, *P1)
LABELS = dict(zip(ALL, [
    "Baseline (RT-DETR-R18)", "ODB-Block", "SU-Fusion", "ODB-DETR",
    "w/o Fast-BA", "w/o CC-OD", "post-BN ReLU", "P2–P5",
    "w/o Local Peak Soft Selection", r"Unsigned \|D\|", "w/o Consensus Anchor", "FPN-only"]))


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def make_config(key):
    """Derive each YAML from its one-factor control, preserving the layer indices."""
    control = P0['odb' if key in ODB else 'joint']
    cfg = yaml.safe_load((CFG / f"{control}.yaml").read_text())
    if key in ODB:
        block = dict(no_ba="BasicBlock_ODB_NoBA", no_od="BasicBlock_ODB_NoOD",
                     post_bn="BasicBlock_ODB_PostBN", p2_p5="BasicBlock_ODB")[key]
        for i in range(4 if key == "p2_p5" else 5, 8):
            cfg["backbone"][i][3][1] = block
    elif key == "fpn_only":
        original = yaml.safe_load((CFG / f"{P0['odb']}.yaml").read_text())
        for i in (21, 24):
            cfg["head"][i - 8] = original["head"][i - 8]
    else:
        for i in (13, 18, 21, 24):
            cfg["head"][i - 8][3] = [False, key]
    path = OUT / "configs" / f"rtdetr-r18-{key}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None))
    require(yaml.safe_load(path.read_text()) == cfg, f"Unexpected config for {key}")
    return path


def check_layout(model, key):
    from ultralytics.nn.extra_modules.myModules import ODBBlock, SUFusion
    from ultralytics.nn.modules.block import BasicBlock
    from ultralytics.nn.modules.conv import Concat
    odb_layers = set() if key in ("baseline", "su") else {5, 6, 7}
    if key == "p2_p5":
        odb_layers.add(4)
    su_layers = {13, 18, 21, 24} if key in ("su", "joint", *SU) else set()
    if key == "fpn_only":
        su_layers = {13, 18}
    for i in range(4, 8):
        first, second = model.model[i].blocks
        require(type(first) is BasicBlock, f"{key} layer {i} first block")
        if i not in odb_layers:
            require(type(second) is BasicBlock, f"{key} layer {i} second block")
            continue
        require(isinstance(second, ODBBlock), f"{key} layer {i} missing ODB")
        require((second.fast_ba is None) == (key == 'no_ba'), "Unexpected BA")
        require((second.cc_od is None) == (key == 'no_od'), "Unexpected OD")
        if second.cc_od is not None:
            require(second.cc_od.post_bn_relu == (key == 'post_bn'), "Unexpected ReLU order")
    for i in (13, 18, 21, 24):
        module = model.model[i]
        if i in su_layers:
            variant = key if key in ("no_peak", "unsigned", "no_anchor") else "full"
            require(isinstance(module, SUFusion) and module.variant == variant, f"{key} layer {i}")
            require(hasattr(module, "temperature_logits") == (variant != "no_peak"), "Unexpected temperature")
        else:
            require(isinstance(module, Concat), f"{key} layer {i} missing Concat")


def profile(model):
    params = sum(p.numel() for p in model.parameters())
    gflops = get_flops(model, imgsz=640)
    require(gflops > 0, "THOP profiling failed")
    return params, gflops


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    results = {}
    for key in ALL:
        path = CFG / f"{P0[key]}.yaml" if key in P0 else make_config(key)
        model = RTDETRDetectionModel(str(path), nc=10, verbose=False).eval()
        check_layout(model, key)
        require(model.yaml["nc"] == 10 and not model.is_fused(), "Expected the unfused 10-class model")
        if key == "joint":
            results["before"] = profile(model)
        model.fuse(verbose=False).eval()
        require(model.is_fused(), f"Pending deployment conversion for {key}")
        results[key] = profile(model)

    sections = [
        ("表 1 · 双模块主消融（折叠后，nc=10）", P0),
        ("表 2 · ODB-Block 内部与落位消融（折叠后）", ODB),
        ("表 3 · SU-Fusion 内部消融（折叠后，THOP 未计入部分逐元素运算）", SU),
        ("表 4 · ODB-DETR 静态折叠", ("before", "joint")),
    ]
    lines = []
    for title, keys in sections:
        names = {"before": "折叠前", "joint": "折叠后"} if "before" in keys else LABELS
        lines += [f"| {title} | Params (M) | GFLOPs（640×640，THOP） |", "|:---|---:|---:|"]
        for key in keys:
            params, gflops = results[key]
            lines.append(f"| {names[key]} | {params / 1e6:.6f} | {gflops:.4f} |")
        lines.append("")
    markdown = "\n".join(lines)
    (OUT / "report.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
