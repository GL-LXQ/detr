"""ODB-Block V2.1 (工程完善版): Orthogonal Discrepancy & Blob-Synergy Block.

面向 RT-DETR-R18 Backbone（替换 stride=1、通道不变的 BasicBlock）的轻量实时小目标增强模块。
核心模块保持纯 PyTorch 零外部依赖，并完整兼容 Ultralytics `Blocks`、`parse_model` 与 `BaseModel.fuse()`。

部署说明：
- Ultralytics 的 `BaseModel.fuse()` 会自动遍历并调用 `switch_to_deploy()`（可能在 `.eval()` 之前调用）；
- `switch_to_deploy()` 会将 CCOD 凸组合方向核静态折叠为 1×5 / 5×1 DWConv，
  并将 Reduce / FastBA / Expand 中的 Conv2d + BatchNorm2d 数学等价融合为单个带偏置 Conv2d。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

try:
    from ...modules.block import BasicBlock
except ImportError:
    BasicBlock = None


__all__ = (
    "CCOD",
    "FastBA",
    "ODBBlock",
    "PlainBottleneck",
    "BasicBlock_ODB",
    "BasicBlock_ODB_R075",
    "BasicBlock_ODB_NoOD",
    "BasicBlock_ODB_NoBA",
    "BasicBlock_ODB_PostBN",
    "BasicBlock_PlainBottleneck",
    "fuse_conv_and_bn",
)


@torch.no_grad()
def fuse_conv_and_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """将 Conv2d 与 BatchNorm2d 数学等价融合为单个带偏置的 Conv2d。"""
    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )

    # 统一在 FP32 下完成融合计算，避免 FP16 下开方与除法引入精度损失。
    w_conv = conv.weight.detach().float().reshape(conv.out_channels, -1)
    bn_weight = bn.weight.detach().float()
    bn_bias = bn.bias.detach().float()
    bn_mean = bn.running_mean.detach().float()
    bn_var = bn.running_var.detach().float()

    inv_std = bn_weight / torch.sqrt(bn_var + bn.eps)
    w_fused = (w_conv * inv_std.unsqueeze(1)).reshape(conv.weight.shape)

    if conv.bias is not None:
        b_conv = conv.bias.detach().float()
    else:
        b_conv = torch.zeros(
            conv.out_channels, device=conv.weight.device, dtype=torch.float32
        )
    b_fused = (b_conv - bn_mean) * inv_std + bn_bias

    fused.weight.copy_(w_fused.to(dtype=conv.weight.dtype))
    fused.bias.copy_(b_fused.to(dtype=conv.weight.dtype))
    fused.requires_grad_(False)
    fused.eval()
    return fused


class CCOD(nn.Module):
    """凸约束正交差异分支。FP16 和 BF16 输入的归一化响应以 FP32 返回。"""

    post_bn_relu = False  # Also used by checkpoints saved before the ablation.

    def __init__(self, channels: int, deploy: bool = False):
        super().__init__()
        self.channels = channels
        self.deploy = deploy

        if deploy:
            self.horizontal_conv = self._make_direction_conv(horizontal=True)
            self.vertical_conv = self._make_direction_conv(horizontal=False)
        else:
            # 每个通道、每个方向学习 4 个非中心邻域 logits，全 0 初始化对应均匀均值 0.25。
            self.v_h = nn.Parameter(torch.zeros(channels, 4))
            self.v_v = nn.Parameter(torch.zeros(channels, 4))

        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm2d(channels)

    def _apply(self, fn, recurse=True):
        # 用空张量判断转换目标，防止 BN 运行方差在模型转为低精度时溢出。
        def convert_bn_tensor(tensor):
            if not tensor.is_floating_point():
                return fn(tensor)
            target = fn(tensor.new_empty(0))
            if target.dtype in (torch.float16, torch.bfloat16):
                return tensor.to(device=target.device, dtype=torch.float32)
            return fn(tensor)

        if recurse:
            for child in self.children():
                child._apply(convert_bn_tensor if child is self.bn else fn)
        return super()._apply(fn, recurse=False)

    def _make_direction_conv(self, horizontal: bool, *, device=None, dtype=None):
        kernel_size = (1, 5) if horizontal else (5, 1)
        padding = (0, 2) if horizontal else (2, 0)
        conv = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            groups=self.channels,
            bias=False,
            device=device,
            dtype=dtype,
        )
        conv.requires_grad_(False)
        return conv

    def _build_kernels(self):
        # Softmax 强制满足 ∑w_i = 1, w_i > 0，中心位恒为 0，无 bias、无独立 BN。
        w_h = torch.softmax(self.v_h, dim=-1)
        w_v = torch.softmax(self.v_v, dim=-1)
        zero_h = torch.zeros_like(w_h[:, :1])
        zero_v = torch.zeros_like(w_v[:, :1])
        k_h = torch.cat((w_h[:, :2], zero_h, w_h[:, 2:]), dim=-1).reshape(
            self.channels, 1, 1, 5
        )
        k_v = torch.cat((w_v[:, :2], zero_v, w_v[:, 2:]), dim=-1).reshape(
            self.channels, 1, 5, 1
        )
        return k_h, k_v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            u_h = self.horizontal_conv(x)
            u_v = self.vertical_conv(x)
        else:
            k_h, k_v = self._build_kernels()
            # 显式对齐卷积核 dtype，确保任意混合精度/手动半精度输入下安全执行。
            k_h = k_h.to(dtype=x.dtype)
            k_v = k_v.to(dtype=x.dtype)
            u_h = F.conv2d(x, k_h, padding=(0, 2), groups=self.channels)
            u_v = F.conv2d(x, k_v, padding=(2, 0), groups=self.channels)

        # 差分后相乘可能超出 FP16 范围，先提升精度，再计算差分、乘积和归一化。
        if x.dtype in (torch.float16, torch.bfloat16):
            x, u_h, u_v = x.float(), u_h.float(), u_v.float()
        delta_h = x - u_h
        delta_v = x - u_v
        if self.post_bn_relu:
            return self.relu(self.bn(delta_h * delta_v))
        # 归一化前用 ReLU 屏蔽异号差异响应。
        return self.bn(self.relu(delta_h * delta_v))

    @torch.no_grad()
    def switch_to_deploy(self):
        """将训练得到的凸组合方向核静态折叠为标准 DWConv（兼容 Ultralytics model.fuse().eval()）。"""
        if self.deploy:
            return self

        k_h, k_v = self._build_kernels()
        self.horizontal_conv = self._make_direction_conv(
            horizontal=True, device=k_h.device, dtype=k_h.dtype
        )
        self.vertical_conv = self._make_direction_conv(
            horizontal=False, device=k_v.device, dtype=k_v.dtype
        )
        self.horizontal_conv.weight.copy_(k_h)
        self.vertical_conv.weight.copy_(k_v)
        self.horizontal_conv.eval()
        self.vertical_conv.eval()

        del self.v_h
        del self.v_v
        self.deploy = True
        return self

    def convert_to_deploy(self):
        return self.switch_to_deploy()


class FastBA(nn.Module):
    """双池化局部区域门控分支（Fast Blob Amplification）。"""

    def __init__(self, channels: int, deploy: bool = False):
        super().__init__()
        self.deploy = deploy
        self.avg_pool = nn.AvgPool2d(
            kernel_size=3, stride=1, padding=1, count_include_pad=False
        )
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        if deploy:
            self.conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
            self.conv.requires_grad_(False)
        else:
            self.conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm2d(channels)
            # 初始门控为 2 * sigmoid(0) = 1.0，平滑衔接预训练分布且避免 BN 梯度尖峰。
            nn.init.zeros_(self.bn.weight)
            nn.init.zeros_(self.bn.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.avg_pool(x) + self.max_pool(x)
        logits = self.conv(pooled)
        if not self.deploy:
            logits = self.bn(logits)
        gate = 2.0 * torch.sigmoid(logits)
        return x * gate

    @torch.no_grad()
    def switch_to_deploy(self):
        """融合门控分支内的 1×1 Conv + BN。"""
        if self.deploy:
            return self

        self.conv = fuse_conv_and_bn(self.conv, self.bn)
        del self.bn
        self.deploy = True
        return self

    def convert_to_deploy(self):
        return self.switch_to_deploy()


class ODBBlock(nn.Module):
    """ODB-Block V2.1 精修工程版，输入和输出均为 (B, C, H, W)。

    Args:
        channels: 输入和输出通道数 C。
        ratio: 瓶颈通道压缩比，默认 0.5；中间通道数 C_m = int(C * ratio)。
        deploy: 是否直接构造部署结构（用于加载已转换的部署权重）。
        use_od: 是否启用 CC-OD 凸约束正交差异分支（关闭时不实例化参数，便于严格消融）。
        use_ba: 是否启用 Fast-BA 双池化团块门控分支（关闭时不实例化参数，便于严格消融）。
    """

    def __init__(
        self,
        channels: int,
        ratio: float = 0.5,
        deploy: bool = False,
        use_od: bool = True,
        use_ba: bool = True,
    ):
        super().__init__()
        if channels < 1 or not 0.0 < ratio <= 1.0:
            raise ValueError("channels 必须为正整数，ratio 必须在 (0, 1] 内。")
        mid_channels = int(channels * ratio)
        if mid_channels < 1:
            raise ValueError("瓶颈通道数必须至少为 1，请调整 channels 或 ratio。")

        self.channels = channels
        self.mid_channels = mid_channels
        self.ratio = ratio
        self.deploy = deploy
        self.use_od = use_od
        self.use_ba = use_ba

        # 1. 共享瓶颈降维（支持部署期 Conv+BN 融合）
        if deploy:
            self.reduce_conv = nn.Conv2d(channels, mid_channels, kernel_size=1, bias=True)
            self.reduce_conv.requires_grad_(False)
        else:
            self.reduce_conv = nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False)
            self.reduce_bn = nn.BatchNorm2d(mid_channels)
        self.reduce_act = nn.ReLU(inplace=True)

        # 2. 按消融开关实例化对应分支，避免关闭分支时多算 Params
        if use_od:
            self.cc_od = CCOD(mid_channels, deploy=deploy)
            # 标准 4D 参数，与 BCHW 广播一一对应，利于 ONNX/TensorRT 导出。
            self.alpha = nn.Parameter(torch.full((1, mid_channels, 1, 1), 0.1))
        else:
            self.cc_od = None
            self.alpha = None

        if use_ba:
            self.fast_ba = FastBA(mid_channels, deploy=deploy)
        else:
            self.fast_ba = None

        # 3. 恢复升维与外层残差（支持部署期 Conv+BN 融合）
        if deploy:
            self.expand_conv = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True)
            self.expand_conv.requires_grad_(False)
        else:
            self.expand_conv = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
            self.expand_bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.reduce_conv(x)
        if not self.deploy:
            u = self.reduce_bn(u)
        u = self.reduce_act(u)

        base = self.fast_ba(u) if self.fast_ba is not None else u
        if self.cc_od is not None:
            f_disc = self.cc_od(u)
            # 在降回主分支精度前先缩放 OD 响应，避免归一化后立即转换导致溢出。
            u_out = base + self.alpha.to(dtype=f_disc.dtype) * f_disc
            if u_out.dtype != u.dtype:
                u_out = u_out.to(dtype=u.dtype)
        else:
            u_out = base

        out = self.expand_conv(u_out)
        if not self.deploy:
            out = self.expand_bn(out)
        return self.act(x + out)

    @torch.no_grad()
    def switch_to_deploy(self):
        """原地完成方向核静态折叠与全部 Conv-BN 融合（兼容 Ultralytics model.fuse()）。"""
        if self.deploy:
            return self

        self.reduce_conv = fuse_conv_and_bn(self.reduce_conv, self.reduce_bn)
        del self.reduce_bn

        if self.cc_od is not None:
            self.cc_od.switch_to_deploy()
        if self.fast_ba is not None:
            self.fast_ba.switch_to_deploy()

        self.expand_conv = fuse_conv_and_bn(self.expand_conv, self.expand_bn)
        del self.expand_bn

        self.deploy = True
        return self

    def convert_to_deploy(self):
        """兼容 rtdetr_pytorch 等框架的部署转换钩子名称。"""
        return self.switch_to_deploy()


class PlainBottleneck(nn.Module):
    """带 3×3 空间卷积的普通轻量 Bottleneck 对照块（用于论文消融基准对比）。"""

    def __init__(
        self,
        channels: int,
        ratio: float = 0.5,
        dw: bool = False,
        deploy: bool = False,
    ):
        super().__init__()
        if channels < 1 or not 0.0 < ratio <= 1.0:
            raise ValueError("channels 必须为正整数，ratio 必须在 (0, 1] 内。")
        mid_channels = int(channels * ratio)
        if mid_channels < 1:
            raise ValueError("瓶颈通道数必须至少为 1，请调整 channels 或 ratio。")

        self.channels = channels
        self.mid_channels = mid_channels
        self.deploy = deploy
        groups = mid_channels if dw else 1

        if deploy:
            self.conv1 = nn.Conv2d(channels, mid_channels, kernel_size=1, bias=True)
            self.conv2 = nn.Conv2d(
                mid_channels, mid_channels, kernel_size=3, padding=1, groups=groups, bias=True
            )
            self.conv3 = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True)
            for conv in (self.conv1, self.conv2, self.conv3):
                conv.requires_grad_(False)
        else:
            self.conv1 = nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(mid_channels)
            self.conv2 = nn.Conv2d(
                mid_channels, mid_channels, kernel_size=3, padding=1, groups=groups, bias=False
            )
            self.bn2 = nn.BatchNorm2d(mid_channels)
            self.conv3 = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
            self.bn3 = nn.BatchNorm2d(channels)

        self.act1 = nn.ReLU(inplace=True)
        self.act2 = nn.ReLU(inplace=True)
        self.act3 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        if not self.deploy:
            out = self.bn1(out)
        out = self.act1(out)

        out = self.conv2(out)
        if not self.deploy:
            out = self.bn2(out)
        out = self.act2(out)

        out = self.conv3(out)
        if not self.deploy:
            out = self.bn3(out)
        return self.act3(x + out)

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.deploy:
            return self

        self.conv1 = fuse_conv_and_bn(self.conv1, self.bn1)
        self.conv2 = fuse_conv_and_bn(self.conv2, self.bn2)
        self.conv3 = fuse_conv_and_bn(self.conv3, self.bn3)
        del self.bn1, self.bn2, self.bn3
        self.deploy = True
        return self

    def convert_to_deploy(self):
        return self.switch_to_deploy()


# =============================================================================
# Ultralytics `Blocks` 适配工厂（无缝接入 rtdetr-r18.yaml）：
#   - Stage 中第 1 个 block（shortcut=False / 下采样）自动保持原版 BasicBlock，
#     权重键名 100% 与预训练 RT-DETR-R18 对齐；
#   - Stage 中第 2 个及后续 block（shortcut=True, stride=1, ch_in==ch_out）
#     自动替换为 ODBBlock（或对应消融对照块），不改变 YAML 层索引。
# =============================================================================


class BasicBlock_ODB(nn.Module):
    """供 rtdetr-r18.yaml 中 `Blocks` 直接调用的 ODBBlock 适配块（ratio=0.5）。"""

    expansion = 1
    ratio = 0.5
    use_od = True
    use_ba = True

    def __new__(
        cls,
        ch_in: int,
        ch_out: int,
        stride: int = 1,
        shortcut: bool = True,
        act: str = "relu",
        variant: str = "d",
        **kwargs,
    ):
        if not shortcut or stride != 1 or ch_in != ch_out:
            if BasicBlock is None:
                raise ImportError("BasicBlock_ODB 仅在 Ultralytics 项目内配合 Blocks 使用。")
            return BasicBlock(
                ch_in, ch_out, stride=stride, shortcut=shortcut, act=act, variant=variant
            )
        return ODBBlock(
            channels=ch_out,
            ratio=cls.ratio,
            use_od=cls.use_od,
            use_ba=cls.use_ba,
        )


class BasicBlock_ODB_R075(BasicBlock_ODB):
    """通道压缩比 ratio=0.75 版本（适合容量敏感层或 P5 对比）。"""

    ratio = 0.75


class BasicBlock_ODB_NoBA(BasicBlock_ODB):
    """消融实验：仅保留 CC-OD 正交差异分支。"""

    use_od = True
    use_ba = False


class BasicBlock_ODB_NoOD(BasicBlock_ODB):
    """消融实验：仅保留 Fast-BA 双池化团块分支。"""

    use_od = False
    use_ba = True


class BasicBlock_ODB_PostBN(BasicBlock_ODB):
    """Move only the CC-OD ReLU after normalization."""

    def __new__(cls, *args, **kwargs):
        block = super().__new__(cls, *args, **kwargs)
        if isinstance(block, ODBBlock):
            block.cc_od.post_bn_relu = True
        return block


class BasicBlock_PlainBottleneck(nn.Module):
    """消融实验对照组：第 1 个 block 保留 BasicBlock，第 2 个替换为普通 3×3 轻量 Bottleneck。"""

    expansion = 1
    ratio = 0.5
    dw = False

    def __new__(
        cls,
        ch_in: int,
        ch_out: int,
        stride: int = 1,
        shortcut: bool = True,
        act: str = "relu",
        variant: str = "d",
        **kwargs,
    ):
        if not shortcut or stride != 1 or ch_in != ch_out:
            if BasicBlock is None:
                raise ImportError("BasicBlock_PlainBottleneck 仅在 Ultralytics 项目内配合 Blocks 使用。")
            return BasicBlock(
                ch_in, ch_out, stride=stride, shortcut=shortcut, act=act, variant=variant
            )
        return PlainBottleneck(channels=ch_out, ratio=cls.ratio, dw=cls.dw)
