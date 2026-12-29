import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SUFusion(nn.Module):
    """以有符号跨尺度差异引导两路已对齐特征的融合。"""

    variant = "full"  # Older full-model checkpoints have no instance attribute.

    def __init__(self, channels: int, deploy: bool = False, variant: str = "full"):
        super().__init__()
        if variant not in ("full", "no_peak", "unsigned", "no_anchor"):
            raise ValueError(f"Unknown SUFusion variant: {variant}")
        self.variant = variant
        self.channels = channels
        self.deploy = deploy
        self.gate_conv = nn.Conv2d(2 * channels, channels, 3, padding=1, groups=channels)

        if variant == "no_peak":
            return
        self.peak_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        temperature_shape = (1, channels, 1, 1)
        if deploy:
            self.register_buffer("temperature", torch.ones(temperature_shape))
        else:
            # Softplus 的反函数初始化，使有效温度 τ 从 1 开始。
            self.temperature_logits = nn.Parameter(torch.full(temperature_shape, math.log(math.expm1(1.0))))

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        """输入顺序为 [浅层特征, 深层特征]，输出形状与单路输入相同。"""
        f_low, f_high = features
        if not torch.jit.is_tracing() and (
            f_low.ndim != 4 or f_low.shape != f_high.shape or f_low.shape[1] != self.channels
        ):
            raise ValueError(f"SUFusion 两路输入须具有相同的 [B, {self.channels}, H, W] 形状")

        common = f_low + f_high
        difference = f_low - f_high

        # 借鉴 SSM 的局部显著性筛选，用峰值距离软抑制有符号差异。
        if self.variant == "no_peak":
            sparse_difference = difference
        else:
            magnitude = difference.abs()
            peak_distance = magnitude - self.peak_pool(magnitude)
            temperature = self.temperature if self.deploy else F.softplus(self.temperature_logits)
            peak_mask = torch.exp(temperature.to(dtype=difference.dtype) * peak_distance)
            sparse_difference = (magnitude if self.variant == "unsigned" else difference) * peak_mask

        # 借鉴 AFF 的 LSS，将同一通道的共同响应与差异送入同一卷积组。
        batch, channels, height, width = common.shape
        paired = torch.stack((common, sparse_difference), dim=2).reshape(batch, 2 * channels, height, width)
        gate = self.gate_conv(paired).sigmoid()
        mixed = gate * f_low + (1.0 - gate) * f_high
        return mixed if self.variant == "no_anchor" else mixed + common

    @torch.no_grad()
    def switch_to_deploy(self):
        """将训练得到的温度折叠为部署时使用的常量。"""
        if not self.deploy and self.variant != "no_peak":
            temperature = F.softplus(self.temperature_logits)
            del self.temperature_logits
            self.register_buffer("temperature", temperature)
        self.deploy = True
        return self
