import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积（Depthwise + Pointwise）
    """
    def __init__(self, channels, kernel_size, padding):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
            bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            bias=False
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class LightSpatialAttentionDW(nn.Module):
    """
    轻量空间注意力模块（使用深度可分离卷积）
    - 沿 H/W 两个方向做 AvgPool
    - 分别通过 DWConv7x1 和 DWConv1x7
    - 使用 Sigmoid 激活
    - 相乘得到 (B, C, H, W) 空间注意力权重
    """
    def __init__(self, channels):
        super().__init__()
        self.conv_h = DepthwiseSeparableConv(channels, kernel_size=(7, 1), padding=(3, 0))
        self.conv_w = DepthwiseSeparableConv(channels, kernel_size=(1, 7), padding=(0, 3))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape

        # 沿 W 方向做 AvgPool，保留 H：→ (B, C, H, 1)
        x_h = F.adaptive_avg_pool2d(x, (H, 1))
        x_h = self.sigmoid(self.conv_h(x_h))  # (B, C, H, 1)

        # 沿 H 方向做 AvgPool，保留 W：→ (B, C, 1, W)
        x_w = F.adaptive_avg_pool2d(x, (1, W))
        x_w = self.sigmoid(self.conv_w(x_w))  # (B, C, 1, W)

        # 相乘 → 空间注意力权重 (B, C, H, W)
        out = x_h * x_w
        return out
