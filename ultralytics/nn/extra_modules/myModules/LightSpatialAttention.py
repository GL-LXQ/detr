import torch
import torch.nn as nn
import torch.nn.functional as F

class LightSpatialAttention(nn.Module):
    """
    轻量级空间注意力模块（依据示意图）
    - 沿 H/W 两个方向进行平均池化
    - 分别通过 7x7 卷积 + Sigmoid
    - 相乘得到空间注意力权重
    """
    def __init__(self, channels):
        super().__init__()
        self.conv_h = nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels)
        self.conv_w = nn.Conv2d(channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape

        # 对 W 平均池化，得到 (B, C, H, 1)
        x_h = F.adaptive_avg_pool2d(x, (H, 1))
        x_h = self.conv_h(x_h)  # (B, C, H, 1)
        x_h = self.sigmoid(x_h)

        # 对 H 平均池化，得到 (B, C, 1, W)
        x_w = F.adaptive_avg_pool2d(x, (1, W))
        x_w = self.conv_w(x_w)  # (B, C, 1, W)
        x_w = self.sigmoid(x_w)

        # 注意力权重相乘，输出 (B, C, H, W)
        attn = x_h * x_w
        return attn
