import torch
import torch.nn as nn

class MS_SpatialAttentionV2(nn.Module):
    """
    多尺度+双轴空间注意力模块（改自SMSA）
    - 1x1卷积降维/对齐通道
    - 3x3, 5x5, 7x7多尺度卷积并行
    - 拼接融合
    - 双轴空间注意力（沿H/W做AvgPool、卷积、Sigmoid）
    输出：空间注意力权重（用于外部乘法）
    """
    def __init__(self, in_channels, mid_channels=None, out_channels=None, 
                 norm_groups=4):
        super().__init__()
        mid_channels = mid_channels or in_channels // 2
        out_channels = out_channels or in_channels

        # 1x1降维
        self.conv1x1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        
        # 多尺度并行卷积
        self.conv3 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(mid_channels, mid_channels, kernel_size=5, padding=2, bias=False)
        self.conv7 = nn.Conv2d(mid_channels, mid_channels, kernel_size=7, padding=3, bias=False)
        
        # 多尺度融合后再升回原通道（可选）
        self.fuse = nn.Conv2d(mid_channels * 3, out_channels, kernel_size=1, bias=False)

        # H/W轴空间注意力
        self.conv7_h = nn.Conv2d(out_channels, out_channels, kernel_size=7, padding=3, bias=False)
        self.conv7_w = nn.Conv2d(out_channels, out_channels, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape

        # 1x1卷积对齐通道
        x_1x1 = self.conv1x1(x)

        # 多尺度并行
        x3 = self.conv3(x_1x1)
        x5 = self.conv5(x_1x1)
        x7 = self.conv7(x_1x1)

        # 拼接融合
        x_fused = torch.cat([x3, x5, x7], dim=1)
        x_fused = self.fuse(x_fused)  # (B, C, H, W)

        # 沿H轴注意力
        x_h = x_fused.mean(dim=3)  # (B, C, H)
        x_h = self.conv7_h(x_h.unsqueeze(-1))  # (B, C, H, 1)
        x_h = self.sigmoid(x_h)  # ✅ 保持 (B, C, H, 1)

        # 沿W轴注意力
        x_w = x_fused.mean(dim=2)  # (B, C, W)
        x_w = self.conv7_w(x_w.unsqueeze(-2))  # (B, C, 1, W)
        x_w = self.sigmoid(x_w)  # ✅ 保持 (B, C, 1, W)

        # 空间注意力权重
        attn_mask = x_h * x_w  # ✅ 输出尺寸 (B, C, H, W)

        return attn_mask