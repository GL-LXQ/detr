import torch
import torch.nn as nn

class DynamicChannelWeight(nn.Module):
    """
    超轻量通道注意力：GlobalAvgPool → Linear(C→C) → Sigmoid
    输出 (B,C,1,1) 通道权重
    """
    def __init__(self, channels: int):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.gap(x).squeeze(-1).squeeze(-1)          # (B,C)
        y = self.fc(y).unsqueeze(-1).unsqueeze(-1)       # (B,C,1,1)
        return y