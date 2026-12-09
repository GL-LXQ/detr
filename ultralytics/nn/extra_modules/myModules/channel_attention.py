import torch
import torch.nn as nn

class ChannelAttention(nn.Module):
    """
    通道注意力：Global MaxPool + Global AvgPool → Sigmoid
    输出 (B,C,1,1) 通道权重
    """
    def __init__(self, channels: int):
        super().__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, x):
        max_out = self.max_pool(x)
        avg_out = self.avg_pool(x)
        weight  = self.sigmoid(max_out + avg_out)   # (B,C,1,1)
        return weight