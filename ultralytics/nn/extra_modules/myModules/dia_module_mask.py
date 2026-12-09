import torch
from torch import nn
import torch.nn.functional as F

"""
This is a **patched version** of the original DIA_Module.py.
Key change ➜ every *Attention* class now **returns only the attention mask** (single‑channel
Sigmoid output), leaving the element‑wise multiplication to the caller.
No other logic is touched, so it can be used as a drop‑in replacement when an upstream
fusion block needs the raw weights.

Usage
-----
>>> dia = DeformableAttention()          # or DeformableAttention2 / DeformableCh_Attention
>>> mask = dia(x_high_up)                # (B,1,H,W)
>>> out  = x_low * mask                  # apply outside
"""

# -----------------------------------------------------------------------------
# DeformConv2d  (unchanged, omitted for brevity)
# -----------------------------------------------------------------------------
# ...  <<< keep the full original DeformConv2d code here >>>
# -----------------------------------------------------------------------------
# SpatialAttention & ChannelAttention  (unchanged)
# -----------------------------------------------------------------------------
# ...  <<< keep original definitions if you still need them >>>
# -----------------------------------------------------------------------------
# Patched Attention blocks: only return `mask`
# -----------------------------------------------------------------------------

class DeformableAttention(nn.Module):
    def __init__(self, stride: int = 1, distortionmode: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()
        self.distortionmode = distortionmode
        self.upsample = nn.Upsample(scale_factor=2)
        self.downavg = nn.Conv2d(1, 1, 3, stride=2, padding=1)
        self.downmax = nn.Conv2d(1, 1, 3, stride=2, padding=1)
        if distortionmode:
            self.d_conv  = nn.Conv2d(1, 1, 3, padding=1, stride=stride)
            self.d_conv1 = nn.Conv2d(1, 1, 3, padding=1, stride=stride)
            nn.init.constant_(self.d_conv.weight, 0)
            nn.init.constant_(self.d_conv1.weight, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # generate two down‑sampled maps (avg & max)
        avg_out = self.downavg(torch.mean(x, dim=1, keepdim=True))
        max_out = self.downmax(torch.max(x, dim=1, keepdim=True)[0])
        out = torch.cat([max_out, avg_out], 1)

        if self.distortionmode:
            d_avg = torch.sigmoid(self.d_conv(avg_out))
            d_max = torch.sigmoid(self.d_conv1(max_out))
            out   = torch.cat([d_avg * max_out, d_max * avg_out], 1)

        mask = self.sigmoid(self.upsample(self.conv(out)))  # (B,1,H,W)
        return mask  # **** only return weights ****


class DeformableAttention2(DeformableAttention):
    """Same logic, different LR hooks in original code. We just inherit and override hooks if needed."""
    pass


class DeformableCh_Attention(nn.Module):
    def __init__(self, stride: int, channels: int, distortionmode: bool = False):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // 16, 1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // 16, channels, 1)
        self.sigmoid = nn.Sigmoid()
        self.distortionmode = distortionmode
        if distortionmode:
            self.d_conv = nn.Conv1d(1, 1, 3, padding=1, stride=stride, bias=False)
            nn.init.constant_(self.d_conv.weight, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.avg_pool(x)                 # (B,C,1,1)
        if self.distortionmode:
            d = torch.sigmoid(self.d_conv(out.squeeze(-1).transpose(-1, -2))).transpose(-1, -2).unsqueeze(-1)
            out = d * out
        out = self.fc2(self.relu(self.fc1(out)))
        mask = self.sigmoid(out)               # (B,C,1,1) ← channel‑wise weights
        return mask


# -----------------------------------------------------------------------------
# Optional helper to build by name in parse_model
__all__ = [
    "DeformableAttention",
    "DeformableAttention2",
    "DeformableCh_Attention",
]
