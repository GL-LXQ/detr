import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------- #
# BasicConv：与 Ultralytics 原实现等价（Conv‑BN‑ReLU，可复用工程内版本）
# ------------------------------------------------------------------- #
class BasicConv(nn.Module):
    def __init__(self, c1, c2, k, s=1, p=0, d=1, relu=True, bn=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, dilation=d, bias=False)
        self.bn   = nn.BatchNorm2d(c2) if bn else nn.Identity()
        self.act  = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# ------------------------------------------------------------------- #
# Softmax Channel‑Attention  (AvgPool + MaxPool → Concat → Softmax)
# ------------------------------------------------------------------- #
class SoftmaxCA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)

    def forward(self, feat):                     # feat = branch3 1×1 conv 输出
        a = self.avg(feat)                      # [B,C,1,1]
        m = self.max(feat)                      # [B,C,1,1]
        w = torch.softmax(torch.cat([a, m], 1), dim=1)  # [B,2C,1,1]
        wa, wm = torch.chunk(w, 2, 1)           # [B,C,1,1] ×2
        return wa + wm                          # 合成权重 [B,C,1,1]

# ------------------------------------------------------------------- #
# PA‑FEM  (完全对应手绘 4 分支)                                          #
# ------------------------------------------------------------------- #
class PA_FEM(nn.Module):
    """
    Pool‑Attention FEM
    branch1: 1×1 → 1×3 → 3×1 → 3×3(dilated)
    branch2: 1×1 → 3×1 → 1×3 → 3×3(dilated)
    branch3: 1×1 → (AvgPool + MaxPool → Softmax) → ×
    branch4: 1×1  直通
    """
    def __init__(self, in_ch: int, out_ch: int, stride=1, scale: float = 0.1, r: int = 8):
        super().__init__()
        self.scale = scale
        inter = in_ch // r          # 中间通道 (与原 FEM 逻辑保持一致)

        # ---------------- branch‑1 ---------------- #
        self.b1 = nn.Sequential(
            BasicConv(in_ch, 2*inter, 1, stride),
            BasicConv(2*inter, 2*inter, (1,3), p=(0,1)),
            BasicConv(2*inter, 2*inter, (3,1), p=(1,0)),
            BasicConv(2*inter, 2*inter, 3, p=5, d=5, relu=False)
        )

        # ---------------- branch‑2 ---------------- #
        self.b2 = nn.Sequential(
            BasicConv(in_ch, inter, 1),
            BasicConv(inter, (inter//2)*3, (3,1), p=(1,0)),
            BasicConv((inter//2)*3, 2*inter, (1,3), p=(0,1)),
            BasicConv(2*inter, 2*inter, 3, p=5, d=5, relu=False)
        )

        # ---------------- branch‑3 ---------------- #
        self.b3_conv = BasicConv(in_ch, 2*inter, 1)    # 1×1 方块
        self.ca      = SoftmaxCA(2*inter)              # 圆 a/m + Softmax
        # 乘法在 forward 完成

        # ---------------- branch‑4 ---------------- #
        self.b4 = BasicConv(in_ch, 2*inter, 1, stride, relu=False)

        # ----------- Concat → 1×1 聚合 ----------- #
        self.merge  = BasicConv(8*inter, out_ch, 1, relu=False)
        self.short  = BasicConv(in_ch, out_ch, 1, stride, relu=False)
        self.relu   = nn.ReLU(inplace=False)

    @property
    def channel(self):
        return self.merge.conv.out_channels        # 给外部读取

    def forward(self, x):
        # 分支前向
        b1 = self.b1(x)
        b2 = self.b2(x)

        f3 = self.b3_conv(x)       # 1×1 输出
        w  = self.ca(f3)           # 权重来自 branch3 特征  (与手绘一致)
        b3 = f3 * w                # 乘法圆 “×”

        b4 = self.b4(x)

        # 拼接 & 残差
        out = torch.cat([b1, b2, b3, b4], 1)  # C 圆
        out = self.merge(out)
        out = out * self.scale + self.short(x)
        return self.relu(out)


# --------------- Sanity check ---------------
if __name__ == "__main__":
    dummy = torch.randn(1, 256, 64, 64)
    block = PA_FEM(256, 256)
    print("out:", block(dummy).shape)  # torch.Size([1, 256, 64, 64])
