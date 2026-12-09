import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers

# -------- 原论文式 LayerNorm 封装（在通道维度上做 LN，通过 H*W 展平）--------
def to_3d(x):
    # (B, C, H, W) -> (B, H*W, C)
    return x.permute(0, 2, 3, 1).reshape(x.size(0), -1, x.size(1))

def to_4d(x, h, w):
    # (B, H*W, C) -> (B, C, H, W)
    return x.reshape(x.size(0), h, w, x.size(2)).permute(0, 3, 1, 2)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias   = nn.Parameter(torch.zeros(normalized_shape))
    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    """
    论文风格：先在 (H*W) 维度上做 LN（通道为 normalized_shape），
    内部用 to_3d / to_4d 做形状转换。
    """
    def __init__(self, dim, LayerNorm_type='WithBias'):
        super().__init__()
        self.body = WithBias_LayerNorm(dim) if LayerNorm_type == 'WithBias' else BiasFree_LayerNorm(dim)
    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

# -------------------------- SEFN（A+B 版本 + 原论文 LN） --------------------------
class SEFN(nn.Module):
    """
    Spatially-Enhanced Feed-Forward Network（两输入形态）
      输入: [Fafter, Fbefore]
        - Fafter:  Fusion/Rep 后特征 (c_after)
        - Fbefore: Concat 前的特征 (c_before)，仅用于生成空间引导
      输出: 与 Fafter 同通道 (c_after)，可直接做残差

    改动保持：
      A: fusion 用 concat(x1, y) → 1x1 → DWConv（直接用 y，不再 y_to_hidden）
      B: 默认 expansion=1.5（可按需调成 1.0）
    """
    def __init__(self,
                 c_after: int,
                 c_before: int,
                 expansion: float = 1.0,   # B：更轻
                 pool_ks: int = 2,
                 up_mode: str = 'nearest',
                 layerscale_init: float = 1e-4):
        super().__init__()
        self.c_after = int(c_after)
        self.c_before = int(c_before)
        self.hidden = int(round(self.c_after * float(expansion)))
        self.pool_ks = int(pool_ks)

        # 主分支：Fafter → 2*hidden → DWConv → (x1, x2)
        self.project_in = nn.Conv2d(self.c_after, self.hidden * 2, kernel_size=1, bias=True)
        self.dwconv = nn.Conv2d(self.hidden * 2, self.hidden * 2, kernel_size=3, stride=1, padding=1,
                                groups=self.hidden * 2, bias=True)

        # 引导分支：Fbefore → 1x1 对齐到 c_after → AvgPool → (Conv-LN(ReLU))*2 → Up
        self.before_reduce = nn.Conv2d(self.c_before, self.c_after, kernel_size=1, bias=True)
        self.avg_pool = nn.AvgPool2d(kernel_size=self.pool_ks, stride=self.pool_ks)
        self.cbr1 = nn.Sequential(
            nn.Conv2d(self.c_after, self.c_after, kernel_size=3, padding=1, bias=True),
            LayerNorm(self.c_after, 'WithBias'),   # ← 使用原论文 LN
            nn.ReLU(inplace=True),
        )
        self.cbr2 = nn.Sequential(
            nn.Conv2d(self.c_after, self.c_after, kernel_size=3, padding=1, bias=True),
            LayerNorm(self.c_after, 'WithBias'),   # ← 使用原论文 LN
            nn.ReLU(inplace=True),
        )
        self.upsample = nn.Upsample(scale_factor=self.pool_ks, mode=up_mode)

        # 融合（A）：concat(x1, y) → 1x1 → 深度卷积
        self.fusion = nn.Conv2d(self.hidden + self.c_after, self.hidden, kernel_size=1, bias=True)
        self.dwconv_afterfusion = nn.Conv2d(self.hidden, self.hidden, kernel_size=3, stride=1, padding=1,
                                            groups=self.hidden, bias=True)

        # 输出 + 残差缩放
        self.project_out = nn.Conv2d(self.hidden, self.c_after, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.gamma = nn.Parameter(torch.ones(1) * float(layerscale_init))

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, "SEFN expects [Fafter, Fbefore]"
        Fafter, Fbefore = x

        # 尺寸对齐
        if Fafter.shape[2:] != Fbefore.shape[2:]:
            Fbefore = F.interpolate(Fbefore, size=Fafter.shape[2:], mode='nearest')

        # 主分支
        h = self.project_in(Fafter)         # (B, 2H, H, W)
        h = self.dwconv(h)                  # (B, 2H, H, W)
        x1, x2 = torch.chunk(h, 2, dim=1)   # (B, H, H, W), (B, H, H, W)

        # 引导分支
        y = self.before_reduce(Fbefore)     # (B, c_after, H, W)
        y = self.avg_pool(y)
        y = self.cbr1(y)
        y = self.cbr2(y)
        y = self.upsample(y)
        if y.shape[2:] != Fafter.shape[2:]:
            y = F.interpolate(y, size=Fafter.shape[2:], mode='nearest')

        # 融合与门控（A）
        x1 = self.fusion(torch.cat([x1, y], dim=1))  # (B, H, H, W)
        x1 = self.dwconv_afterfusion(x1)             # (B, H, H, W)

        out = self.act(x1) * x2
        out = self.project_out(out)                  # → c_after

        # 残差
        out = Fafter + self.gamma * out
        return out
