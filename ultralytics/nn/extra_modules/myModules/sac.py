"""相似性感知的语义—空间互补模块。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...modules.block import BasicBlock, ConvNormLayer
from ...modules.conv import Conv
from ..block import ChannelAttention_HSFPN

__all__ = (
    'SAC',
    'BasicBlock_SAC',
    'BasicBlock_SAC_S2',
    'BasicBlock_SAC_S3',
    'BasicBlock_SAC_S4',
)


class SimilarityAwareWeighting(nn.Module):
    """根据L2归一化后的通道相似度矩阵生成通道权重。"""

    def __init__(self, channels: int):
        super().__init__()
        hidden_channels = round(0.6 * channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_channels, 1),
        )

        # 将MLP末层零初始化，使模块初始状态为恒等映射：x * (1 + 0) == x。
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shortcut = x

        # [B, C, H, W] -> [B, HW, C]，然后沿HW维度进行L2归一化。
        tokens = x.flatten(2).transpose(1, 2)
        tokens = F.normalize(tokens, dim=-2)

        # [B, C, HW] @ [B, HW, C] -> [B, C, C]，得到通道相似度矩阵。
        similarity = tokens.transpose(-2, -1) @ tokens
        attention = self.mlp(similarity).unsqueeze(-1)  # [B, C, 1, 1]

        weighted = shortcut * (1.0 + attention)
        return weighted.chunk(2, dim=1)


class SACSpatialAttention(nn.Module):
    """生成单通道空间注意力掩码，用于跨分支增强。"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, kernel_size=1, stride=1, bias=True)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.bn(self.conv(x)))


class SAC(nn.Module):
    """相似性感知的语义—空间互补特征增强模块。"""

    def __init__(self, dim: int, semantic_ratio: float):
        super().__init__()
        if not 0.0 < semantic_ratio < 1.0:
            raise ValueError(f'semantic_ratio must be in (0, 1), got {semantic_ratio}')
        if dim % 2 != 0:
            raise ValueError(f'dim must be even so both SAC branches can use C/2 channels, got {dim}')

        semantic_channels = max(1, int(round(dim * semantic_ratio)))
        spatial_channels = dim - semantic_channels
        if spatial_channels < 1:
            raise ValueError(
                f'semantic_ratio={semantic_ratio} leaves no spatial channels for dim={dim}'
            )
        branch_channels = dim // 2

        self.semantic_channels = semantic_channels
        self.spatial_channels = spatial_channels

        # 输入按阶段比例划分，但两个分支均投影到紧凑的C/2维特征空间。
        # 采用FCM风格的Conv封装：Conv2d + BatchNorm2d + SiLU。
        self.semantic_branch = nn.Sequential(
            Conv(semantic_channels, branch_channels, k=1, s=1),
            Conv(branch_channels, branch_channels, k=9, s=1, g=branch_channels),
        )
        self.spatial_branch = nn.Sequential(
            Conv(spatial_channels, branch_channels, k=1, s=1),
            Conv(branch_channels, branch_channels, k=3, s=1, g=branch_channels),
        )

        # 两个C/2分支拼接为C维，在C×C相似度矩阵上生成联合通道权重。
        self.similarity_weighting = SimilarityAwareWeighting(dim)
        self.channel_attention = ChannelAttention_HSFPN(branch_channels, ratio=4, flag=False)
        self.spatial_attention = SACSpatialAttention(branch_channels)

        # 与BasicBlock.branch2b保持一致：Conv + BN，不使用激活函数。
        self.fuse = ConvNormLayer(dim, dim, kernel_size=1, stride=1, act=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        semantic_input, spatial_input = torch.split(
            x, [self.semantic_channels, self.spatial_channels], dim=1
        )

        semantic_feature = self.semantic_branch(semantic_input)
        spatial_feature = self.spatial_branch(spatial_input)

        semantic_prime, spatial_prime = self.similarity_weighting(
            torch.cat([semantic_feature, spatial_feature], dim=1)
        )

        # 交叉增强：空间分支生成的权重增强语义特征，语义分支生成的权重增强空间特征。
        channel_weight = self.channel_attention(semantic_prime)
        spatial_weight = self.spatial_attention(spatial_prime)
        semantic_out = semantic_prime * spatial_weight + semantic_prime
        spatial_out = spatial_prime * channel_weight + spatial_prime

        return self.fuse(torch.cat([semantic_out, spatial_out], dim=1))


class BasicBlock_SAC(BasicBlock):
    """使用SAC替换第二个3×3卷积的BasicBlock。"""

    expansion = 1

    def __init__(
        self,
        ch_in: int,
        ch_out: int,
        stride: int,
        shortcut: bool,
        act: str = 'relu',
        variant: str = 'd',
        semantic_ratio: float = 0.5,
    ):
        super().__init__(ch_in, ch_out, stride, shortcut, act, variant)
        self.branch2b = SAC(ch_out, semantic_ratio=semantic_ratio)


class BasicBlock_SAC_S2(BasicBlock_SAC):
    """S2阶段：语义分支占75%输入通道，空间分支占25%。"""

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='d', **kwargs):
        super().__init__(
            ch_in,
            ch_out,
            stride,
            shortcut,
            act=act,
            variant=variant,
            semantic_ratio=0.75,
        )


class BasicBlock_SAC_S3(BasicBlock_SAC):
    """S3阶段：语义分支和空间分支各占50%输入通道。"""

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='d', **kwargs):
        super().__init__(
            ch_in,
            ch_out,
            stride,
            shortcut,
            act=act,
            variant=variant,
            semantic_ratio=0.50,
        )


class BasicBlock_SAC_S4(BasicBlock_SAC):
    """S4阶段：语义分支占25%输入通道，空间分支占75%。"""

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='d', **kwargs):
        super().__init__(
            ch_in,
            ch_out,
            stride,
            shortcut,
            act=act,
            variant=variant,
            semantic_ratio=0.25,
        )
