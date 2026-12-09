import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_weights


def _conv(in_channels, out_channels, kernel_size, *, padding=0, dilation=1, groups=1, with_bn=True):
    conv = nn.Conv2d(
        in_channels, out_channels, kernel_size, padding=padding, dilation=dilation, groups=groups, bias=not with_bn
    )
    return nn.Sequential(conv, nn.BatchNorm2d(out_channels)) if with_bn else conv


def _fuse_branch(branch):
    conv, bn = branch
    return fuse_conv_bn_weights(conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias)


def _fused_conv(weight, bias, groups=1):
    out_channels, channels_per_group, height, width = weight.shape
    conv = nn.Conv2d(
        channels_per_group * groups,
        out_channels,
        (height, width),
        padding=(height // 2, width // 2),
        groups=groups,
        device=weight.device,
        dtype=weight.dtype,
    )
    conv.weight.copy_(weight)
    conv.bias.copy_(bias)
    return conv


class PCRepDiff(nn.Module):
    """Apply a multi-scale depthwise difference to part of the channels, then mix all channels."""

    def __init__(self, channels: int, ratio: float = 0.5, mlp_ratio: float = 2.0, deploy: bool = False):
        super().__init__()
        if not 0 < ratio <= 1:
            raise ValueError("ratio must be in (0, 1]")
        self.diff_channels = round(ratio * channels)
        hidden_channels = round(mlp_ratio * channels)
        if min(self.diff_channels, hidden_channels) < 1:
            raise ValueError("ratio and mlp_ratio must each select at least one channel")

        self.split_sizes = (self.diff_channels, channels - self.diff_channels)
        self.deploy = deploy
        c = self.diff_channels
        if deploy:
            self.spatial = _conv(c, c, 5, padding=2, groups=c, with_bn=False)
        else:
            self.spatial = nn.ModuleList([
                _conv(c, c, 3, padding=1, groups=c),
                _conv(c, c, 5, padding=2, groups=c),
            ])
        self.expand = _conv(channels, hidden_channels, 1, with_bn=not deploy)
        self.activation = nn.SiLU()
        self.project = _conv(hidden_channels, channels, 1, with_bn=not deploy)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local, bypass = x.split(self.split_sizes, dim=1)
        if self.deploy:
            difference = self.spatial(local)
        else:
            difference = self.spatial[0](local) - self.spatial[1](local)
        mixed = torch.cat((difference, bypass), dim=1)
        return x + self.project(self.activation(self.expand(mixed)))

    @torch.no_grad()
    def switch_to_deploy(self):
        """Fold the depthwise difference and both pointwise BNs using running statistics."""
        if self.deploy:
            return self

        small_weight, small_bias = _fuse_branch(self.spatial[0])
        large_weight, large_bias = _fuse_branch(self.spatial[1])
        spatial = _fused_conv(
            F.pad(small_weight, (1, 1, 1, 1)) - large_weight, small_bias - large_bias, groups=self.diff_channels
        )
        expand = _fused_conv(*_fuse_branch(self.expand))
        project = _fused_conv(*_fuse_branch(self.project))
        self.spatial, self.expand, self.project = spatial, expand, project
        self.deploy = True
        return self.train(self.training)


def _merge_strips(branches, direction_weight, *, vertical):
    regular_weight, regular_bias = _fuse_branch(branches[0])
    dilated_weight, dilated_bias = _fuse_branch(branches[1])
    # Center the regular kernel and insert the dilated taps at indices 0, 2, 4, 6, 8.
    if vertical:
        weight = F.pad(regular_weight, (0, 0, 2, 2))
        weight[:, :, ::2, :] += dilated_weight
    else:
        weight = F.pad(regular_weight, (2, 2, 0, 0))
        weight[:, :, :, ::2] += dilated_weight
    bias = regular_bias + dilated_bias
    return _fused_conv(weight * direction_weight, bias * direction_weight, groups=weight.shape[0])


class RepDA(nn.Module):
    """Gate features with vertical and horizontal responses from pooled depthwise strips."""

    def __init__(self, channels: int, deploy: bool = False):
        super().__init__()
        self.deploy = deploy
        if deploy:
            self.vertical = _conv(channels, channels, (9, 1), padding=(4, 0), groups=channels, with_bn=False)
            self.horizontal = _conv(channels, channels, (1, 9), padding=(0, 4), groups=channels, with_bn=False)
        else:
            self.vertical = nn.ModuleList([
                _conv(channels, channels, (5, 1), padding=(2, 0), groups=channels),
                _conv(channels, channels, (5, 1), padding=(4, 0), dilation=(2, 1), groups=channels),
            ])
            self.horizontal = nn.ModuleList([
                _conv(channels, channels, (1, 5), padding=(0, 2), groups=channels),
                _conv(channels, channels, (1, 5), padding=(0, 4), dilation=(1, 2), groups=channels),
            ])
            self.direction_logits = nn.Parameter(torch.zeros(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vertical = x.mean(dim=3, keepdim=True)
        horizontal = x.mean(dim=2, keepdim=True)
        if self.deploy:
            vertical_response = self.vertical(vertical)
            horizontal_response = self.horizontal(horizontal)
        else:
            direction_weights = self.direction_logits.softmax(dim=0)
            vertical_response = direction_weights[0] * (self.vertical[0](vertical) + self.vertical[1](vertical))
            horizontal_response = direction_weights[1] * (
                self.horizontal[0](horizontal) + self.horizontal[1](horizontal)
            )
        return x * (vertical_response + horizontal_response).sigmoid()

    @torch.no_grad()
    def switch_to_deploy(self):
        """Fold each direction's dilated branches, BNs and softmax weight into one strip."""
        if self.deploy:
            return self

        direction_weights = self.direction_logits.softmax(dim=0)
        vertical = _merge_strips(self.vertical, direction_weights[0], vertical=True)
        horizontal = _merge_strips(self.horizontal, direction_weights[1], vertical=False)
        self.vertical, self.horizontal = vertical, horizontal
        del self.direction_logits
        self.deploy = True
        return self.train(self.training)


class UnifiedRepStage(nn.Module):
    """Chain local refinement blocks and direction attention inside a stage residual."""

    def __init__(self, channels: int, depth: int = 2, ratio: float = 0.5, mlp_ratio: float = 2.0, deploy: bool = False):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least one")
        self.blocks = nn.Sequential(*(PCRepDiff(channels, ratio, mlp_ratio, deploy=deploy) for _ in range(depth)))
        self.attention = RepDA(channels, deploy=deploy)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attention(self.blocks(x))

    def switch_to_deploy(self):
        """Convert both the local refinement blocks and the direction attention in place."""
        for block in self.blocks:
            block.switch_to_deploy()
        self.attention.switch_to_deploy()
        return self
