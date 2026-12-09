# fpn_carafe.py
# Author: OpenMMLab (heavily simplified for Ultralytics)
# License: Apache 2.0

import torch
import torch.nn as nn
from torch.nn.init import xavier_uniform_

from mmcv.cnn import ConvModule, build_upsample_layer
from mmcv.ops.carafe import CARAFEPack                     # CUDA 上采样核

# --------------------------------------------------------------------------- #
#   FPN + CARAFE（无 mmdet / mmengine 依赖版）
# --------------------------------------------------------------------------- #
class FPN_CARAFE(nn.Module):
    r"""Feature Pyramid Network with CARAFE upsampling.

    Args:
        in_channels (list[int]):  backbone 每层输出通道数
        out_channels (int):       所有金字塔层统一输出通道
        num_outs (int):           最终输出层数 (P3~P7 → 5 等)
        start_level (int):        从 backbone 哪一层开始抽特征
        end_level   (int):        backbone 最后一层索引，-1 表示取到最后
        norm_cfg / act_cfg / order:  直接透传给 mmcv.cnn.ConvModule
        upsample_cfg (dict):      参见 CARAFE / pixel_shuffle / deconv 等
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        num_outs,
        start_level=0,
        end_level=-1,
        norm_cfg=None,
        act_cfg=None,
        order=('conv', 'norm', 'act'),
        upsample_cfg=dict(
            type='carafe',
            up_kernel=5,
            up_group=1,
            encoder_kernel=3,
            encoder_dilation=1),
    ):
        super().__init__()
        assert isinstance(in_channels, (list, tuple))
        self.in_channels      = in_channels
        self.out_channels     = out_channels
        self.num_ins          = len(in_channels)
        self.num_outs         = num_outs
        self.start_level      = start_level
        self.norm_cfg         = norm_cfg
        self.act_cfg          = act_cfg
        self.order            = order
        self.with_bias        = norm_cfg is None

        # -------------- upsample 配置 -----------------
        self.upsample_cfg = upsample_cfg.copy() if upsample_cfg else dict(type=None)
        self.upsample     = self.upsample_cfg.get('type', None)

        if self.upsample in ('deconv', 'pixel_shuffle'):
            assert 'upsample_kernel' in self.upsample_cfg
            self.upsample_kernel = self.upsample_cfg.pop('upsample_kernel')

        # -------------- level 相关 --------------------
        if end_level == -1 or end_level == self.num_ins - 1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= (self.num_ins - start_level)
        else:
            self.backbone_end_level = end_level + 1
            assert end_level < self.num_ins
            assert num_outs == (end_level - start_level + 1)

        # ------------------------------------------------------------------ #
        # 构建 lateral、fpn conv 以及 upsample 模块
        # ------------------------------------------------------------------ #
        self.lateral_convs   = nn.ModuleList()
        self.fpn_convs       = nn.ModuleList()
        self.upsample_layers = nn.ModuleList()

        for i in range(self.start_level, self.backbone_end_level):
            # 1×1 -> out_channels
            l_conv = ConvModule(
                in_channels[i],
                out_channels,
                kernel_size=1,
                norm_cfg=norm_cfg,
                bias=self.with_bias,
                act_cfg=act_cfg,
                inplace=False,
                order=self.order
            )
            # 3×3 same conv
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                norm_cfg=norm_cfg,
                bias=self.with_bias,
                act_cfg=act_cfg,
                inplace=False,
                order=self.order
            )
            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

            # 顶-下采样（最后一层不需要）
            if i != self.backbone_end_level - 1:
                up_cfg = self._build_single_upsample_cfg(out_channels)
                self.upsample_layers.append(build_upsample_layer(up_cfg))

        # 若需要额外 P6/P7
        extra_levels = num_outs - (self.backbone_end_level - self.start_level)
        for i in range(extra_levels):
            in_c = in_channels[self.backbone_end_level - 1] if i == 0 else out_channels
            extra_l_conv = ConvModule(
                in_c,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_cfg=norm_cfg,
                bias=self.with_bias,
                act_cfg=act_cfg,
                inplace=False,
                order=self.order
            )
            self.lateral_convs.append(extra_l_conv)
            # upsample 层与前面一一对应
            self.upsample_layers.append(build_upsample_layer(self._build_single_upsample_cfg(out_channels)))
            self.fpn_convs.append(
                ConvModule(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    norm_cfg=norm_cfg,
                    bias=self.with_bias,
                    act_cfg=act_cfg,
                    inplace=False,
                    order=self.order
                )
            )

        # ------------------------------------------------------------------ #
        # 初始化
        # ------------------------------------------------------------------ #
        self._init_weights()

    # ------------------------------ util ------------------------------
    def _build_single_upsample_cfg(self, out_channels):
        """根据 self.upsample 构造单个上采样层 cfg."""
        cfg = self.upsample_cfg.copy()
        cfg['type'] = self.upsample
        if self.upsample == 'deconv':
            cfg.update(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=self.upsample_kernel,
                stride=2,
                padding=(self.upsample_kernel - 1) // 2,
                output_padding=(self.upsample_kernel - 1) // 2,
            )
        elif self.upsample == 'pixel_shuffle':
            cfg.update(
                in_channels=out_channels,
                out_channels=out_channels,
                scale_factor=2,
                upsample_kernel=self.upsample_kernel,
            )
        elif self.upsample == 'carafe':
            cfg.update(channels=out_channels, scale_factor=2)
        else:  # nearest / bilinear / None
            align_corners = None if self.upsample == 'nearest' else False
            cfg.update(scale_factor=2, mode=self.upsample, align_corners=align_corners)
        return cfg

    def _init_weights(self):
        """简单 Xavier 初始化；CARAFE 自带 init_weights()."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                xavier_uniform_(m.weight)
            if isinstance(m, CARAFEPack):
                m.init_weights()

    @staticmethod
    def _slice_as(src, dst):
        """把 src 裁剪到与 dst 一致 (HW)."""
        H, W = dst.size(2), dst.size(3)
        return src if (src.size(2) == H and src.size(3) == W) else src[:, :, :H, :W]

    # ------------------------------ forward ------------------------------
    def forward(self, inputs):
        assert len(inputs) == len(self.in_channels)

        # --- 1) build laterals ---
        laterals = []
        for i, l_conv in enumerate(self.lateral_convs):
            if i < (self.backbone_end_level - self.start_level):
                feat = inputs[self.start_level + i]
            else:  # 对于额外层，用前一层特征继续下采样
                feat = laterals[-1]
            laterals.append(l_conv(feat))

        # --- 2) top-down fusion ---
        for i in range(len(laterals) - 1, 0, -1):
            up_feat = self.upsample_layers[i - 1](laterals[i]) if self.upsample else laterals[i]
            laterals[i - 1] = laterals[i - 1] + self._slice_as(up_feat, laterals[i - 1])

        # --- 3) output conv ---
        outs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]
        return tuple(outs)

