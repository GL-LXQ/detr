import torch
import torch.nn as nn
from mmcv.cnn import ConvModule


# class CAA(nn.Module):
#     def __init__(self, channels, h=11, v=11):
#         super().__init__()
#         self.avg_pool = nn.AvgPool2d(7, 1, 3)
#         self.conv1 = ConvModule(channels, channels, 1, 1, 0,
#                                 norm_cfg=dict(type='BN'),
#                                 act_cfg=dict(type='SiLU'))
#         self.h_conv = ConvModule(channels, channels, (1, h), 1,
#                                  (0, h//2), groups=channels,
#                                  norm_cfg=None, act_cfg=None)
#         self.v_conv = ConvModule(channels, channels, (v, 1), 1,
#                                  (v//2, 0), groups=channels,
#                                  norm_cfg=None, act_cfg=None)
#         self.conv2 = ConvModule(channels, channels, 1, 1, 0,
#                                 norm_cfg=dict(type='BN'),
#                                 act_cfg=dict(type='SiLU'))
#         self.act = nn.Sigmoid()

#     def forward(self, x):
#         w = self.act(self.conv2(self.v_conv(self.h_conv(self.conv1(self.avg_pool(x))))))
#         return w         # 权重 (B,1,H,W) 或 return x * w

class CAA(nn.Module):
    """
    Criss-Cross Attention Adapter
    支持 flag=True  → 返回加权特征
           flag=False → 返回注意力权重
    """
    def __init__(self, channels, h=11, v=11, flag=True):
        super().__init__()
        self.flag = flag

        self.avg_pool = nn.AvgPool2d(7, 1, 3)
        self.conv1 = ConvModule(
            channels, channels, 1, 1, 0,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='SiLU')
        )
        self.h_conv = ConvModule(
            channels, channels, (1, h), 1, (0, h//2),
            groups=channels, norm_cfg=None, act_cfg=None
        )
        self.v_conv = ConvModule(
            channels, channels, (v, 1), 1, (v//2, 0),
            groups=channels, norm_cfg=None, act_cfg=None
        )
        self.conv2 = ConvModule(
            channels, channels, 1, 1, 0,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='SiLU')
        )
        self.act = nn.Sigmoid()

    def forward(self, x):
        w = self.act(self.conv2(
            self.v_conv(self.h_conv(self.conv1(self.avg_pool(x))))
        ))                       # (B, C, H, W)  → 可当作通道共享的空间注意力
        return x * w if self.flag else w