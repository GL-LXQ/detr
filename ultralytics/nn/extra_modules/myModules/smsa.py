import typing as t

import torch
import torch.nn as nn

__all__ = ["SMSA"]


class SMSA(nn.Module):
    """Shareable Multi‑semantic Spatial Attention (SMSA).

    This module is extracted from the original *SCSA* block and **only** keeps the
    spatial‑attention branch. It receives a feature map *x* (B × C × H × W) and
    returns a **spatial attention weight** *mask* of the *same* shape, without
    applying the weight to *x*. You can multiply the returned mask with any
    feature map outside this module, e.g. when building a *low‑level → high‑level*
    guidance block.
    """

    def __init__(
        self,
        dim: int,
        group_kernel_sizes: t.List[int] | None = None,
        gate_layer: str = "sigmoid",
    ):  # noqa: D401 – simple signature
        super().__init__()
        if group_kernel_sizes is None:
            group_kernel_sizes = [3, 5, 7, 9]
        assert dim % 4 == 0, "Input channel dimension must be divisible by 4."
        self.dim = dim
        self.group_chans = group_chans = dim // 4

        # four depth‑wise 1‑D convs shared across channels
        self.local_dwc = nn.Conv1d(group_chans, group_chans, kernel_size=group_kernel_sizes[0],
                                   padding=group_kernel_sizes[0] // 2, groups=group_chans)
        self.global_dwc_s = nn.Conv1d(group_chans, group_chans, kernel_size=group_kernel_sizes[1],
                                      padding=group_kernel_sizes[1] // 2, groups=group_chans)
        self.global_dwc_m = nn.Conv1d(group_chans, group_chans, kernel_size=group_kernel_sizes[2],
                                      padding=group_kernel_sizes[2] // 2, groups=group_chans)
        self.global_dwc_l = nn.Conv1d(group_chans, group_chans, kernel_size=group_kernel_sizes[3],
                                      padding=group_kernel_sizes[3] // 2, groups=group_chans)

        self.norm_h = nn.GroupNorm(4, dim)
        self.norm_w = nn.GroupNorm(4, dim)
        self.sa_gate = nn.Softmax(dim=2) if gate_layer == "softmax" else nn.Sigmoid()

    # ---------------------------------------------------------------------
    # Forward
    # ---------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial attention weight (same size as *x*).

        Args:
            x (Tensor): shape (B, C, H, W).

        Returns:
            Tensor: **mask** of shape (B, C, H, W). Must be multiplied outside
            by the caller:  `x_enhanced = x * mask`.
        """
        b, c, h, w = x.shape

        # 1. Mean‑pool along W and H to get two 1‑D feature maps
        x_h = x.mean(dim=3)  # (B, C, H)
        x_w = x.mean(dim=2)  # (B, C, W)

        # 2. Split channels into 4 groups (local + 3 global scales)
        l_x_h, g_x_h_s, g_x_h_m, g_x_h_l = torch.split(x_h, self.group_chans, dim=1)
        l_x_w, g_x_w_s, g_x_w_m, g_x_w_l = torch.split(x_w, self.group_chans, dim=1)

        # 3. Depth‑wise 1‑D convolutions (multi‑scale)
        f_h = torch.cat([
            self.local_dwc(l_x_h),
            self.global_dwc_s(g_x_h_s),
            self.global_dwc_m(g_x_h_m),
            self.global_dwc_l(g_x_h_l),
        ], dim=1)  # (B, C, H)
        f_w = torch.cat([
            self.local_dwc(l_x_w),
            self.global_dwc_s(g_x_w_s),
            self.global_dwc_m(g_x_w_m),
            self.global_dwc_l(g_x_w_l),
        ], dim=1)  # (B, C, W)

        # 4. GroupNorm + gate (Sigmoid / Softmax)
        x_h_attn = self.sa_gate(self.norm_h(f_h)).view(b, c, h, 1)  # (B,C,H,1)
        x_w_attn = self.sa_gate(self.norm_w(f_w)).view(b, c, 1, w)  # (B,C,1,W)

        # 5. Spatial attention weight (broadcast multiply outside)
        mask = x_h_attn * x_w_attn  # (B, C, H, W)
        return mask


if __name__ == "__main__":  # simple sanity check
    inp = torch.randn(2, 128, 32, 32)
    smsa = SMSA(dim=128)
    attn_mask = smsa(inp)
    print(attn_mask.shape)  # -> (2, 128, 32, 32)
