"""Local Edge Guidance (LEG) module.

The Gaussian and Scharr kernels are fixed by default, move automatically
with the model, and can optionally be made learnable.
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def autopad(k, p=None, d=1):
    """Return padding that preserves the spatial resolution."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [
            d * (x - 1) + 1 for x in k
        ]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


def drop_path(
    x: Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
) -> Tensor:
    """Drop complete residual paths independently for each sample."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(
        shape, dtype=x.dtype, device=x.device
    )
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        return drop_path(x, self.drop_prob, self.training)


class Conv(nn.Module):
    """Conv2d + BatchNorm2d + activation."""

    default_act = nn.SiLU()

    def __init__(
        self,
        c1: int,
        c2: int,
        k=1,
        s=1,
        p=None,
        g=1,
        d=1,
        act=True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            c1,
            c2,
            k,
            s,
            autopad(k, p, d),
            groups=g,
            dilation=d,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = (
            self.default_act
            if act is True
            else act
            if isinstance(act, nn.Module)
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x: Tensor) -> Tensor:
        return self.act(self.conv(x))


class Conv_Extra(nn.Module):
    def __init__(self, channel: int):
        super().__init__()
        hidden = min(64, channel)
        self.block = nn.Sequential(
            Conv(channel, hidden, 1),
            Conv(hidden, hidden, 3),
            Conv(hidden, channel, 1, act=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class Scharr(nn.Module):
    """Depthwise Scharr edge extractor."""

    def __init__(
        self,
        channel: int,
        feature_extra: bool = True,
        learnable_filter: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.channel = int(channel)
        self.feature_extra = bool(feature_extra)
        self.eps = float(eps)

        scharr_x = torch.tensor(
            [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        scharr_y = torch.tensor(
            [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        kernel_x = scharr_x.repeat(channel, 1, 1, 1)
        kernel_y = scharr_y.repeat(channel, 1, 1, 1)

        if learnable_filter:
            self.kernel_x = nn.Parameter(kernel_x)
            self.kernel_y = nn.Parameter(kernel_y)
        else:
            self.register_buffer("kernel_x", kernel_x, persistent=True)
            self.register_buffer("kernel_y", kernel_y, persistent=True)

        self.norm = nn.BatchNorm2d(channel)
        self.conv_extra = Conv_Extra(channel) if feature_extra else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        edges_x = F.conv2d(
            x, self.kernel_x, padding=1, groups=self.channel
        )
        edges_y = F.conv2d(
            x, self.kernel_y, padding=1, groups=self.channel
        )
        edge = torch.sqrt(
            edges_x.square() + edges_y.square() + self.eps
        )
        edge = self.norm(edge)
        if self.feature_extra:
            return self.conv_extra(x + edge)
        return edge


class Gaussian(nn.Module):
    """Depthwise Gaussian smoothing branch."""

    def __init__(
        self,
        dim: int,
        size: int,
        sigma: float,
        feature_extra: bool = True,
        learnable_filter: bool = False,
    ):
        super().__init__()
        if size <= 0 or size % 2 == 0:
            raise ValueError("Gaussian kernel size must be a positive odd integer.")
        if sigma <= 0:
            raise ValueError("Gaussian sigma must be positive.")

        self.dim = int(dim)
        self.size = int(size)
        self.feature_extra = bool(feature_extra)

        kernel = self.gaussian_kernel(size, sigma).repeat(dim, 1, 1, 1)
        if learnable_filter:
            self.kernel = nn.Parameter(kernel)
        else:
            self.register_buffer("kernel", kernel, persistent=True)

        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.SiLU()
        self.conv_extra = Conv_Extra(dim) if feature_extra else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        smoothed = F.conv2d(
            x,
            self.kernel,
            stride=1,
            padding=self.size // 2,
            groups=self.dim,
        )
        gaussian = self.act(self.norm(smoothed))
        if self.feature_extra:
            return self.conv_extra(x + gaussian)
        return gaussian

    @staticmethod
    def gaussian_kernel(size: int, sigma: float) -> Tensor:
        radius = size // 2
        coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        kernel = torch.exp(-(xx.square() + yy.square()) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, size, size)


class DRFD(nn.Module):
    """Original DRFD block retained for compatibility."""

    def __init__(self, dim: int):
        super().__init__()
        self.outdim = dim * 2
        self.conv = nn.Conv2d(
            dim, dim * 2, kernel_size=3, stride=1, padding=1, groups=dim
        )
        self.conv_c = nn.Conv2d(
            dim * 2,
            dim * 2,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=dim * 2,
        )
        self.act_c = nn.SiLU()
        self.norm_c = nn.BatchNorm2d(dim * 2)
        self.max_m = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.norm_m = nn.BatchNorm2d(dim * 2)
        self.fusion = nn.Conv2d(dim * 4, self.outdim, kernel_size=1)
        self.gaussian = Gaussian(
            self.outdim, 5, 0.5, feature_extra=False
        )
        self.norm_g = nn.BatchNorm2d(self.outdim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        x = self.norm_g(x + self.gaussian(x))
        max_branch = self.norm_m(self.max_m(x))
        conv_branch = self.norm_c(self.act_c(self.conv_c(x)))
        return self.fusion(torch.cat([conv_branch, max_branch], dim=1))


class LFEA(nn.Module):
    """Local feature enhancement and channel attention."""

    def __init__(self, channel: int, lightweight: bool = True):
        super().__init__()
        t = int(abs((math.log(channel, 2) + 1) / 2))
        kernel_size = t if t % 2 else t + 1

        if lightweight:
            self.conv2d = nn.Sequential(
                Conv(channel, channel, 3, g=channel),
                Conv(channel, channel, 1),
            )
        else:
            self.conv2d = Conv(channel, channel, 3)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(
            1,
            1,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()
        self.norm = nn.BatchNorm2d(channel)

    def forward(self, content: Tensor, attention: Tensor) -> Tensor:
        attention = content * attention + content
        attention = self.conv2d(attention)
        weight = self.avg_pool(attention)
        weight = self.conv1d(
            weight.squeeze(-1).transpose(-1, -2)
        ).transpose(-1, -2).unsqueeze(-1)
        weight = self.sigmoid(weight)
        return self.norm(content + attention * weight)


class RGE_Branch(nn.Module):
    """RGE branch: Scharr-guided local feature enhancement."""

    def __init__(
        self,
        dim: int,
        lightweight: bool = True,
        learnable_filter: bool = False,
    ):
        super().__init__()
        self.guidance = Scharr(
            dim,
            feature_extra=True,
            learnable_filter=learnable_filter,
        )
        self.lfea = LFEA(dim, lightweight=lightweight)

    def forward(self, x: Tensor) -> Tensor:
        guidance = self.guidance(x)
        return self.lfea(x, guidance)


class GME_Branch(nn.Module):
    """GME branch: Gaussian-guided local feature enhancement."""

    def __init__(
        self,
        dim: int,
        lightweight: bool = True,
        learnable_filter: bool = False,
    ):
        super().__init__()
        self.guidance = Gaussian(
            dim,
            5,
            1.0,
            feature_extra=True,
            learnable_filter=learnable_filter,
        )
        self.lfea = LFEA(dim, lightweight=lightweight)

    def forward(self, x: Tensor) -> Tensor:
        guidance = self.guidance(x)
        return self.lfea(x, guidance)


class LEG_Module(nn.Module):
    """Command-switchable RGE/GME ablation block.

    gaussian:
        Gaussian guidance only: x + Gaussian(x)
    gaussian_droppath:
        Gaussian guidance + DropPath: x + DropPath(Gaussian(x))
    gme:
        Full GME branch + MLP + norm + DropPath + residual.
    rge:
        Full RGE branch + MLP + norm + DropPath + residual.
    parallel:
        RGE and GME receive the same x independently and are fused.
    legacy:
        --leg_stage 0 -> rge; --leg_stage 1 -> gme.
    """

    def __init__(
        self,
        dim: int,
        stage: int = 1,
        mlp_ratio: float = 2.0,
        drop_path: float = 0.1,
        lightweight: bool = True,
        learnable_filter: bool = False,
        mode: str = "parallel",
        fusion: str = "concat",
    ):
        super().__init__()
        if dim <= 0:
            raise ValueError("LEG dim must be positive.")
        if stage not in (0, 1):
            raise ValueError("LEG stage must be 0 (RGE) or 1 (GME).")

        mode = str(mode).lower()
        valid_modes = (
            "gaussian",
            "gaussian_droppath",
            "gme",
            "rge",
            "parallel",
            "legacy",
        )
        if mode not in valid_modes:
            raise ValueError(
                f"LEG mode must be one of {valid_modes}, got {mode!r}."
            )
        if mode == "legacy":
            mode = "rge" if stage == 0 else "gme"

        fusion = str(fusion).lower()
        if fusion not in ("concat", "sum", "gated"):
            raise ValueError("LEG fusion must be concat, sum, or gated.")

        self.dim = int(dim)
        self.mode = mode
        self.fusion_mode = fusion
        self.drop_path = (
            DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )

        self.gaussian_guidance = (
            Gaussian(
                dim,
                5,
                1.0,
                feature_extra=False,
                learnable_filter=learnable_filter,
            )
            if mode in ("gaussian", "gaussian_droppath")
            else None
        )

        self.rge = (
            RGE_Branch(
                dim,
                lightweight=lightweight,
                learnable_filter=learnable_filter,
            )
            if mode in ("rge", "parallel")
            else None
        )
        self.gme = (
            GME_Branch(
                dim,
                lightweight=lightweight,
                learnable_filter=learnable_filter,
            )
            if mode in ("gme", "parallel")
            else None
        )

        if mode == "parallel" and fusion == "concat":
            self.fusion = nn.Conv2d(
                dim * 2, dim, kernel_size=1, stride=1, padding=0, bias=False
            )
        else:
            self.fusion = nn.Identity()

        if mode == "parallel" and fusion == "gated":
            self.branch_logits = nn.Parameter(torch.zeros(2))
        else:
            self.register_parameter("branch_logits", None)

        if mode in ("gme", "rge", "parallel"):
            hidden_dim = max(1, int(dim * mlp_ratio))
            self.mlp = nn.Sequential(
                Conv(dim, hidden_dim, 1),
                nn.Conv2d(hidden_dim, dim, 1, bias=False),
            )
            self.norm = nn.BatchNorm2d(dim)
            nn.init.zeros_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)
        else:
            self.mlp = None
            self.norm = None

    def _parallel_fuse(self, rge_feature: Tensor, gme_feature: Tensor) -> Tensor:
        if self.fusion_mode == "concat":
            return self.fusion(torch.cat([rge_feature, gme_feature], dim=1))
        if self.fusion_mode == "sum":
            return 0.5 * (rge_feature + gme_feature)
        weights = torch.softmax(self.branch_logits, dim=0)
        return weights[0] * rge_feature + weights[1] * gme_feature

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"LEG expects [N,C,H,W], but received shape {tuple(x.shape)}."
            )

        if self.mode == "gaussian":
            return x + self.gaussian_guidance(x)

        if self.mode == "gaussian_droppath":
            return x + self.drop_path(self.gaussian_guidance(x))

        if self.mode == "rge":
            enhanced = self.rge(x)
        elif self.mode == "gme":
            enhanced = self.gme(x)
        else:
            rge_feature = self.rge(x)
            gme_feature = self.gme(x)
            enhanced = self._parallel_fuse(rge_feature, gme_feature)

        branch = self.norm(self.mlp(enhanced))
        return x + self.drop_path(branch)


if __name__ == "__main__":
    for mode in (
        "gaussian",
        "gaussian_droppath",
        "gme",
        "rge",
        "parallel",
    ):
        model = LEG_Module(dim=32, mode=mode, fusion="concat", drop_path=0.1)
        sample = torch.randn(2, 32, 7, 7, requires_grad=True)
        output = model(sample)
        output.mean().backward()
        assert output.shape == sample.shape
        assert torch.isfinite(sample.grad).all()
        print(
            f"LEG mode={mode}: input={tuple(sample.shape)}, "
            f"output={tuple(output.shape)}, gradient_finite=True"
        )
