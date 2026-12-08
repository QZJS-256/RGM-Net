# Utils/SHADE.py
# -*- coding: utf-8 -*-
"""
SHADE-style density-preserving regularization for SefMIC
--------------------------------------------------------
This module provides:
1) SHADEDensityLoss: compute a density-connectivity preserving loss on instance features.
2) SHADEController: lightweight controller to reduce compute frequency and support warmup.

"""

import numpy as np
import torch
import torch.nn as nn


try:
    from .dctree import DCTree   # 优先：同目录相对导入
except Exception:
    from Utils.dctree import DCTree  # 兜底：绝对导入




def _pairwise_squared_euclidean(x: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise squared Euclidean distance matrix.

    Args:
        x: Tensor, shape [N, D]

    Returns:
        dist2: Tensor, shape [N, N]
    """
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2a·b
    x2 = torch.sum(x * x, dim=1, keepdim=True)          # [N,1]
    dist2 = x2 + x2.t() - 2.0 * (x @ x.t())            # [N,N]
    dist2 = torch.clamp(dist2, min=0.0)                # 数值稳定，避免微小负值
    return dist2


class SHADEDensityLoss(nn.Module):
    """
    SHADE-like density distance preserving loss.

    Core idea:
        Use DCTree-generated density-connected distance matrix (dc_distances)
        as target structure, and force embedding Euclidean distances to match it.

    Loss:
        L = mean( ( ||z_i-z_j||^2 - dc(i,j)^2 )^2 ) * loss_weight
    """

    def __init__(
        self,
        min_points: int = 5,
        loss_weight: float = 0.05,
        detach_dc_input: bool = True,
        use_squared_dc: bool = True,
        eps: float = 1e-12,
    ):
        """
        Args:
            min_points: DCTree min_points parameter.
            loss_weight: weight for this density regularization.
            detach_dc_input: if True, dc target matrix is computed on detached features.
            use_squared_dc: if True, use dc^2 to align with squared euclidean.
            eps: numerical epsilon.
        """
        super().__init__()
        self.min_points = int(min_points)
        self.loss_weight = float(loss_weight)
        self.detach_dc_input = bool(detach_dc_input)
        self.use_squared_dc = bool(use_squared_dc)
        self.eps = float(eps)

    @torch.no_grad()
    def _dc_distance_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """
        Build density-connected distance matrix via DCTree.

        Args:
            x: Tensor [N, D]

        Returns:
            dc: Tensor [N, N], same device/dtype as x
        """
        x_np = x.detach().float().cpu().numpy()

        n = x_np.shape[0]
        # min_points 必须合法
        # DCTree内部通常要求 min_points >= 2 且 < n
        if n <= 2:
            dc = np.zeros((n, n), dtype=np.float32)
            return torch.from_numpy(dc).to(x.device, dtype=x.dtype)

        mp = min(max(2, self.min_points), n - 1)

        # 构建DCTree并取dc距离
        dc_tree = DCTree(x_np, min_points=mp)
        dc = dc_tree.dc_distances()  # numpy [N,N]

        # NaN/Inf 防护
        dc = np.nan_to_num(dc, nan=0.0, posinf=1e6, neginf=0.0).astype(np.float32)

        dc_t = torch.from_numpy(dc).to(x.device, dtype=x.dtype)
        if self.use_squared_dc:
            dc_t = dc_t * dc_t
        return dc_t

    def forward(self, inst_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inst_features: instance feature tensor [N, D]

        Returns:
            scalar loss tensor
        """
        if inst_features is None:
            return torch.tensor(0.0, device='cpu')

        if inst_features.ndim != 2:
            raise ValueError(f"[SHADEDensityLoss] inst_features must be [N,D], got {tuple(inst_features.shape)}")

        n = inst_features.shape[0]
        device = inst_features.device
        dtype = inst_features.dtype

        # 样本过少时跳过，防止DCTree不稳定/无意义
        if n <= max(2, self.min_points):
            return torch.zeros([], device=device, dtype=dtype)

        # dc target matrix（不反传）
        x_for_dc = inst_features.detach() if self.detach_dc_input else inst_features
        dc_d2 = self._dc_distance_matrix(x_for_dc)  # [N,N]

        # embedding distance（反传）
        eu_d2 = _pairwise_squared_euclidean(inst_features)  # [N,N]

        # MSE
        diff = eu_d2 - dc_d2
        loss = torch.mean(diff * diff)

        # 安全保护
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.zeros([], device=device, dtype=dtype)

        return loss * self.loss_weight


class SHADEController:
    """
    A lightweight controller to decide whether to compute SHADE loss.
    Useful because DCTree can be expensive.

    Example:
        ctrl = SHADEController(enabled=True, interval=2, warmup_epochs=5)
        if ctrl.should_compute(epoch_idx):
            loss_shade = shade_loss_fn(features)
    """

    def __init__(self, enabled=True, interval=1, warmup_epochs=0):
        self.enabled = bool(enabled)
        self.interval = max(1, int(interval))
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.global_step = 0

    def reset(self):
        self.global_step = 0

    def should_compute(self, epoch_idx: int) -> bool:
        """
        Args:
            epoch_idx: current epoch index (0-based)

        Returns:
            bool
        """
        if not self.enabled:
            self.global_step += 1
            return False

        if int(epoch_idx) < self.warmup_epochs:
            self.global_step += 1
            return False

        flag = (self.global_step % self.interval == 0)
        self.global_step += 1
        return flag
