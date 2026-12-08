"""SefMIC model modules with the LEG feature block."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from Models.RGM.RGM import LEG_Module



def _make_classifier(base_model: nn.Module, class_num: int) -> nn.Module:
    """Return a classifier with output dimension class_num."""
    if class_num not in (2, 3, 4, 5):
        raise ValueError("class_num must be one of 2, 3, 4, or 5.")
    feature_dim = int(getattr(base_model, "num_features", 768))
    existing_head = getattr(base_model, "head", None)
    if (
        existing_head is not None
        and getattr(existing_head, "out_features", None) == class_num
    ):
        return existing_head
    return nn.Linear(feature_dim, class_num)


class Sef_Cluster(nn.Module):
    """Small differentiable weighted-distance k-means helper.

    Cluster assignments are discrete and are therefore computed without
    gradients. The adaptive feature weights remain trainable through the
    subsequent distance-rate calculation in the SefMIC head.
    """

    def __init__(
        self,
        k_nums: int = 3,
        sel_dis: str = "liad",
        train_iters: int = 50,
        p: float = 1.0,
        feature_lens: int = 768,
        eps: float = 1e-6,
        sparsity_lambda: float = 1e-4,
    ):
        super().__init__()
        if k_nums <= 0:
            raise ValueError("k_nums must be positive.")
        if train_iters <= 0:
            raise ValueError("train_iters must be positive.")
        self.k_nums = int(k_nums)
        self.sel_dis = sel_dis
        self.train_iters = int(train_iters)
        self.p = float(p)
        self.feature_lens = int(feature_lens)
        self.eps = float(eps)
        self.sparsity_lambda = float(sparsity_lambda)

        # A vector is sufficient because the original matrix was intended
        # to be diagonal. This avoids a dense 768x768 exponential matrix.
        self.inst_adapt_w = nn.Parameter(torch.ones(self.feature_lens))

    def positive_weights(self) -> torch.Tensor:
        return F.softplus(self.inst_adapt_w) + self.eps

    def sparsity_loss(self) -> torch.Tensor:
        return self.sparsity_lambda * self.inst_adapt_w.abs().mean()

    def instance_adaptive_distance(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        delta = (x - y).reshape(-1)
        if delta.numel() != self.feature_lens:
            raise ValueError(
                f"Expected {self.feature_lens} features, got {delta.numel()}."
            )
        value = (delta.square() * self.positive_weights()).sum()
        return torch.sqrt(value + self.eps)

    def instance_adaptive_distance_mat_ver(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        delta = x - y.reshape(1, -1)
        value = delta.square() * self.positive_weights().reshape(1, -1)
        return torch.sqrt(value.sum(dim=1) + self.eps).unsqueeze(1)

    @staticmethod
    def l2_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm((x - y).reshape(-1), ord=2)

    @staticmethod
    def l2_distance_mat_ver(
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        return torch.linalg.vector_norm(
            x - y.reshape(1, -1), ord=2, dim=1
        ).unsqueeze(1)

    @staticmethod
    def l1_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.abs(x - y).sum()

    @staticmethod
    def lmax_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.abs(x - y).max()

    @staticmethod
    def lp_distance(
        x: torch.Tensor,
        y: torch.Tensor,
        p: float,
    ) -> torch.Tensor:
        return torch.linalg.vector_norm((x - y).reshape(-1), ord=p)

    def _initial_centres(
        self,
        x: torch.Tensor,
        k_eff: int,
    ) -> torch.Tensor:
        if self.training:
            order = torch.randperm(x.shape[0], device=x.device)[:k_eff]
        else:
            order = torch.linspace(
                0,
                x.shape[0] - 1,
                steps=k_eff,
                device=x.device,
            ).round().long()
        return x[order].clone()

    def _distance_matrix(
        self,
        x: torch.Tensor,
        centres: torch.Tensor,
    ) -> torch.Tensor:
        delta = x[:, None, :] - centres[None, :, :]
        if self.sel_dis == "liad":
            weights = self.positive_weights().detach().view(1, 1, -1)
            return torch.sqrt(
                (delta.square() * weights).sum(dim=-1) + self.eps
            )
        if self.sel_dis == "l2":
            return torch.linalg.vector_norm(delta, ord=2, dim=-1)
        raise ValueError(
            f"Unsupported matrix distance mode: {self.sel_dis!r}."
        )

    def forward(self, x: torch.Tensor) -> Dict[str, List[int]]:
        if x.ndim != 2:
            raise ValueError(
                f"Sef_Cluster expects [N,D], got {tuple(x.shape)}."
            )
        if x.shape[1] != self.feature_lens:
            raise ValueError(
                f"Expected feature dimension {self.feature_lens}, "
                f"got {x.shape[1]}."
            )

        assigned = {str(i): [] for i in range(self.k_nums)}
        if x.shape[0] == 0:
            return assigned

        k_eff = min(self.k_nums, x.shape[0])
        with torch.no_grad():
            centres = self._initial_centres(x.detach(), k_eff)
            previous_assignment = None

            for _ in range(self.train_iters):
                distances = self._distance_matrix(x.detach(), centres)
                assignment = distances.argmin(dim=1)

                if (
                    previous_assignment is not None
                    and torch.equal(assignment, previous_assignment)
                ):
                    break
                previous_assignment = assignment

                new_centres = []
                for cluster_id in range(k_eff):
                    mask = assignment == cluster_id
                    if mask.any():
                        new_centres.append(x.detach()[mask].mean(dim=0))
                    else:
                        new_centres.append(centres[cluster_id])
                centres = torch.stack(new_centres, dim=0)

            for cluster_id in range(k_eff):
                indices = torch.nonzero(
                    assignment == cluster_id, as_tuple=False
                ).flatten()
                assigned[str(cluster_id)] = indices.cpu().tolist()

        return assigned


class SefMIC_Feature_Parallel_Kidney(nn.Module):
    """Swin-T feature extractor with an optional LEG block."""

    def __init__(
        self,
        base_model=None,
        use_leg: bool = True,
        leg_stage: int = 1,
        leg_drop_path: float = 0.1,
        leg_mlp_ratio: float = 2.0,
        leg_lightweight: bool = True,
        leg_learnable_filter: bool = False,
        leg_mode: str = "parallel",
        leg_fusion: str = "concat",
    ):
        super().__init__()
        if base_model is None:
            raise ValueError("base_model must be provided.")

        self.frozen_layers = nn.Sequential(
            base_model.patch_embed,
            base_model.pos_drop,
            base_model.layers[0].blocks[0],
            base_model.layers[0].blocks[1],
            base_model.layers[0].downsample,
            base_model.layers[1].blocks[0],
            base_model.layers[1].blocks[1],
            base_model.layers[1].downsample,
            base_model.layers[2].blocks[0],
            base_model.layers[2].blocks[1],
            base_model.layers[2].blocks[2],
            base_model.layers[2].blocks[3],
        )
        self.training_layers = nn.Sequential(
            base_model.layers[2].blocks[4],
            base_model.layers[2].blocks[5],
            base_model.layers[2].downsample,
            base_model.layers[3].blocks[0],
            base_model.layers[3].blocks[1],
            base_model.norm,
        )

        for parameter in self.frozen_layers.parameters():
            parameter.requires_grad_(False)

        feature_dim = getattr(base_model, "num_features", None)
        if feature_dim is None:
            normalized_shape = getattr(base_model.norm, "normalized_shape", None)
            if isinstance(normalized_shape, (tuple, list)):
                feature_dim = normalized_shape[0]
            else:
                feature_dim = normalized_shape
        if feature_dim is None:
            raise ValueError("Unable to infer the backbone feature dimension.")

        self.feature_dim = int(feature_dim)
        self.use_leg = bool(use_leg)
        self.leg_mode = str(leg_mode).lower()
        self.leg_fusion = str(leg_fusion).lower()
        self.leg = (
            LEG_Module(
                dim=self.feature_dim,
                stage=leg_stage,
                mlp_ratio=leg_mlp_ratio,
                drop_path=leg_drop_path,
                lightweight=leg_lightweight,
                learnable_filter=leg_learnable_filter,
                mode=leg_mode,
                fusion=leg_fusion,
            )
            if self.use_leg
            else nn.Identity()
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen layers must also remain in evaluation mode so dropout and
        # stochastic depth do not perturb their frozen representation.
        self.frozen_layers.eval()
        return self

    @staticmethod
    def _token_to_map(y: torch.Tensor):
        if y.ndim != 3:
            raise ValueError(
                f"Expected Swin tokens [B,L,C], got {tuple(y.shape)}."
            )
        batch, length, channels = y.shape
        height = math.isqrt(length)
        if height * height != length:
            raise ValueError(
                f"Token count L={length} is not a perfect square."
            )
        feature_map = y.reshape(
            batch, height, height, channels
        ).permute(0, 3, 1, 2).contiguous()
        return feature_map, height, height

    @staticmethod
    def _map_to_token(
        y_map: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        batch, channels, map_h, map_w = y_map.shape
        if (map_h, map_w) != (height, width):
            raise ValueError(
                "LEG changed the feature-map spatial resolution: "
                f"expected {(height, width)}, got {(map_h, map_w)}."
            )
        return y_map.permute(0, 2, 3, 1).contiguous().reshape(
            batch, height * width, channels
        )

    def training_func(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            y = self.frozen_layers(x)

        y = self.training_layers(y)
        if self.use_leg:
            y_map, height, width = self._token_to_map(y)
            y = self._map_to_token(self.leg(y_map), height, width)

        # Global token mean supports any valid square final token grid.
        return y.mean(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        con_l=None,
    ) -> torch.Tensor:
        return self.training_func(x)


class SefMIC_Head_Parallel(nn.Module):
    """SefMIC bag head with device-safe clustering."""

    def __init__(
        self,
        base_model=None,
        class_num: int = 3,
        batch_size: int = 2,
        bags_len: int = 1042,
        model_stats: str = "train",
        non_cluster_len: int = 5,
        dis_rate_lamda: float = 0.01,
        cluster_num: int = 3,
        sparsity_lambda: float = 1e-4,
    ):
        super().__init__()
        if base_model is None:
            raise ValueError("base_model must be provided.")

        feature_dim = int(getattr(base_model, "num_features", 768))
        self.class_num = int(class_num)
        self.head = _make_classifier(base_model, self.class_num)

        self.batch_size = batch_size
        self.bags_len = bags_len
        self.model_stats = model_stats
        self.non_cluster_len = int(non_cluster_len)
        self.dis_rate_lamda = float(dis_rate_lamda)
        self.feature_dim = feature_dim
        self.cluster_num = int(cluster_num)

        self.sef_cluster_block = Sef_Cluster(
            k_nums=self.cluster_num,
            sel_dis="liad",
            feature_lens=self.feature_dim,
            sparsity_lambda=sparsity_lambda,
        )

    @torch.no_grad()
    def interpretability_outputs(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return Results_codes-compatible instance-level outputs.

        The normal forward pass clusters all but the final target-guiding
        instances. This method preserves those cluster centres and then assigns
        the reserved target-guiding instances to their nearest valid centre, so
        every feature has one relation label and one distance value.
        """
        if x.ndim != 2 or x.shape[1] != self.feature_dim:
            raise ValueError(
                f"Head expects [N,{self.feature_dim}], got {tuple(x.shape)}."
            )
        if x.shape[0] == 0:
            raise ValueError("A bag must contain at least one instance.")

        if self.non_cluster_len > 0 and x.shape[0] > self.non_cluster_len:
            cluster_features = x[:-self.non_cluster_len]
            target_features = x[-self.non_cluster_len:]
        else:
            cluster_features = x
            target_features = x[:0]

        assigned_sets = self.sef_cluster_block(cluster_features)
        relations = torch.full(
            (x.shape[0],),
            fill_value=-1,
            dtype=torch.long,
            device=x.device,
        )
        distances = x.new_zeros(x.shape[0])
        centres = x.new_full(
            (self.cluster_num, self.feature_dim),
            float("nan"),
        )
        cluster_sizes = torch.zeros(
            self.cluster_num,
            dtype=torch.long,
            device=x.device,
        )

        valid_cluster_ids = []
        for cluster_id in range(self.cluster_num):
            indices = assigned_sets[str(cluster_id)]
            if not indices:
                continue
            index_tensor = torch.as_tensor(
                indices,
                device=x.device,
                dtype=torch.long,
            )
            centre = cluster_features[index_tensor].mean(dim=0)
            centres[cluster_id] = centre
            relations[index_tensor] = cluster_id
            distances[index_tensor] = (
                self.sef_cluster_block.instance_adaptive_distance_mat_ver(
                    cluster_features[index_tensor],
                    centre,
                ).squeeze(1)
            )
            cluster_sizes[cluster_id] = index_tensor.numel()
            valid_cluster_ids.append(cluster_id)

        if not valid_cluster_ids:
            raise RuntimeError("No valid instance cluster was produced.")

        if target_features.shape[0] > 0:
            valid_id_tensor = torch.as_tensor(
                valid_cluster_ids,
                device=x.device,
                dtype=torch.long,
            )
            valid_centres = centres[valid_id_tensor]
            target_distance_matrix = self.sef_cluster_block._distance_matrix(
                target_features,
                valid_centres,
            )
            nearest_local = target_distance_matrix.argmin(dim=1)
            target_cluster_ids = valid_id_tensor[nearest_local]
            target_distances = target_distance_matrix.gather(
                1,
                nearest_local.unsqueeze(1),
            ).squeeze(1)

            target_start = cluster_features.shape[0]
            relations[target_start:] = target_cluster_ids
            distances[target_start:] = target_distances
            for cluster_id in valid_cluster_ids:
                cluster_sizes[cluster_id] += (
                    target_cluster_ids == cluster_id
                ).sum()

        if torch.any(relations < 0):
            raise RuntimeError(
                "Some instances did not receive a cluster label."
            )

        return {
            "relations": relations.unsqueeze(0),
            "distances": distances,
            "centres": centres,
            "cluster_sizes": cluster_sizes,
        }

    def forward(self, x: torch.Tensor):
        if x.ndim != 2 or x.shape[1] != self.feature_dim:
            raise ValueError(
                f"Head expects [N,{self.feature_dim}], got {tuple(x.shape)}."
            )
        if x.shape[0] == 0:
            raise ValueError("A bag must contain at least one instance.")

        zero = x.new_zeros(())
        sparse_loss = self.sef_cluster_block.sparsity_loss()

        # A short bag cannot be divided into a clustering part and a
        # target-guiding part. Fall back to stable mean pooling.
        if self.non_cluster_len > 0 and x.shape[0] <= self.non_cluster_len:
            logits = self.head(x.mean(dim=0, keepdim=True))
            if logits.shape != (1, self.class_num):
                raise RuntimeError(
                    f"Classifier returned shape {tuple(logits.shape)}; "
                    f"expected {(1, self.class_num)}."
                )
            return logits, sparse_loss, zero

        if self.non_cluster_len == 0:
            cluster_features = x
            target_features = x[:0]
        else:
            cluster_features = x[:-self.non_cluster_len]
            target_features = x[-self.non_cluster_len:]

        assigned_sets = self.sef_cluster_block(cluster_features)

        cluster_indices = [
            assigned_sets[str(i)] for i in range(self.cluster_num)
        ]
        if (
            target_features.shape[0] == 0
            or any(len(indices) == 0 for indices in cluster_indices)
        ):
            rates = x.new_zeros(self.cluster_num)
        else:
            target_mean = target_features.mean(dim=0)
            distances = []
            for indices in cluster_indices:
                index_tensor = torch.as_tensor(
                    indices, device=x.device, dtype=torch.long
                )
                centre = cluster_features[index_tensor].mean(dim=0)
                distances.append(
                    self.sef_cluster_block.instance_adaptive_distance(
                        target_mean, centre
                    )
                )
            distances = torch.stack(distances)
            rates = (
                distances
                / distances.sum().clamp_min(
                    self.sef_cluster_block.eps
                )
                * self.dis_rate_lamda
            )

        scale = x.new_ones(cluster_features.shape[0])
        for cluster_id, indices in enumerate(cluster_indices):
            if indices:
                index_tensor = torch.as_tensor(
                    indices, device=x.device, dtype=torch.long
                )
                scale[index_tensor] = 1.0 - rates[cluster_id]

        adjusted_cluster = cluster_features * scale.unsqueeze(1)
        adjusted = torch.cat([adjusted_cluster, target_features], dim=0)

        min_dis = rates.min() if rates.numel() else zero
        non_min_dis = rates.sum() - min_dis
        logits = self.head(adjusted.mean(dim=0, keepdim=True))
        if logits.shape != (1, self.class_num):
            raise RuntimeError(
                f"Classifier returned shape {tuple(logits.shape)}; "
                f"expected {(1, self.class_num)}."
            )
        return logits, min_dis + sparse_loss, non_min_dis


class SefMIC_Head_Parallel_simple(nn.Module):
    def __init__(self, base_model=None, class_num: int = 3):
        super().__init__()
        self.head = _make_classifier(base_model, class_num)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.mean(dim=0, keepdim=True))


class SefMIC_Head_Parallel_visual(nn.Module):
    def __init__(self, base_model=None, class_num: int = 3):
        super().__init__()
        self.head = base_model.head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1, keepdim=True)


class Baseline_Head_Parallel(nn.Module):
    """Mean-pooling baseline with the same return interface as SefMIC."""

    def __init__(self, base_model=None, class_num: int = 3):
        super().__init__()
        self.class_num = int(class_num)
        self.head = _make_classifier(base_model, self.class_num)

    def forward(self, x: torch.Tensor):
        if x.ndim != 2:
            raise ValueError(
                f"Baseline head expects [N,D], got {tuple(x.shape)}."
            )
        logits = self.head(x.mean(dim=0, keepdim=True))
        zero = logits.new_zeros(())
        return logits, zero, zero
