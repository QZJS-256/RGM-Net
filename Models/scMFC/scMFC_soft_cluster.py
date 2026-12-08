import torch
import torch.nn as nn
import torch.nn.functional as F


def target_distribution(q, eps=1e-8):
    q = q.clamp_min(eps)
    weight = (q ** 2) / (torch.sum(q, dim=0, keepdim=True) + eps)
    return weight / (torch.sum(weight, dim=1, keepdim=True) + eps)


class SoftClusterLayer(nn.Module):
    def __init__(self, feature_dim=768, n_clusters=3, alpha=1.0, eps=1e-8):
        super().__init__()
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.eps = eps
        self.cluster_centers = nn.Parameter(torch.randn(n_clusters, feature_dim))
        nn.init.xavier_uniform_(self.cluster_centers.data)

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError(f"SoftClusterLayer expects [N, D], got {tuple(x.shape)}")

        dist = torch.sum(
            (x.unsqueeze(1) - self.cluster_centers.unsqueeze(0)) ** 2,
            dim=2
        )
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        q = q / (q.sum(dim=1, keepdim=True) + self.eps)
        return q.clamp_min(self.eps)

    def kl_loss(self, q):
        q = q.clamp_min(self.eps)
        p = target_distribution(q, self.eps).detach()
        return F.kl_div(q.log(), p, reduction="batchmean")
