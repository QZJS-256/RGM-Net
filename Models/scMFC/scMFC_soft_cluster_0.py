import torch
import torch.nn as nn
import torch.nn.functional as F


def target_distribution(q):
    weight = (q ** 2) / torch.sum(q, dim=0)
    return (weight.t() / torch.sum(weight, dim=1)).t()


class SoftClusterLayer(nn.Module):
    """
    Probability Density Soft Clustering Layer
    Inspired by DEC / scMFC
    """

    def __init__(self, feature_dim=768, n_clusters=3, alpha=1.0):
        super(SoftClusterLayer, self).__init__()

        self.n_clusters = n_clusters
        self.alpha = alpha

        self.cluster_centers = nn.Parameter(
            torch.randn(n_clusters, feature_dim)
        )

        nn.init.xavier_uniform_(self.cluster_centers.data)

    def forward(self, x):
        """
        x: [N, D]
        return:
            q: soft assignment [N, K]
        """
        dist = torch.sum(
            (x.unsqueeze(1) - self.cluster_centers) ** 2,
            dim=2
        )

        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1) / 2.0)
        q = (q.t() / torch.sum(q, dim=1)).t()

        return q

    def kl_loss(self, q):
        p = target_distribution(q).detach()
        loss = F.kl_div(q.log(), p, reduction='batchmean')
        return loss
