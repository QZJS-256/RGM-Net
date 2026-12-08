import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GumbelSoftmax(nn.Module):
    def __init__(self, f_dim, c_dim):
        super(GumbelSoftmax, self).__init__()
        self.logits = nn.Linear(f_dim, c_dim)
        self.c_dim = c_dim

    def sample_gumbel(self, shape, is_cuda=False, eps=1e-20):
        U = torch.rand(shape)
        if is_cuda:
            U = U.cuda()
        return -torch.log(-torch.log(U + eps) + eps)

    def gumbel_softmax_sample(self, logits, temperature):
        y = logits + self.sample_gumbel(logits.size(), logits.is_cuda)
        return F.softmax(y / temperature, dim=-1)

    def gumbel_softmax(self, logits, temperature, hard=False):
        y = self.gumbel_softmax_sample(logits, temperature)
        if not hard:
            return y
        shape = y.size()
        _, ind = y.max(dim=-1)
        y_hard = torch.zeros_like(y).view(-1, shape[-1])
        y_hard.scatter_(1, ind.view(-1, 1), 1)
        y_hard = y_hard.view(*shape)
        y_hard = (y_hard - y).detach() + y
        return y_hard

    def forward(self, x, temperature=1.0, hard=False):
        logits = self.logits(x).view(-1, self.c_dim)
        prob = F.softmax(logits, dim=-1)
        y = self.gumbel_softmax(logits, temperature, hard)
        return logits, prob, y


class ClusteringInferenceNet(nn.Module):
    def __init__(self, x_dim, y_dim, hidden_dims=(512, 256)):
        super(ClusteringInferenceNet, self).__init__()
        layers = []
        in_dim = x_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU(inplace=True))
            in_dim = h
        self.backbone = nn.Sequential(*layers)
        self.cat_head = GumbelSoftmax(in_dim, y_dim)

    def forward(self, x, temperature=1.0, hard=False):
        h = self.backbone(x)
        logits, prob, y = self.cat_head(h, temperature=temperature, hard=hard)
        return {
            'hidden': h,
            'logits': logits,
            'prob_cat': prob,
            'categorical': y
        }


class GMVAECluster(nn.Module):
    def __init__(self,
                 input_size=768,
                 num_classes=3,
                 hidden_dims=(512, 256),
                 init_temp=1.0,
                 min_temp=0.5,
                 decay_temp_rate=0.005,
                 hard_gumbel=False):
        super(GMVAECluster, self).__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.init_temp = init_temp
        self.min_temp = min_temp
        self.decay_temp_rate = decay_temp_rate
        self.hard_gumbel = hard_gumbel
        self.gumbel_temp = init_temp

        self.inference = ClusteringInferenceNet(
            x_dim=input_size,
            y_dim=num_classes,
            hidden_dims=hidden_dims
        )

    def update_temperature(self, epoch):
        self.gumbel_temp = max(
            self.init_temp * np.exp(-self.decay_temp_rate * epoch),
            self.min_temp
        )

    def forward(self, x, temperature=None, hard=None):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        if temperature is None:
            temperature = self.gumbel_temp
        if hard is None:
            hard = self.hard_gumbel
        return self.inference(x, temperature=temperature, hard=hard)

    @staticmethod
    def entropy_regularization(logits, prob):
        log_prob = F.log_softmax(logits, dim=-1)
        ent = -torch.sum(prob * log_prob, dim=-1).mean()
        return ent
