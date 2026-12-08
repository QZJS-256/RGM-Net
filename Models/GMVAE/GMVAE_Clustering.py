import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
import os

# 设置随机种子以确保可重复性
torch.manual_seed(42)
np.random.seed(42)

# 检查是否有可用的GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


# 1. 定义 GumbelSoftmax 层
class GumbelSoftmax(nn.Module):
    """Gumbel-Softmax层，用于分类分布采样"""

    def __init__(self, f_dim, c_dim):
        super(GumbelSoftmax, self).__init__()
        self.logits = nn.Linear(f_dim, c_dim)
        self.f_dim = f_dim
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


# 2. 定义聚类推断网络
class ClusteringInferenceNet(nn.Module):
    """聚类推断网络，仅包含q(y|x)部分"""

    def __init__(self, x_dim, y_dim, hidden_dims=[512, 512]):
        super(ClusteringInferenceNet, self).__init__()

        layers = []
        input_dim = x_dim

        # 构建隐藏层
        for h_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.ReLU())
            input_dim = h_dim

        # 添加Gumbel-Softmax输出层
        layers.append(GumbelSoftmax(input_dim, y_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x, temperature=1.0, hard=False):
        # 通过所有层，对最后一层特殊处理
        for i, layer in enumerate(self.network):
            if i == len(self.network) - 1:
                # 最后一层是Gumbel-Softmax
                logits, prob, y = layer(x, temperature, hard)
            else:
                x = layer(x)

        return {'logits': logits, 'prob_cat': prob, 'categorical': y}


# 3. 定义即插即用的GMVAE聚类模块
class GMVAECluster(nn.Module):
    """即插即用的GMVAE聚类模块"""

    def __init__(self, input_size, num_classes, hidden_dims=[512, 512],
                 init_temp=1.0, min_temp=0.5, decay_temp_rate=0.01,
                 hard_gumbel=False, device='cpu'):
        super(GMVAECluster, self).__init__()

        self.input_size = input_size
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.device = device

        # Gumbel温度参数
        self.init_temp = init_temp
        self.min_temp = min_temp
        self.decay_temp_rate = decay_temp_rate
        self.hard_gumbel = hard_gumbel
        self.gumbel_temp = init_temp

        # 聚类网络
        self.inference = ClusteringInferenceNet(
            input_size, num_classes, hidden_dims
        ).to(device)

    def forward(self, x, temperature=None, hard=None):
        if temperature is None:
            temperature = self.gumbel_temp
        if hard is None:
            hard = self.hard_gumbel

        # 确保输入是展平的
        x = x.view(x.size(0), -1)
        return self.inference(x, temperature, hard)

    def predict(self, x):
        """预测样本的聚类标签"""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x, temperature=1.0, hard=True)
            _, predicted = torch.max(outputs['logits'], dim=1)
        return predicted.cpu().numpy()

    def predict_proba(self, x):
        """预测样本属于各类别的概率"""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x, temperature=1.0, hard=False)
        return outputs['prob_cat'].cpu().numpy()

    def fit(self, train_loader, val_loader=None, epochs=100, lr=1e-3,
            verbose=True, decay_temp=True):
        """训练聚类模型"""
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        for epoch in range(1, epochs + 1):
            # 训练阶段
            self.train()
            train_loss = 0.0
            num_batches = 0

            for data, _ in train_loader:
                if self.device != 'cpu':
                    data = data.to(self.device)

                data = data.view(data.size(0), -1)
                optimizer.zero_grad()

                # 前向传播
                outputs = self.forward(data)
                logits, prob = outputs['logits'], outputs['prob_cat']

                # 计算损失 - 最大化熵和最小化交叉熵
                loss = -self._entropy(logits, prob) - np.log(0.1)

                # 反向传播
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                num_batches += 1

            # 更新Gumbel温度
            if decay_temp:
                self.gumbel_temp = np.maximum(
                    self.init_temp * np.exp(-self.decay_temp_rate * epoch),
                    self.min_temp
                )

            # 打印训练信息
            if verbose and epoch % 10 == 0:
                avg_loss = train_loss / num_batches
                print(f'Epoch {epoch}/{epochs}, Loss: {avg_loss:.4f}, Temp: {self.gumbel_temp:.4f}')

                # 如果有验证集，计算验证指标
                if val_loader is not None:
                    val_acc, val_nmi = self.evaluate(val_loader)
                    print(f'Val Acc: {val_acc:.4f}, Val NMI: {val_nmi:.4f}')

    def evaluate(self, data_loader):
        """评估聚类性能"""
        self.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for data, labels in data_loader:
                if self.device != 'cpu':
                    data = data.to(self.device)

                preds = self.predict(data)
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        # 计算聚类指标
        acc = self._cluster_acc(np.array(all_preds), np.array(all_labels))
        nmi = self._nmi(np.array(all_preds), np.array(all_labels))

        return acc, nmi

    def _entropy(self, logits, prob):
        """计算熵"""
        log_prob = F.log_softmax(logits, dim=-1)
        return -torch.sum(prob * log_prob, dim=-1).mean()

    def _cluster_acc(self, y_pred, y_true):
        """计算聚类准确率"""
        assert y_pred.size == y_true.size
        D = max(y_pred.max(), y_true.max()) + 1
        w = np.zeros((D, D), dtype=np.int64)
        for i in range(y_pred.size):
            w[y_pred[i], y_true[i]] += 1

        # 使用 scipy 的 linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        return sum([w[i, j] for i, j in zip(row_ind, col_ind)]) * 1.0 / y_pred.size

    def _nmi(self, y_pred, y_true):
        """计算归一化互信息"""
        return normalized_mutual_info_score(y_true, y_pred)

    def get_latent_representation(self, data_loader):
        """获取数据的潜在表示（最后一层隐藏层输出）"""
        self.eval()
        features = []

        with torch.no_grad():
            for data, _ in data_loader:
                if self.device != 'cpu':
                    data = data.to(self.device)

                data = data.view(data.size(0), -1)

                # 前向传播直到最后一层隐藏层
                x = data
                for layer in self.inference.network[:-1]:
                    x = layer(x)

                features.append(x.cpu().numpy())

        return np.vstack(features)




#  测试GMVAE_Clustering模块
# 测试GMVAE_Clustering模块
if __name__ == "__main__":  # 如果此脚本作为主程序运行，则执行以下代码。
    # 创建模拟数据
    batch_size = 64
    input_size = 784  # MNIST图像展平后的尺寸
    num_classes = 10

    # 生成随机输入数据
    x = torch.randn(batch_size, input_size)

    # 创建GMVAECluster实例
    gmvae_cluster = GMVAECluster(
        input_size=input_size,
        num_classes=num_classes,
        hidden_dims=[512, 256],
        # device=device
    )

    # 前向传播
    outputs = gmvae_cluster(x)

    # 打印输出形状
    print("Logits shape:", outputs['logits'].shape)  # 应该为torch.Size([64, 10])
    print("Probability shape:", outputs['prob_cat'].shape)  # 应该为torch.Size([64, 10])
    print("Categorical shape:", outputs['categorical'].shape)  # 应该为torch.Size([64, 10])

    # 测试预测功能
    predicted_labels = gmvae_cluster.predict(x)
    print("Predicted labels shape:", predicted_labels.shape)  # 应该为(64,)

    # 测试概率预测功能
    predicted_proba = gmvae_cluster.predict_proba(x)
    print("Predicted probabilities shape:", predicted_proba.shape)  # 应该为(64, 10)