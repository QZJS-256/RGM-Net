"""
---------------------------------------------------------------------
-- Author: Jhosimar George Arias Figueroa
---------------------------------------------------------------------

Custom Layers

"""
import torch
from torch import nn
from torch.nn import functional as F

# Flatten layer  展平层 (Flatten)
# 定义展平层类，继承自 nn.Module
# 将输入张量从多维展平为一维，保留批次大小
# 例如：将 (batch_size, channels, height, width) 转换为 (batch_size, channelsheightwidth)
class Flatten(nn.Module):
  def forward(self, x):
    return x.view(x.size(0), -1)

# Reshape layer      重塑层 (Reshape)
# 定义重塑层类，继承自 nn.Module
# 初始化时接收目标形状参数
# 将输入张量重塑为指定形状，保留批次大小
# 例如：将 (batch_size, 784) 转换为 (batch_size, 1, 28, 28)
class Reshape(nn.Module):
  def __init__(self, outer_shape):
    super(Reshape, self).__init__()
    self.outer_shape = outer_shape
  def forward(self, x):
    return x.view(x.size(0), *self.outer_shape)

# Sample from the Gumbel-Softmax distribution and optionally discretize.
# Gumbel-Softmax 层
# 定义 Gumbel-Softmax 层类，继承自 nn.Module
# 用于从 Gumbel-Softmax 分布中采样，并可选择离散化
class GumbelSoftmax(nn.Module):
  # 初始化方法
  # 初始化函数接收特征维度和类别维度作为参数
  # 创建一个线性层用于生成 logits
  # 保存特征维度和类别维度
  def __init__(self, f_dim, c_dim):
    super(GumbelSoftmax, self).__init__()
    self.logits = nn.Linear(f_dim, c_dim)
    self.f_dim = f_dim
    self.c_dim = c_dim

  #Gumbel 分布采样方法  从 Gumbel 分布中采样
  # 生成均匀分布的随机数
  # 如果需要，将张量移动到 GPU
  # 用 Gumbel 分布变换公式
  def sample_gumbel(self, shape, is_cuda=False, eps=1e-20):
    U = torch.rand(shape)
    if is_cuda:
      U = U.cuda()
    return -torch.log(-torch.log(U + eps) + eps)

  #Gumbel-Softmax 采样方法
  #实现 Gumbel-Softmax 采样
  #将 logits 与 Gumbel 噪声相加
  #应用 softmax 函数，使用温度参数控制分布的尖锐程度
  def gumbel_softmax_sample(self, logits, temperature):
    y = logits + self.sample_gumbel(logits.size(), logits.is_cuda)
    return F.softmax(y / temperature, dim=-1)

  #Gumbel-Softmax 方法
  #实现 Gumbel-Softmax 前向传播
  #如果 hard=False，直接返回软分类结果
  #如果 hard=True，使用 Straight-Through (ST) 估计器:找到最大值的索引,创建硬分类的 one-hot 向量,使用技巧保持梯度流动：(硬分类 - 软分类).detach() + 软分类
  def gumbel_softmax(self, logits, temperature, hard=False):
    """
    ST-gumple-softmax
    input: [*, n_class]
    return: flatten --> [*, n_class] an one-hot vector
    """
    #categorical_dim = 10
    y = self.gumbel_softmax_sample(logits, temperature)

    if not hard:
        return y

    shape = y.size()
    _, ind = y.max(dim=-1)
    y_hard = torch.zeros_like(y).view(-1, shape[-1])
    y_hard.scatter_(1, ind.view(-1, 1), 1)
    y_hard = y_hard.view(*shape)
    # Set gradients w.r.t. y_hard gradients w.r.t. y
    y_hard = (y_hard - y).detach() + y
    return y_hard 
  
  #前向传播方法
  #完整的前向传播过程,通过线性层生成 logits,计算 softmax 概率
  #应用 Gumbel-Softmax 得到分类结果,返回 logits、概率和分类结果
  def forward(self, x, temperature=1.0, hard=False):
    logits = self.logits(x).view(-1, self.c_dim)
    prob = F.softmax(logits, dim=-1)
    y = self.gumbel_softmax(logits, temperature, hard)
    return logits, prob, y

# Sample from a Gaussian distribution  高斯分布层 (Gaussian)
# 定义高斯分布层类，继承自 nn.Module
# 用于从高斯分布中采样
class Gaussian(nn.Module):
  # 初始化方法 :初始化函数接收输入维度和隐变量维度作为参数,创建两个线性层，分别用于生成均值和方差
  def __init__(self, in_dim, z_dim):
    super(Gaussian, self).__init__()
    self.mu = nn.Linear(in_dim, z_dim)
    self.var = nn.Linear(in_dim, z_dim)

  #重参数化技巧:实现重参数化技巧，使采样过程可微分;计算标准差（添加小常数避免数值不稳定）;生成与标准差相同形状的随机噪声;使用公式 z = μ + ε * σ 采样，其中 ε ~ N(0,1)
  def reparameterize(self, mu, var):
    std = torch.sqrt(var + 1e-10)
    noise = torch.randn_like(std)
    z = mu + noise * std
    return z      

  #前向传播方法
  #完整的前向传播过程,通过线性层生成均值,通过线性层生成方差，使用 softplus 确保方差为正,应用重参数化技巧采样隐变量,返回均值、方差和采样的隐变量
  def forward(self, x):
    mu = self.mu(x)
    var = F.softplus(self.var(x))
    z = self.reparameterize(mu, var)
    return mu, var, z 
