"""
---------------------------------------------------------------------
-- Author: Jhosimar George Arias Figueroa
---------------------------------------------------------------------

Gaussian Mixture Variational Autoencoder Networks

"""
import torch
import torch.nn.init as init
from torch import nn
from torch.nn import functional as F
from Models.GMVAE.Layers import *

# Inference Network   定义推断网络 (InferenceNet)
# 定义推断网络类，继承自 nn.Module
# 初始化函数接收输入维度、隐变量维度和类别维度作为参数
class InferenceNet(nn.Module):
  def __init__(self, x_dim, z_dim, y_dim):
    super(InferenceNet, self).__init__()

    # q(y|x)  定义 q(y|x) 网络
    #创建 q(y|x) 网络，即给定输入 x 推断类别 y 的概率分布
    # 使用两个全连接层和 ReLU 激活函数
    # 最后一层使用 Gumbel-Softmax 层处理分类问题
    self.inference_qyx = torch.nn.ModuleList([
        nn.Linear(x_dim, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        GumbelSoftmax(512, y_dim)
    ])

    # q(z|y,x)   定义 q(z|y,x) 网络
    # 创建 q(y|x) 网络，即给定输入 x 推断类别 y 的概率分布
    # 使用两个全连接层和 ReLU 激活函数
    # 最后一层使用 Gumbel-Softmax 层处理分类问题
    self.inference_qzyx = torch.nn.ModuleList([
        nn.Linear(x_dim + y_dim, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        Gaussian(512, z_dim)
    ])

  # q(y|x)   实现 q(y|x) 方法
  # 实现 q(y|x) 的前向传播
  # 遍历所有层，对最后一层（Gumbel-Softmax）传入温度和 hard 参数
  # 返回分类结果
  def qyx(self, x, temperature, hard):
    num_layers = len(self.inference_qyx)
    for i, layer in enumerate(self.inference_qyx):
      if i == num_layers - 1:
        #last layer is gumbel softmax
        x = layer(x, temperature, hard)
      else:
        x = layer(x)
    return x

  # q(z|x,y)    实现 q(z|x,y) 方法
  # 实现 q(z|x,y) 的前向传播
  # 将 x 和 y 拼接后作为输入
  # 遍历所有层进行前向传播
  # 返回高斯分布的参数
  def qzxy(self, x, y):
    concat = torch.cat((x, y), dim=1)  
    for layer in self.inference_qzyx:
      concat = layer(concat)
    return concat
  
  #前向传播方法
  # 完整的前向传播过程
  # 首先通过 q(y|x) 得到类别分布
  # 然后通过 q(z|x,y) 得到隐变量分布
  # 返回包含所有中间结果的字典
  def forward(self, x, temperature=1.0, hard=0):
    #x = Flatten(x)

    # q(y|x)
    logits, prob, y = self.qyx(x, temperature, hard)
    
    # q(z|x,y)
    mu, var, z = self.qzxy(x, y)

    output = {'mean': mu, 'var': var, 'gaussian': z, 
              'logits': logits, 'prob_cat': prob, 'categorical': y}
    return output


# Generative Network  定义生成网络 (GenerativeNet)
# 定义生成网络类，继承自 nn.Module
# 初始化函数接收输入维度、隐变量维度和类别维度作为参数
class GenerativeNet(nn.Module):
  def __init__(self, x_dim, z_dim, y_dim):
    super(GenerativeNet, self).__init__()

    # p(z|y)   定义 p(z|y) 网络
    # 创建 p(z|y) 网络，即给定类别 y 生成隐变量 z 的先验分布
    # 使用两个线性层分别输出均值和方差
    self.y_mu = nn.Linear(y_dim, z_dim)
    self.y_var = nn.Linear(y_dim, z_dim)

    # p(x|z)  定义 p(x|z) 网络
    # 创建 p(x|z) 网络，即给定隐变量 z 重构输入 x
    # 使用两个全连接层和 ReLU 激活函数
    # 最后一层使用 Sigmoid 激活函数将输出限制在 [0,1] 范围内
    self.generative_pxz = torch.nn.ModuleList([
        nn.Linear(z_dim, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, x_dim),
        torch.nn.Sigmoid()
    ])

  # p(z|y)   实现 p(z|y) 方法
  # 实现 p(z|y) 的前向传播
  # 计算均值和方差（使用 softplus 确保方差为正）
  def pzy(self, y):
    y_mu = self.y_mu(y)
    y_var = F.softplus(self.y_var(y))
    return y_mu, y_var
  
  # p(x|z)   实现 p(x|z) 方法
  # 实现 p(x|z) 的前向传播
  # 遍历所有层进行前向传播
  # 返回重构的输入
  def pxz(self, z):
    for layer in self.generative_pxz:
      z = layer(z)
    return z

  # 前向传播方法
  # 完整的前向传播过程
  # 首先通过 p(z|y) 得到先验分布参数
  # 然后通过 p(x|z) 重构输入
  # 返回包含所有中间结果的字典
  def forward(self, z, y):
    # p(z|y)
    y_mu, y_var = self.pzy(y)
    
    # p(x|z)
    x_rec = self.pxz(z)

    output = {'y_mean': y_mu, 'y_var': y_var, 'x_rec': x_rec}
    return output


# GMVAE Network  定义完整的 GMVAE 网络
# 定义完整的 GMVAE 网络类，继承自 nn.Module
# 初始化函数接收输入维度、隐变量维度和类别维度作为参数
# 创建推断网络和生成网络的实例
class GMVAENet(nn.Module):
  def __init__(self, x_dim, z_dim, y_dim):
    super(GMVAENet, self).__init__()

    self.inference = InferenceNet(x_dim, z_dim, y_dim)
    self.generative = GenerativeNet(x_dim, z_dim, y_dim)

    # weight initialization  权重初始化
    # 对所有线性层、卷积层和转置卷积层进行 Xavier 正态分布初始化
    # 如果有偏置项，将其初始化为 0
    for m in self.modules():
      if type(m) == nn.Linear or type(m) == nn.Conv2d or type(m) == nn.ConvTranspose2d:
        torch.nn.init.xavier_normal_(m.weight)
        if m.bias.data is not None:
          init.constant_(m.bias, 0)

  # 前向传播方法
  # 完整的前向传播过程
  # 首先将输入展平
  # 通过推断网络得到隐变量 z 和类别 y
  # 通过生成网络重构输入并计算先验分布
  # 合并推断网络和生成网络的输出
  # 返回包含所有中间结果的字典
  def forward(self, x, temperature=1.0, hard=0):
    x = x.view(x.size(0), -1)
    out_inf = self.inference(x, temperature, hard)
    z, y = out_inf['gaussian'], out_inf['categorical']
    out_gen = self.generative(z, y)
    
    # merge output
    output = out_inf
    for key, value in out_gen.items():
      output[key] = value
    return output
