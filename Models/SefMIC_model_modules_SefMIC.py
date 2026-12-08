############################# SefMIC_model_modules ##############################
#### Email: xxx
#### Attempt: creating SefMIC model by loading pretrained weight for searching the best learning rate
import time

########################## API Section #########################
from Models.SwinT_models.models.swin_transformer import SwinTransformer
from torch import nn
import torch
from torchsummaryX import summary
import random
import torch.nn.functional as F
import numpy as np
import math
# from Models.SwinT_models.models import LEG # 你的路径按实际工程调整
from Models.RGM import LEG0

from nystrom_attention import NystromAttention

from Models.scMFC.scMFC_soft_cluster import SoftClusterLayer


class Sef_Cluster(nn.Module):
    def __init__(self, k_nums = 3, sel_dis = 'liad', train_iters = 50, p = 1, feature_lens = 768):
        #初始化参数
        # k_nums: 聚类中心的数量，默认为3
        # sel_dis: 选择的距离度量方法，默认为'liad'（实例自适应距离）
        # train_iters: 训练迭代次数，默认为50
        # p: 用于lp距离的p值，默认为1（当sel_dis为'lp'时使用）
        # feature_lens: 特征长度，默认为768
        super(Sef_Cluster, self).__init__()     #调用父类的初始化函数。
        self.k_nums = k_nums
        self.sel_dis = sel_dis
        self.train_iters = train_iters
        self.p = p
        self.feature_lens = feature_lens
        # 创建一个可学习的参数inst_adapt_w，通过调用create_adapt_w函数初始化，并设置为需要梯度
        self.inst_adapt_w = torch.nn.Parameter(self.create_adapt_w(),  requires_grad=True)
        # 设置一个实例自适应距离的lambda参数，但注意这个参数在后续代码中没有被使用。
        self.inst_adapt_lamda = 0.1

    # 定义创建自适应权重矩阵的函数
    def create_adapt_w(self):
        rand_vect = torch.abs(torch.randn(self.feature_lens))   #生成一个绝对值的随机正态分布向量。
        rand_mat = torch.diag(rand_vect)    #将向量转换为对角矩阵。
        adapt_w = rand_mat.cuda(0)     #将矩阵移动到GPU0上
        return adapt_w

    # 定义实例自适应距离函数（非矩阵版本）
    def instance_adaptive_distance(self, x, y):
        dis_mat = torch.sqrt(torch.nn.ReLU()((x - y).permute(1, 0) @ self.inst_adapt_w @ (x - y)))
        dis_value = torch.squeeze(dis_mat)
        return dis_value

    # 实例自适应距离的矩阵版本（支持批量计算）
    def instance_adaptive_distance_mat_ver(self, x, y):
        x_y_org = x - y.expand(x.shape[0], -1)    #计算x与y的差值，将y扩展成与x同样行数。
        x_y = x_y_org @ torch.exp(self.inst_adapt_w)   #将差值与指数化的权重矩阵相乘
        x_y_2 = x_y ** 2     #平方
        dis_sum = torch.sum(x_y_2, dim=1)    #按行求和
        dis_sqrt = torch.sqrt(torch.nn.ReLU()(dis_sum))    #先ReLU再开方，确保非负
        dis_value = dis_sqrt.reshape(dis_sqrt.shape[0], 1)    #调整形状为列向量
        #print(dis_value.shape)
        #返回一个列向量，表示x中每个样本与y的距离
        return dis_value

    #定义欧几里得距离（L2距离）
    def l2_distance(self, x, y):
        # 返回sqrt((x - y).T @ (x - y))，即L2距离
        return torch.squeeze(torch.sqrt((x - y).permute(1, 0) @ (x - y)))

    #L2距离的矩阵版本（批量计算）
    def l2_distance_mat_ver(self, x, y):
        x_y = x - y.expand(x.shape[0], -1)
        x_y_2 = x_y ** 2
        dis_sum = torch.sum(x_y_2, dim=1)
        dis_sqrt = torch.sqrt(dis_sum)
        dis_value = dis_sqrt.reshape(dis_sqrt.shape[0], 1)
        return dis_value


    #L1距离（非矩阵版本），
    def l1_distance(self, x, y):
        #返回绝对值的和
        return torch.sum(torch.abs(x - y))

    #最大距离
    def lmax_distance(self, x, y):
        # 返回绝对差的最大值
        return torch.max(torch.abs(x - y))

    #LP距离， 计算每个维度的p次方差的和，再开p次方根。
    def lp_distance(self, x, y, p):
        lp_sum = 0
        for i in range(int(x.shape[0])):
            lp_sum += (x[i] - y[i]) ** p
        lp_sum = torch.abs(lp_sum) ** (1 / p)
        return lp_sum

    #初始化聚类中心， 根据每个特征的最大最小值随机生成k_num个中心点
    def init_cluster_centre(self, x, k_num):
        y_shape = x.shape[1]
        clus_center = torch.zeros((1, y_shape)).cuda()
        for i in range(k_num):
            clus_center_k = torch.zeros((1, 1)).cuda()
            for j in range(y_shape):
                clus_center_inter = torch.tensor(random.uniform(torch.max(x[:, j]), torch.min(x[:, j])))
                clus_center_inter = torch.reshape(clus_center_inter, (1, 1)).cuda()
                clus_center_k = torch.cat((clus_center_k, clus_center_inter), dim=1)
            clus_center_k = clus_center_k[:, 1:]
            clus_center = torch.cat((clus_center, clus_center_k))
        clus_center = clus_center[1:, :]
        return clus_center

    #初始化聚类中心（简单方法），使用随机正态分布生成中心点
    def init_cluster_centre_simple(self, x, k_num):
        y_shape = x.shape[1]
        clus_center = torch.randn((k_num, y_shape)).cuda()
        return clus_center

    #分配数据点到最近的中心（非矩阵版本，逐个计算距离）；
    #根据选择的距离度量，计算每个点到每个中心的距离，然后分配到最近的中心
    def assign_data_point(self, x, init_cluster_cen):
        assigned_set = {}
        for i in range(init_cluster_cen.shape[0]):
            assigned_set[str(i)] = []

        for i in range(x.shape[0]):
            cont_dis = torch.zeros((1, 1)).cuda()
            for j in range(init_cluster_cen.shape[0]):
                if self.sel_dis == 'l2':
                    dis_value = \
                    self.l2_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1))
                elif self.sel_dis == 'l1':
                    dis_value = \
                    self.l1_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1))
                elif self.sel_dis == 'lp':
                    dis_value = \
                self.lp_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1), p=self.p)
                elif self.sel_dis == 'lmax':
                    dis_value = \
                    self.lmax_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1))
                elif self.sel_dis == 'liad':
                    self.instance_adaptive_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1))
                else:
                    print('assign_data_point error!!!')
                cont_dis = torch.cat((cont_dis, dis_value.reshape(1, 1)))
            cont_dis = cont_dis[1:, :]
            max_id = torch.argmin(cont_dis).cpu().numpy()
            assigned_set[str(max_id)].append(i)
        return assigned_set

    #分配数据点到最近的中心，  对每个聚类中心，计算所有数据点到该中心的距离（使用矩阵运算，更快），然后分配最近的中心。
    #返回同样的字典结构。
    def assign_data_point_mat_ver(self, x, init_cluster_cen):
        assigned_set = {}
        init_cluster_order_matrix = torch.zeros((x.shape[0], 1)).cuda()
        for i in range(init_cluster_cen.shape[0]):
            assigned_set[str(i)] = []
            if self.sel_dis == 'l2':
                dis_value = self.l2_distance_mat_ver(x, init_cluster_cen[i])
            elif self.sel_dis == 'liad':
                dis_value = self.instance_adaptive_distance_mat_ver(x, init_cluster_cen[i])
            else:
                print('assign_data_point_mat_ver error!!!')
            init_cluster_order_matrix = torch.cat((init_cluster_order_matrix, dis_value), dim=1)
        init_cluster_order_matrix = init_cluster_order_matrix[:, 1:]
        init_cluster_order = torch.argmin(init_cluster_order_matrix, dim=1)
        for i in range(init_cluster_cen.shape[0]):
            k = torch.nonzero(init_cluster_order == torch.tensor(i)).detach().cpu().numpy()
            k = list(k.reshape((k.shape[0])))
            assigned_set[str(i)] = k
        return assigned_set

    #更新聚类中心， 对每个聚类，计算属于该聚类的所有数据点的均值，作为新的中心
    def upgrade_cluster_centre(self, x, assigned_set):
        new_centre = torch.zeros((1, x.shape[1])).cuda()
        for i in range(len(assigned_set)):
            new_inter = torch.mean(x[assigned_set[str(i)], :], dim=0)
            new_centre = torch.cat((new_centre, new_inter.reshape(1, x.shape[1])))
        new_centre = new_centre[1:, :]
        return new_centre

    #前向传播函数，执行聚类过程。
    def forward(self, x):
        k = self.k_nums
        #初始化聚类中心
        clus_center = self.init_cluster_centre(x, self.k_nums)
        #进行train_iters次迭代
        # 分配数据点（使用矩阵版本的分配函数）
        # 更新聚类中心
        # 如果新旧中心均值相同（即中心不再变化），则提前停止迭代。
        for train_i in range(self.train_iters):
            assiged_set = self.assign_data_point_mat_ver(x, clus_center)
            new_centre = self.upgrade_cluster_centre(x, assiged_set)
            if torch.mean(new_centre) == torch.mean(clus_center):
                break
            else:
                clus_center = new_centre
        #print('train_i:', train_i)
        #返回最终的数据点分配结果（assiged_set）
        return assiged_set


class SefMIC_Feature_Parallel_Kidney(nn.Module):
    def __init__(self, base_model=None):
        super(SefMIC_Feature_Parallel_Kidney, self).__init__()
        self.frozen_layers = torch.nn.Sequential(
            base_model.patch_embed, base_model.pos_drop, base_model.layers[0].blocks[0], base_model.layers[0].blocks[1],
            base_model.layers[0].downsample, base_model.layers[1].blocks[0], base_model.layers[1].blocks[1],
            base_model.layers[1].downsample, base_model.layers[2].blocks[0], base_model.layers[2].blocks[1],
            base_model.layers[2].blocks[2], base_model.layers[2].blocks[3]
        )
        self.training_layers = torch.nn.Sequential(
            base_model.layers[2].blocks[4], base_model.layers[2].blocks[5], base_model.layers[2].downsample,
            base_model.layers[3].blocks[0], base_model.layers[3].blocks[1], base_model.norm
        )
        self.avgp = nn.AvgPool1d(kernel_size=49, stride=49)


    def training_func(self, x):
        with torch.no_grad():
            y = self.frozen_layers(x)

        y = self.training_layers(y)
        y = self.avgp(y.permute(0, 2, 1))
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        return y

    def forward(self, x, con_l):
        y = self.training_func(x)
        return y


class SefMIC_Feature_Parallel_swints(nn.Module):
    def __init__(self, base_model=None):
        super(SefMIC_Feature_Parallel_swints, self).__init__()
        self.frozen_layers = torch.nn.Sequential(
            base_model.patch_embed, base_model.pos_drop, base_model.layers[0].blocks[0], base_model.layers[0].blocks[1],
            base_model.layers[0].downsample, base_model.layers[1].blocks[0], base_model.layers[1].blocks[1],
            base_model.layers[1].downsample, base_model.layers[2].blocks[0], base_model.layers[2].blocks[1],
            base_model.layers[2].blocks[2], base_model.layers[2].blocks[3], base_model.layers[2].blocks[4],
            base_model.layers[2].blocks[5], base_model.layers[2].blocks[6], base_model.layers[2].blocks[7],
            base_model.layers[2].blocks[8], base_model.layers[2].blocks[9], base_model.layers[2].blocks[10],
            base_model.layers[2].blocks[11], base_model.layers[2].blocks[12], base_model.layers[2].blocks[13],
            base_model.layers[2].blocks[14]
        )
        self.training_layers = torch.nn.Sequential(
            base_model.layers[2].blocks[15], base_model.layers[2].blocks[16], base_model.layers[2].blocks[17],
            base_model.layers[2].downsample, base_model.layers[3].blocks[0], base_model.layers[3].blocks[1],
            base_model.norm
        )
        self.avgp = nn.AvgPool1d(kernel_size=49, stride=49)


    def training_func(self, x):
        with torch.no_grad():
            y = self.frozen_layers(x)

        y = self.training_layers(y)
        y = self.avgp(y.permute(0, 2, 1))
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        return y

    def forward(self, x, con_l):
        y = self.training_func(x)
        return y


class SefMIC_Feature_Parallel_CAMELYON16(nn.Module):
    def __init__(self, base_model=None, pre_hot = 1):
        super(SefMIC_Feature_Parallel_CAMELYON16, self).__init__()
        self.layers_1 = torch.nn.Sequential(
            base_model.patch_embed, base_model.pos_drop, base_model.layers[0].blocks[0],
            base_model.layers[0].blocks[1], base_model.layers[0].downsample, base_model.layers[1].blocks[0],
            base_model.layers[1].blocks[1], base_model.layers[1].downsample,  base_model.layers[2].blocks[0],
            base_model.layers[2].blocks[1], base_model.layers[2].blocks[2], base_model.layers[2].blocks[3],

        )
        self.layers_2 = torch.nn.Sequential(
            base_model.layers[2].blocks[4], base_model.layers[2].blocks[5],
            base_model.layers[2].downsample, base_model.layers[3].blocks[0], base_model.layers[3].blocks[1],
            base_model.norm
        )
        self.avgp = nn.AvgPool1d(kernel_size=49, stride=49)
        self.pre_hot = pre_hot


    def training_func_1(self, x):
        y = self.layers_1(x)

        with torch.no_grad():
            y = self.layers_2(y)

        #print(y.shape)
        y = self.avgp(y.permute(0, 2, 1))
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        return y


    def training_func_2(self, x):
        with torch.no_grad():
            y = self.layers_1(x)

        y = self.layers_2(y)

        #print(y.shape)
        y = self.avgp(y.permute(0, 2, 1))
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        return y

    def forward(self, x, con_l):
        if con_l <= self.pre_hot:
            y = self.training_func_1(x)
        else:
            y = self.training_func_2(x)
        return y


class SefMIC_Parallel_Feature_for_BCNB(nn.Module):
    def __init__(self, base_model=None, pre_hot = 1):
        super(SefMIC_Parallel_Feature_for_BCNB, self).__init__()
        self.layers_0_blck_0 = base_model.layers[0].blocks[0]; self.layers_0_blck_1 = base_model.layers[0].blocks[1]
        self.layers_0_downsamp = base_model.layers[0].downsample
        ####
        self.layers_1_blck_0 = base_model.layers[1].blocks[0]; self.layers_1_blck_1 = base_model.layers[1].blocks[1]
        self.layers_1_downsamp = base_model.layers[1].downsample
        ####
        self.layers_2_blck_0 = base_model.layers[2].blocks[0]; self.layers_2_blck_1 = base_model.layers[2].blocks[1]
        self.layers_2_blck_2 = base_model.layers[2].blocks[2]; self.layers_2_blck_3 = base_model.layers[2].blocks[3]
        self.layers_2_blck_4 = base_model.layers[2].blocks[4]; self.layers_2_blck_5 = base_model.layers[2].blocks[5]
        self.layers_2_blck_6 = base_model.layers[2].blocks[6]; self.layers_2_blck_7 = base_model.layers[2].blocks[7]
        self.layers_2_blck_8 = base_model.layers[2].blocks[8]; self.layers_2_blck_9 = base_model.layers[2].blocks[9]
        self.layers_2_blck_10 = base_model.layers[2].blocks[10]; self.layers_2_blck_11 = base_model.layers[2].blocks[11]
        self.layers_2_blck_12 = base_model.layers[2].blocks[12]; self.layers_2_blck_13 = base_model.layers[2].blocks[13]
        self.layers_2_blck_14 = base_model.layers[2].blocks[14]; self.layers_2_blck_15 = base_model.layers[2].blocks[15]
        self.layers_2_blck_16 = base_model.layers[2].blocks[16]; self.layers_2_blck_17 = base_model.layers[2].blocks[17]
        self.layers_2_downsamp = base_model.layers[2].downsample
        ####
        self.layers_3_blck_0 = base_model.layers[3].blocks[0]; self.layers_3_blck_1 = base_model.layers[3].blocks[1]
        self.patch_embed = base_model.patch_embed; self.pos_drop = base_model.pos_drop
        self.norm = base_model.norm; self.avgp = nn.AvgPool1d(kernel_size=49, stride=49)
        self.pre_hot = pre_hot

    def create_layers_1(self):
        layers_1 = nn.ModuleList([
            self.patch_embed, self.pos_drop, self.layers_0_blck_0, self.layers_0_blck_1, self.layers_0_downsamp,
            self.layers_1_blck_0, self.layers_1_blck_1, self.layers_1_downsamp, self.layers_2_blck_0, self.layers_2_blck_1
        ])
        return layers_1

    def create_layers_2(self):
        layers_2 = nn.ModuleList([
            self.layers_2_blck_2, self.layers_2_blck_3, self.layers_2_blck_4, self.layers_2_blck_5, self.layers_2_blck_6,
            self.layers_2_blck_7, self.layers_2_blck_8
        ])
        return layers_2

    def create_layers_3(self):
        layers_3 = nn.ModuleList([
            self.layers_2_blck_9, self.layers_2_blck_10, self.layers_2_blck_11, self.layers_2_blck_12, self.layers_2_blck_13,
            self.layers_2_blck_14
        ])
        return layers_3

    def create_layers_4(self):
        layers_4 = nn.ModuleList([
            self.layers_2_blck_15, self.layers_2_blck_16, self.layers_2_blck_17, self.layers_2_downsamp, self.layers_3_blck_0,
            self.layers_3_blck_1, self.norm(y)
        ])
        return layers_4

    def training_func_1(self, x):
        y = self.create_layers_1()(x)

        with torch.no_grad():
            y = self.create_layers_2()(y)
            y = self.create_layers_3()(y)
            y = self.create_layers_4()(y)

        y = self.avgp(y.permute(0, 2, 1))
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        return y


    def training_func_2(self, x):
        with torch.no_grad():
            y = self.create_layers_1()(x)

        y = self.create_layers_2()(y)

        with torch.no_grad():
            y = self.create_layers_3()(y)
            y = self.create_layers_4()(y)

        y = self.avgp(y.permute(0, 2, 1))
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        return y

    def training_func_3(self, x):
        with torch.no_grad():
            y = self.create_layers_1()(x)
            y = self.create_layers_2()(x)

        y = self.create_layers_3()(y)

        with torch.no_grad():
            y = self.create_layers_4()(y)

        y = self.avgp(y.permute(0, 2, 1))
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        return y


    def training_func_4(self, x):
        with torch.no_grad():
            y = self.create_layers_1()(x)
            y = self.create_layers_2()(y)
            y = self.create_layers_3()(y)

        y = self.create_layers_4()(y)

        y = self.avgp(y.permute(0, 2, 1))
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        return y

    def forward(self, x, con_l):
        if con_l < 12:
            y = self.training_func_1(x)
        elif con_l < 24:
            y = self.training_func_2(x)
        elif con_l < 36:
            y = self.training_func_3(x)
        else:
            y = self.training_func_4(x)
        return y


class SefMIC_Head_Parallel(nn.Module):
    def __init__(self, base_model = None, class_num = 3, batch_size = 2, bags_len = 1042, model_stats = 'train',
                 non_cluster_len = 5, dis_rate_lamda = 0.01):
        super(SefMIC_Head_Parallel, self).__init__()
        self.head = base_model.head
        self.batch_size = batch_size
        self.bags_len = bags_len
        self.sef_cluster_block = Sef_Cluster(k_nums = 3, sel_dis='liad')
        self.model_stats = model_stats
        self.non_cluster_num_negative = - non_cluster_len
        self.dis_rate_lamda = dis_rate_lamda

        #新增SefMIC模块
        self.soft_cluster_block = SoftClusterLayer(
            feature_dim=768,
            n_clusters=3
        )

    def forward(self, x):
        y = torch.reshape(x, (1, x.shape[0], x.shape[1]))
        #t_1 = time.time()
        min_dis = torch.zeros((1)).cuda()
        non_min_dis = torch.zeros((1)).cuda()
        for i in range(y.shape[0]):
            if self.model_stats == 'train':
                pass
            elif self.model_stats == 'test':
                from Utils.Setup_Seed import setup_seed
                setup_seed(0)
            else:
                print('error!!!!')
            assigned_sets = self.sef_cluster_block.forward(y[i][:self.non_cluster_num_negative, :])
            target_guiding_y = y[i][self.non_cluster_num_negative:, :].clone()
            assign_y_0 = y[i][:self.non_cluster_num_negative, :][assigned_sets['0'], :]
            assign_y_1 = y[i][:self.non_cluster_num_negative, :][assigned_sets['1'], :]
            assign_y_2 = y[i][:self.non_cluster_num_negative, :][assigned_sets['2'], :]
            #print('target_guiding_y.shepe:', target_guiding_y.shape)
            if assign_y_0.shape == (0, 768) or assign_y_1.shape == (0, 768) or assign_y_2.shape == (0, 768):
                dis_0_tar = torch.tensor(0).cuda(0)
                dis_1_tar = torch.tensor(0).cuda(0)
                dis_2_tar = torch.tensor(0).cuda(0)
            else:
                dis_0_tar = self.sef_cluster_block.instance_adaptive_distance(
                                                            torch.mean(target_guiding_y, dim=0, keepdim = True).permute(1, 0),
                                                            torch.mean(assign_y_0, dim=0, keepdim = True).permute(1, 0))
                dis_1_tar = self.sef_cluster_block.instance_adaptive_distance(
                                                            torch.mean(target_guiding_y, dim=0, keepdim = True).permute(1, 0),
                                                            torch.mean(assign_y_1, dim=0, keepdim = True).permute(1, 0))
                dis_2_tar = self.sef_cluster_block.instance_adaptive_distance(
                                                            torch.mean(target_guiding_y, dim=0, keepdim = True).permute(1, 0),
                                                            torch.mean(assign_y_2, dim=0, keepdim = True).permute(1, 0))

            #print(dis_0_tar, dis_1_tar, dis_2_tar)
            #print(assign_y_0.shape, assign_y_1.shape, assign_y_2.shape)

            ###adaptive dis
            if (dis_0_tar == torch.tensor(0).cuda(0)) or (dis_1_tar == torch.tensor(0).cuda(0)) or (dis_2_tar == torch.tensor(0).cuda(0)):
                dis_0_rate = torch.tensor(0).cuda(0)
                dis_1_rate = torch.tensor(0).cuda(0)
                dis_2_rate = torch.tensor(0).cuda(0)
            else:
                dis_0_rate = (dis_0_tar / (dis_0_tar + dis_1_tar + dis_2_tar)) * self.dis_rate_lamda
                dis_1_rate = (dis_1_tar / (dis_0_tar + dis_1_tar + dis_2_tar)) * self.dis_rate_lamda
                dis_2_rate = (dis_2_tar / (dis_0_tar + dis_1_tar + dis_2_tar)) * self.dis_rate_lamda

            #print(dis_0_rate, dis_1_rate, dis_2_rate)

            y[i][:self.non_cluster_num_negative, :][assigned_sets['0'], :] =\
                (1 - dis_0_rate) * y[i][:self.non_cluster_num_negative, :][assigned_sets['0'], :]
            y[i][:self.non_cluster_num_negative, :][assigned_sets['1'], :] =\
                (1 - dis_1_rate) * y[i][:self.non_cluster_num_negative, :][assigned_sets['1'], :]
            y[i][:self.non_cluster_num_negative, :][assigned_sets['2'], :] =\
                (1 - dis_2_rate) * y[i][:self.non_cluster_num_negative, :][assigned_sets['2'], :]

            min_dis += min([dis_0_rate, dis_1_rate, dis_2_rate])
            non_min_dis += sum([dis_0_rate, dis_1_rate, dis_2_rate]) - min([dis_0_rate, dis_1_rate, dis_2_rate])

            ##fixed dis
            '''
            min_ord = torch.argmin(torch.tensor([dis_0_tar, dis_1_tar, dis_2_tar]).cuda())
            for j in range(3):
                if min_ord == torch.tensor(j).cuda():
                    y[i][:self.non_cluster_num_negative, :][assigned_sets[str(j)], :] = y[i][:self.non_cluster_num_negative, :][assigned_sets[str(j)], :]
                else:
                    y[i][:self.non_cluster_num_negative, :][assigned_sets[str(j)], :] = 0.9 * y[i][:self.non_cluster_num_negative, :][assigned_sets[str(j)], :]
                '''

        min_dis = min_dis / y.shape[0]
        non_min_dis = non_min_dis / y.shape[0]
        #print(min_dis, non_min_dis)
        inst_adapt_w_sparse = torch.count_nonzero(self.sef_cluster_block.inst_adapt_w)
        inst_adapt_w_sparse_loss = (inst_adapt_w_sparse / y.shape[2] ** 2) * 0.1
        #print(inst_adapt_w_sparse_loss, min_dis, non_min_dis)

        y = torch.mean(y, dim=1, keepdim=True)
        y = torch.reshape(y, (y.shape[0], y.shape[2]))
        y = self.head(y)
        return y, min_dis + inst_adapt_w_sparse_loss, non_min_dis


class SefMIC_Head_Parallel_simple(nn.Module):
    def __init__(self, base_model = None, class_num = 3):
        super(SefMIC_Head_Parallel_simple, self).__init__()
        self.head = base_model.head

    def forward(self, x):
        y = torch.mean(x, dim=0, keepdim=True)
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        y = self.head(y)
        return y


class SefMIC_Head_Parallel_visual(nn.Module):
    def __init__(self, base_model = None, class_num = 3):
        super(SefMIC_Head_Parallel_visual, self).__init__()
        self.head = base_model.head

    def forward(self, x):
        y = torch.mean(x, dim=1, keepdim=True)
        return y


class Baseline_Head_Parallel(nn.Module):
    def __init__(self, base_model = None, class_num = 3):
        super(Baseline_Head_Parallel, self).__init__()
        self.head = base_model.head

    def forward(self, x):
        y = torch.mean(x, dim=0, keepdim=True)
        y = torch.reshape(y, (y.shape[0], y.shape[1]))
        y = self.head(y)
        return y


if __name__ == '__main__':
    swinT_base = SwinTransformer(img_size=224, patch_size=4, in_chans=3, num_classes=3,
                                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                                 window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                                 use_checkpoint=False, fused_window_process=False)
    sefmic_net = SefMIC_Feature_Parallel_CAMELYON16(swinT_base)
    print(sefmic_net)

    x = torch.randn((50, 3, 224, 224))
    y = sefmic_net(x, con_l = 2)
    print(y.shape)



