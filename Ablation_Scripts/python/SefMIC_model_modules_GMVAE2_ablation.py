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
from Models.GMVAE.GMVAE_for_SefMIC import GMVAECluster

from nystrom_attention import NystromAttention

class Sef_Cluster(nn.Module):
    def __init__(self, k_nums = 3, sel_dis = 'liad', train_iters = 50, p = 1, feature_lens = 768):
        super(Sef_Cluster, self).__init__()
        self.k_nums = k_nums
        self.sel_dis = sel_dis
        self.train_iters = train_iters
        self.p = p
        self.feature_lens = feature_lens
        self.inst_adapt_w = torch.nn.Parameter(self.create_adapt_w(),  requires_grad=True)
        self.inst_adapt_lamda = 0.1
        self.last_visual_info = None

    def create_adapt_w(self):
        rand_vect = torch.abs(torch.randn(self.feature_lens))
        rand_mat = torch.diag(rand_vect)
        adapt_w = rand_mat.cuda(0)
        return adapt_w

    def instance_adaptive_distance(self, x, y):
        dis_mat = torch.sqrt(torch.nn.ReLU()((x - y).permute(1, 0) @ self.inst_adapt_w @ (x - y)))
        dis_value = torch.squeeze(dis_mat)
        return dis_value

    def instance_adaptive_distance_mat_ver(self, x, y):
        x_y_org = x - y.expand(x.shape[0], -1)
        x_y = x_y_org @ torch.exp(self.inst_adapt_w)
        x_y_2 = x_y ** 2
        dis_sum = torch.sum(x_y_2, dim=1)
        dis_sqrt = torch.sqrt(torch.nn.ReLU()(dis_sum))
        dis_value = dis_sqrt.reshape(dis_sqrt.shape[0], 1)
        #print(dis_value.shape)
        return dis_value

    def l2_distance(self, x, y):
        return torch.squeeze(torch.sqrt((x - y).permute(1, 0) @ (x - y)))

    def l2_distance_mat_ver(self, x, y):
        x_y = x - y.expand(x.shape[0], -1)
        x_y_2 = x_y ** 2
        dis_sum = torch.sum(x_y_2, dim=1)
        dis_sqrt = torch.sqrt(dis_sum)
        dis_value = dis_sqrt.reshape(dis_sqrt.shape[0], 1)
        return dis_value


    def l1_distance(self, x, y):
        return torch.sum(torch.abs(x - y))

    def lmax_distance(self, x, y):
        return torch.max(torch.abs(x - y))

    def lp_distance(self, x, y, p):
        lp_sum = 0
        for i in range(int(x.shape[0])):
            lp_sum += (x[i] - y[i]) ** p
        lp_sum = torch.abs(lp_sum) ** (1 / p)
        return lp_sum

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

    def init_cluster_centre_simple(self, x, k_num):
        y_shape = x.shape[1]
        clus_center = torch.randn((k_num, y_shape)).cuda()
        return clus_center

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

    def upgrade_cluster_centre(self, x, assigned_set):
        new_centre = torch.zeros((1, x.shape[1])).cuda()
        for i in range(len(assigned_set)):
            new_inter = torch.mean(x[assigned_set[str(i)], :], dim=0)
            new_centre = torch.cat((new_centre, new_inter.reshape(1, x.shape[1])))
        new_centre = new_centre[1:, :]
        return new_centre

    def forward(self, x):
        k = self.k_nums
        clus_center = self.init_cluster_centre(x, self.k_nums)
        for train_i in range(self.train_iters):
            assiged_set = self.assign_data_point_mat_ver(x, clus_center)
            new_centre = self.upgrade_cluster_centre(x, assiged_set)
            if torch.mean(new_centre) == torch.mean(clus_center):
                break
            else:
                clus_center = new_centre
        #print('train_i:', train_i)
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
    #base_model: 基础模型(如Swin Transformer)，用于获取预训练的head层
    #class_num: 分类类别数(默认3类);bags_len: 每个bag的长度/实例数(默认1042);non_cluster_len: 非聚类实例数(默认5);dfs_rate_lambda: 距离特征稀疏率系数(默认0.01)
    def __init__(self, base_model = None, class_num = 3, batch_size = 2, bags_len = 1042, model_stats = 'train',
                 non_cluster_len = 5, dis_rate_lamda = 0.01):
        super(SefMIC_Head_Parallel, self).__init__()
        self.head = base_model.head   # 继承基础模型的分类头
        self.batch_size = batch_size
        self.bags_len = bags_len
        self.sef_cluster_block = Sef_Cluster(k_nums = 3, sel_dis='liad')     # 聚类模块
        self.model_stats = model_stats
        self.non_cluster_num_negative = - non_cluster_len    # 非聚类实例数的负值
        self.dis_rate_lamda = dis_rate_lamda

    def forward(self, x):
        y = torch.reshape(x, (1, x.shape[0], x.shape[1]))   # 调整输入维度
        #t_1 = time.time()
        min_dis = torch.zeros((1)).cuda()   # 初始化最小距离容器
        non_min_dis = torch.zeros((1)).cuda()   # 初始化非最小距离容器
        for i in range(y.shape[0]):
            if self.model_stats == 'train':
                pass   # 训练模式特殊处理
            elif self.model_stats == 'test':
                from Utils.Setup_Seed import setup_seed
                setup_seed(0)     # 测试模式固定随机种子
            else:
                print('error!!!!')
            assigned_sets = self.sef_cluster_block.forward(y[i][:self.non_cluster_num_negative, :])
            target_guiding_y = y[i][self.non_cluster_num_negative:, :].clone()
            assign_y_0 = y[i][:self.non_cluster_num_negative, :][assigned_sets['0'], :]   # 类别0特征
            assign_y_1 = y[i][:self.non_cluster_num_negative, :][assigned_sets['1'], :]   # 类别1特征
            assign_y_2 = y[i][:self.non_cluster_num_negative, :][assigned_sets['2'], :]   # 类别2特征
            #print('target_guiding_y.shepe:', target_guiding_y.shape)
            if assign_y_0.shape == (0, 768) or assign_y_1.shape == (0, 768) or assign_y_2.shape == (0, 768):
                # 任一聚类簇为空时，距离设为0
                dis_0_tar = torch.tensor(0).cuda(0)
                dis_1_tar = torch.tensor(0).cuda(0)
                dis_2_tar = torch.tensor(0).cuda(0)
            else:
                # 计算目标特征与各聚类簇的平均特征距离
                dis_0_tar = self.sef_cluster_block.instance_adaptive_distance(
                                                            torch.mean(target_guiding_y, dim=0, keepdim = True).permute(1, 0),
                                                            torch.mean(assign_y_0, dim=0, keepdim = True).permute(1, 0))
                # 同上计算其他簇距离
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
                # 任一距离为0时，比率设为0
                dis_0_rate = torch.tensor(0).cuda(0)
                dis_1_rate = torch.tensor(0).cuda(0)
                dis_2_rate = torch.tensor(0).cuda(0)
            else:
                # 计算各距离占总距离的比例，并乘以lambda系数
                dis_0_rate = (dis_0_tar / (dis_0_tar + dis_1_tar + dis_2_tar)) * self.dis_rate_lamda
                dis_1_rate = (dis_1_tar / (dis_0_tar + dis_1_tar + dis_2_tar)) * self.dis_rate_lamda
                dis_2_rate = (dis_2_tar / (dis_0_tar + dis_1_tar + dis_2_tar)) * self.dis_rate_lamda

            #print(dis_0_rate, dis_1_rate, dis_2_rate)
            #通过non_cluster_num_negative选择特定样本；使用assigned_sets字典按簇ID筛选特征
            #使用(1 - dis_X_rate)作为权重系数；

            y[i][:self.non_cluster_num_negative, :][assigned_sets['0'], :] =\
                (1 - dis_0_rate) * y[i][:self.non_cluster_num_negative, :][assigned_sets['0'], :]
            y[i][:self.non_cluster_num_negative, :][assigned_sets['1'], :] =\
                (1 - dis_1_rate) * y[i][:self.non_cluster_num_negative, :][assigned_sets['1'], :]
            y[i][:self.non_cluster_num_negative, :][assigned_sets['2'], :] =\
                (1 - dis_2_rate) * y[i][:self.non_cluster_num_negative, :][assigned_sets['2'], :]

            min_dis += min([dis_0_rate, dis_1_rate, dis_2_rate])    # 累加最小距离率
            non_min_dis += sum([dis_0_rate, dis_1_rate, dis_2_rate]) - min([dis_0_rate, dis_1_rate, dis_2_rate])      # 累加非最小距离率之和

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



#新增 GMVAE
    """
    GMVAE增强版MIL Head：
    - 输入: [N, D] 的实例特征
    - 输出: 分类logit, min_dis, non_min_dis, gmvae_reg
    """
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# 修订版在下面
# class SefMIC_Head_Parallel_GMVAE(nn.Module):
#     def __init__(self, base_model=None, class_num=3, batch_size=2, bags_len=1042,
#                  model_stats='train', non_cluster_len=5, dis_rate_lamda=0.01,
#                  feat_dim=768, gmvae_k=3):
#         super(SefMIC_Head_Parallel_GMVAE, self).__init__()
#         self.head = base_model.head
#         self.batch_size = batch_size
#         self.bags_len = bags_len
#         self.model_stats = model_stats
#         self.non_cluster_num_negative = -non_cluster_len
#         self.dis_rate_lamda = dis_rate_lamda
#         self.gmvae_k = gmvae_k
#
#         self.gmvae_cluster = GMVAECluster(
#             input_size=feat_dim,
#             num_classes=gmvae_k,
#             hidden_dims=(512, 256),
#             init_temp=1.0,
#             min_temp=0.5,
#             decay_temp_rate=0.005,
#             hard_gumbel=False
#         )
#
#     def _pair_l2(self, a, b):
#         return torch.sqrt(torch.sum((a - b) ** 2) + 1e-12)
#
#     def forward(self, x, epoch_idx=0):
#         """
#         x: [N, 768] 一个bag中全部instance特征
#         """
#         self.gmvae_cluster.update_temperature(epoch_idx)
#         y = torch.reshape(x, (1, x.shape[0], x.shape[1]))  # [1, N, D]
#
#         min_dis = torch.zeros((1), device=x.device)
#         non_min_dis = torch.zeros((1), device=x.device)
#         gmvae_reg = torch.zeros((1), device=x.device)
#
#         for i in range(y.shape[0]):
#             feat_all = y[i]  # [N, D]
#             feat_cluster = feat_all[:self.non_cluster_num_negative, :]   # 前部参与聚类
#             feat_target = feat_all[self.non_cluster_num_negative:, :]     # 后部目标引导
#
#             if feat_cluster.shape[0] < self.gmvae_k or feat_target.shape[0] == 0:
#                 # 退化保护
#                 bag_feat = torch.mean(feat_all, dim=0, keepdim=True)
#                 out = self.head(bag_feat)
#                 return out, min_dis, non_min_dis, gmvae_reg
#
#             # GMVAE 聚类
#             gmvae_out = self.gmvae_cluster(feat_cluster, hard=False)
#             prob = gmvae_out['prob_cat']      # [M, K]
#             logits = gmvae_out['logits']      # [M, K]
#             hard_idx = torch.argmax(prob, dim=1)  # [M]
#
#             # 轻量聚类正则
#             gmvae_reg = gmvae_reg + self.gmvae_cluster.entropy_regularization(logits, prob)
#
#             # 每个簇中心（用概率加权均值）
#             centers = []
#             for k in range(self.gmvae_k):
#                 wk = prob[:, k:k+1]  # [M,1]
#                 denom = torch.sum(wk) + 1e-8
#                 ck = torch.sum(wk * feat_cluster, dim=0, keepdim=True) / denom
#                 centers.append(ck)
#             centers = torch.cat(centers, dim=0)  # [K,D]
#
#             target_center = torch.mean(feat_target, dim=0, keepdim=True)  # [1,D]
#
#             # 计算 target 到每个簇中心距离 -> rate
#             dis_list = []
#             for k in range(self.gmvae_k):
#                 d = self._pair_l2(target_center.squeeze(0), centers[k])
#                 dis_list.append(d)
#             dis_tensor = torch.stack(dis_list) + 1e-8
#             dis_rate = (dis_tensor / torch.sum(dis_tensor)) * self.dis_rate_lamda  # [K]
#
#             # 按簇重加权实例特征
#             feat_cluster_new = feat_cluster.clone()
#             for k in range(self.gmvae_k):
#                 idx_k = (hard_idx == k).nonzero(as_tuple=False).squeeze(-1)
#                 if idx_k.numel() > 0:
#                     feat_cluster_new[idx_k] = (1.0 - dis_rate[k]) * feat_cluster_new[idx_k]
#
#             # 写回
#             feat_all_new = feat_all.clone()
#             feat_all_new[:self.non_cluster_num_negative, :] = feat_cluster_new
#
#             min_dis = min_dis + torch.min(dis_rate)
#             non_min_dis = non_min_dis + (torch.sum(dis_rate) - torch.min(dis_rate))
#
#             # bag-level 分类
#             bag_feat = torch.mean(feat_all_new, dim=0, keepdim=True)
#             out = self.head(bag_feat)
#
#         min_dis = min_dis / y.shape[0]
#         non_min_dis = non_min_dis / y.shape[0]
#         gmvae_reg = gmvae_reg / y.shape[0]
#
#         return out, min_dis, non_min_dis, gmvae_reg

#重新修订+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
class SefMIC_Head_Parallel_GMVAE(nn.Module):
    """
    GMVAE-enhanced SefMIC MIL Head.

    Function:
    1. Keep the original classification logic unchanged.
    2. Replace hard Sef clustering with GMVAE soft clustering.
    3. Return additional GMVAE information for visualization when return_vis=True.

    Input:
        x: [N, D], instance features of one WSI bag.

    Default output:
        out, min_dis, non_min_dis, gmvae_reg

    Visualization output:
        out, min_dis, non_min_dis, gmvae_reg, gmvae_info
    """

    def __init__(self, base_model=None, class_num=3, batch_size=2, bags_len=1042,
                 model_stats='train', non_cluster_len=5, dis_rate_lamda=0.01,
                 feat_dim=768, gmvae_k=3, use_distance_reweight=True, use_soft_assignment=True, use_psl=True):
        super(SefMIC_Head_Parallel_GMVAE, self).__init__()

        self.head = base_model.head
        self.batch_size = batch_size
        self.bags_len = bags_len
        self.model_stats = model_stats
        self.non_cluster_num_negative = -non_cluster_len
        self.dis_rate_lamda = dis_rate_lamda
        self.gmvae_k = gmvae_k
        self.feat_dim = feat_dim
        self.use_distance_reweight = bool(use_distance_reweight)
        self.use_soft_assignment = bool(use_soft_assignment)
        self.use_psl = bool(use_psl)

        # Save intermediate GMVAE information for visualization.
        self.last_visual_info = None

        self.gmvae_cluster = GMVAECluster(
            input_size=feat_dim,
            num_classes=gmvae_k,
            hidden_dims=(512, 256),
            init_temp=1.0,
            min_temp=0.5,
            decay_temp_rate=0.005,
            hard_gumbel=False
        )

    def extra_repr(self):
        return (
            "gmvae_k={}, use_soft_assignment={}, use_psl={}, "
            "use_distance_reweight={}"
        ).format(
            self.gmvae_k,
            self.use_soft_assignment,
            self.use_psl,
            self.use_distance_reweight
        )

    def _pair_l2(self, a, b):
        """
        Compute L2 distance between two feature vectors.
        """
        return torch.sqrt(torch.sum((a - b) ** 2) + 1e-12)

    def _normalized_entropy(self, prob):
        """
        prob: [N, K]
        Return normalized entropy in [0, 1].
        """
        eps = 1e-8
        entropy = -torch.sum(prob * torch.log(prob + eps), dim=-1)

        if prob.shape[-1] > 1:
            norm_const = torch.log(
                torch.tensor(
                    float(prob.shape[-1]),
                    device=prob.device,
                    dtype=prob.dtype
                )
            )
            entropy = entropy / (norm_const + eps)

        return entropy

    def _build_degenerate_visual_info(self, feat_all):
        """
        Used when the number of instances is too small for GMVAE clustering.
        This avoids crashes during visualization.
        """
        device = feat_all.device
        dtype = feat_all.dtype
        n_inst = feat_all.shape[0]

        prob_cat = torch.ones(
            (n_inst, self.gmvae_k),
            device=device,
            dtype=dtype
        ) / float(self.gmvae_k)

        cluster_label = torch.argmax(prob_cat, dim=-1)
        cluster_confidence = torch.max(prob_cat, dim=-1).values
        cluster_entropy = self._normalized_entropy(prob_cat)

        distance_to_centers = torch.zeros(
            (n_inst, self.gmvae_k),
            device=device,
            dtype=dtype
        )

        distance_to_assigned = torch.zeros(
            (n_inst,),
            device=device,
            dtype=dtype
        )

        if self.gmvae_k == 2:
            prob_gap = torch.abs(prob_cat[:, 0] - prob_cat[:, 1])
            boundary_score = cluster_entropy * (1.0 - prob_gap)
        else:
            boundary_score = cluster_entropy

        bag_prob_cat = torch.mean(prob_cat, dim=0, keepdim=True)
        bag_boundary_score = torch.mean(boundary_score, dim=0, keepdim=True)

        visual_info = {
            "feats": feat_all.detach(),
            "prob_cat": prob_cat.detach(),
            "cluster_label": cluster_label.detach(),
            "cluster_confidence": cluster_confidence.detach(),
            "cluster_entropy": cluster_entropy.detach(),
            "distance_to_centers": distance_to_centers.detach(),
            "distance_to_assigned": distance_to_assigned.detach(),
            "boundary_score": boundary_score.detach(),
            "bag_prob_cat": bag_prob_cat.detach(),
            "bag_boundary_score": bag_boundary_score.detach()
        }

        return visual_info

    def _build_visual_info(self, feat_all, feat_cluster, feat_target,
                           prob, hard_idx, centers):
        """
        Build GMVAE visualization information.

        feat_all:     [N, D]
        feat_cluster: [M, D]
        feat_target:  [T, D]
        prob:         [M, K]
        hard_idx:     [M]
        centers:      [K, D]
        """
        with torch.no_grad():
            # Distance from clustered instances to all GMVAE centers.
            distance_cluster_to_centers = torch.cdist(feat_cluster, centers)  # [M, K]

            distance_cluster_to_assigned = distance_cluster_to_centers.gather(
                dim=1,
                index=hard_idx.unsqueeze(1)
            ).squeeze(1)  # [M]

            # For target-guiding instances, assign them to nearest GMVAE center.
            # This makes relations/distances have the same length as feat_all.
            if feat_target is not None and feat_target.shape[0] > 0:
                distance_target_to_centers = torch.cdist(feat_target, centers)  # [T, K]
                target_label = torch.argmin(distance_target_to_centers, dim=1)  # [T]

                # Convert distance to soft pseudo-probability.
                target_prob = torch.softmax(-distance_target_to_centers, dim=1)  # [T, K]

                distance_target_to_assigned = distance_target_to_centers.gather(
                    dim=1,
                    index=target_label.unsqueeze(1)
                ).squeeze(1)  # [T]

                prob_all = torch.cat([prob, target_prob], dim=0)  # [N, K]
                cluster_label_all = torch.cat([hard_idx, target_label], dim=0)  # [N]
                distance_to_centers_all = torch.cat(
                    [distance_cluster_to_centers, distance_target_to_centers],
                    dim=0
                )  # [N, K]
                distance_to_assigned_all = torch.cat(
                    [distance_cluster_to_assigned, distance_target_to_assigned],
                    dim=0
                )  # [N]
            else:
                prob_all = prob
                cluster_label_all = hard_idx
                distance_to_centers_all = distance_cluster_to_centers
                distance_to_assigned_all = distance_cluster_to_assigned

            cluster_confidence = torch.max(prob_all, dim=1).values
            cluster_entropy = self._normalized_entropy(prob_all)

            # Boundary score.
            # For K=2, boundary means two latent components are close.
            # For K>2, entropy itself is used as ambiguity score.
            if self.gmvae_k == 2:
                prob_gap = torch.abs(prob_all[:, 0] - prob_all[:, 1])
                boundary_score = cluster_entropy * (1.0 - prob_gap)
            else:
                boundary_score = cluster_entropy

            bag_prob_cat = torch.mean(prob_all, dim=0, keepdim=True)
            bag_boundary_score = torch.mean(boundary_score, dim=0, keepdim=True)

            visual_info = {
                # Instance features.
                "feats": feat_all.detach(),

                # GMVAE posterior probability, shape [N, K].
                "prob_cat": prob_all.detach(),

                # Instance-level GMVAE cluster ID, shape [N].
                "cluster_label": cluster_label_all.detach(),

                # Maximum posterior probability of each instance, shape [N].
                "cluster_confidence": cluster_confidence.detach(),

                # Instance-level posterior entropy, shape [N].
                "cluster_entropy": cluster_entropy.detach(),

                # Distance from each instance to all GMVAE centers, shape [N, K].
                "distance_to_centers": distance_to_centers_all.detach(),

                # Distance from each instance to its assigned GMVAE center, shape [N].
                "distance_to_assigned": distance_to_assigned_all.detach(),

                # Instance-level boundary uncertainty score, shape [N].
                "boundary_score": boundary_score.detach(),

                # Bag-level GMVAE posterior distribution, shape [1, K].
                "bag_prob_cat": bag_prob_cat.detach(),

                # Bag-level boundary uncertainty score, shape [1].
                "bag_boundary_score": bag_boundary_score.detach()
            }

        return visual_info

    def forward(self, x, epoch_idx=0, return_vis=False):
        """
        x: [N, 768] or [1, N, 768]

        return_vis=False:
            return out, min_dis, non_min_dis, gmvae_reg

        return_vis=True:
            return out, min_dis, non_min_dis, gmvae_reg, gmvae_info
        """

        if hasattr(self.gmvae_cluster, "update_temperature"):
            self.gmvae_cluster.update_temperature(epoch_idx)

        # Compatible with [N, D] and [1, N, D].
        if x.dim() == 3:
            if x.shape[0] != 1:
                raise ValueError(
                    "SefMIC_Head_Parallel_GMVAE currently expects one bag at a time. "
                    "Input should be [N, D] or [1, N, D]."
                )
            x = x.squeeze(0)

        if x.dim() != 2:
            raise ValueError(
                "Input x should be a 2D tensor with shape [N, D]."
            )

        y = torch.reshape(x, (1, x.shape[0], x.shape[1]))  # [1, N, D]

        min_dis = torch.zeros((1), device=x.device)
        non_min_dis = torch.zeros((1), device=x.device)
        gmvae_reg = torch.zeros((1), device=x.device)

        # visual_info = None
        # out = None
        #======================================================
        gmvae_info = None
        out = None

        #=======================================================

        for i in range(y.shape[0]):
            feat_all = y[i]  # [N, D]

            # The first N - non_cluster_len instances are used for GMVAE clustering.
            feat_cluster = feat_all[:self.non_cluster_num_negative, :]

            # The last non_cluster_len instances are used as target-guiding instances.
            feat_target = feat_all[self.non_cluster_num_negative:, :]

            # Degenerate protection.
            if feat_cluster.shape[0] < self.gmvae_k or feat_target.shape[0] == 0:
                bag_feat = torch.mean(feat_all, dim=0, keepdim=True)
                out = self.head(bag_feat)

                if return_vis:
                    gmvae_info = self._build_degenerate_visual_info(feat_all)
                    self.last_visual_info = gmvae_info        #visual_info
                    return out, min_dis, non_min_dis, gmvae_reg, gmvae_info           #visual_info
                else:
                    self.last_visual_info = None
                    return out, min_dis, non_min_dis, gmvae_reg

            # -------------------------
            # 1. GMVAE soft clustering
            # -------------------------
            gmvae_out = self.gmvae_cluster(feat_cluster, hard=False)

            prob = gmvae_out["prob_cat"]      # [M, K]
            logits = gmvae_out["logits"]      # [M, K]
            hard_idx = torch.argmax(prob, dim=1)  # [M]

            # PSL / GMVAE entropy regularization.
            # In the w/o PSL ablation, this branch is disabled completely.
            if self.use_psl:
                gmvae_reg = gmvae_reg + self.gmvae_cluster.entropy_regularization(
                    logits,
                    prob
                )

            # -------------------------
            # 2. Compute GMVAE centers
            # -------------------------
            centers = []
            if self.use_soft_assignment:
                # Full model: probability-weighted soft assignment.
                for k in range(self.gmvae_k):
                    wk = prob[:, k:k + 1]  # [M, 1]
                    denom = torch.sum(wk) + 1e-8
                    ck = torch.sum(wk * feat_cluster, dim=0, keepdim=True) / denom
                    centers.append(ck)
            else:
                # w/o soft assignment: detached hard one-hot assignment.
                # The GMVAE inference network is retained; only the center
                # construction is changed from probability weighting to
                # argmax-based hard assignment.
                for k in range(self.gmvae_k):
                    idx_k = (hard_idx == k).nonzero(as_tuple=False).squeeze(-1)
                    if idx_k.numel() > 0:
                        ck = torch.mean(feat_cluster[idx_k], dim=0, keepdim=True)
                    else:
                        # Empty cluster fallback: use the instance with the
                        # highest posterior probability for this cluster.
                        best_idx = torch.argmax(prob[:, k])
                        ck = feat_cluster[best_idx:best_idx + 1]
                    centers.append(ck)

            centers = torch.cat(centers, dim=0)  # [K, D]

            # -------------------------
            # 3. Target-guided distance
            # -------------------------
            target_center = torch.mean(feat_target, dim=0, keepdim=True)  # [1, D]

            dis_list = []
            for k in range(self.gmvae_k):
                d = self._pair_l2(target_center.squeeze(0), centers[k])
                dis_list.append(d)

            dis_tensor = torch.stack(dis_list) + 1e-8  # [K]
            dis_rate = (dis_tensor / torch.sum(dis_tensor)) * self.dis_rate_lamda  # [K]

            # -------------------------
            # 4. Reweight instances
            # -------------------------
            feat_cluster_new = feat_cluster.clone()

            if self.use_distance_reweight:
                for k in range(self.gmvae_k):
                    idx_k = (hard_idx == k).nonzero(as_tuple=False).squeeze(-1)

                    if idx_k.numel() > 0:
                        feat_cluster_new[idx_k] = (1.0 - dis_rate[k]) * feat_cluster_new[idx_k]

            feat_all_new = feat_all.clone()
            feat_all_new[:self.non_cluster_num_negative, :] = feat_cluster_new

            min_dis = min_dis + torch.min(dis_rate)
            non_min_dis = non_min_dis + (
                torch.sum(dis_rate) - torch.min(dis_rate)
            )

            # -------------------------
            # 5. Bag-level classification
            # -------------------------
            bag_feat = torch.mean(feat_all_new, dim=0, keepdim=True)
            out = self.head(bag_feat)

            # -------------------------
            # 6. Save visualization info
            # -------------------------
            if return_vis:
                gmvae_info = self._build_visual_info(
                    feat_all=feat_all,
                    feat_cluster=feat_cluster,
                    feat_target=feat_target,
                    prob=prob,
                    hard_idx=hard_idx,
                    centers=centers
                )
                self.last_visual_info = gmvae_info            #visual_info
            else:
                self.last_visual_info = None

        min_dis = min_dis / y.shape[0]
        non_min_dis = non_min_dis / y.shape[0]
        gmvae_reg = gmvae_reg / y.shape[0]

        if return_vis:
            return out, min_dis, non_min_dis, gmvae_reg, gmvae_info       #visual_info
        else:
            return out, min_dis, non_min_dis, gmvae_reg


# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++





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
# SefMIC_Head_Parallel = SefMIC_Head_Parallel_GMVAE



