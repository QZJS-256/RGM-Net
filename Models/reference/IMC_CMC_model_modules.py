"""
REFERENCE ONLY.

This file came from another project. It is intentionally NOT imported by the
current SefMIC/scMFC runtime. The active implementation transfers only the
IMC ideas into SefMIC_model_modules_scMFC_1027.py and uses a pure-PyTorch
ClusterSequenceEncoder instead of external sequence-model code.
"""

REFERENCE_STATUS = "reference_only"
RUNTIME_IMPORTED = False

# Original external source retained below as comments:
# ############################# IMC_CMO models function ##############################
# #### Attempt: creating IMC_CMO model by loading pretrained weight for searching the best learning rate
# import time
# 
# ########################## API Section #########################
# from Models.SwinT_models.models.swin_transformer import SwinTransformer
# from torch import nn
# import torch
# from torchsummaryX import summary
# import random
# import torch.nn.functional as F
# import numpy as np
# from Models.PDP_loss import PDP_Loss
# from Models.Mamba_models.mamba import Mamba, MambaConfig
# 
# 
# class Mamba_Causal_Cluster(nn.Module):
#     def __init__(self, k_nums = 3, sel_dis = 'liad', train_iters = 50, p = 1, feature_lens = 768,
#                  d_model = 2, class_num = 3):
#         super(Mamba_Causal_Cluster, self).__init__()
#         self.k_nums = k_nums
#         self.sel_dis = sel_dis
#         self.train_iters = train_iters
#         self.p = p
#         self.feature_lens = feature_lens
#         self.cluster_cau_blcok_0 = Mamba(MambaConfig(d_model=768, n_layers=d_model, pscan=True))
#         self.cluster_cau_blcok_1 = Mamba(MambaConfig(d_model=768, n_layers=d_model, pscan=True))
#         self.head_c0 = nn.Linear(in_features=768, out_features=class_num)
#         self.head_c1 = nn.Linear(in_features=768, out_features=class_num)
#         self.class_num = class_num
#         nn.init.kaiming_normal(self.head_c0.weight)
#         nn.init.kaiming_normal(self.head_c1.weight)
# 
#     def l2_distance(self, x, y):
#         return torch.squeeze(torch.sqrt((x - y).permute(1, 0) @ (x - y)))
# 
#     def l2_distance_mat_ver(self, x, y):
#         x_y = x - y.expand(x.shape[0], -1)
#         x_y_2 = x_y ** 2
#         dis_sum = torch.sum(x_y_2, dim=1)
#         dis_sqrt = torch.sqrt(dis_sum)
#         dis_value = dis_sqrt.reshape(dis_sqrt.shape[0], 1)
#         return dis_value
# 
#     def l1_distance(self, x, y):
#         return torch.sum(torch.abs(x - y))
# 
#     def lmax_distance(self, x, y):
#         return torch.max(torch.abs(x - y))
# 
#     def lp_distance(self, x, y, p):
#         lp_sum = 0
#         for i in range(int(x.shape[0])):
#             lp_sum += (x[i] - y[i]) ** p
#         lp_sum = torch.abs(lp_sum) ** (1 / p)
#         return lp_sum
# 
#     def init_cluster_centre(self, x, k_num):
#         y_shape = x.shape[1]
#         clus_center = torch.zeros((1, y_shape)).cuda()
#         for i in range(k_num):
#             clus_center_k = torch.zeros((1, 1)).cuda()
#             for j in range(y_shape):
#                 clus_center_inter = torch.tensor(random.uniform(torch.max(x[:, j]), torch.min(x[:, j])))
#                 clus_center_inter = torch.reshape(clus_center_inter, (1, 1)).cuda()
#                 clus_center_k = torch.cat((clus_center_k, clus_center_inter), dim=1)
#             clus_center_k = clus_center_k[:, 1:]
#             clus_center = torch.cat((clus_center, clus_center_k))
#         clus_center = clus_center[1:, :]
#         return clus_center
# 
#     def init_cluster_centre_simple(self, x, k_num):
#         y_shape = x.shape[1]
#         clus_center = torch.randn((k_num, y_shape)).cuda()
#         return clus_center
# 
#     def assign_data_point(self, x, init_cluster_cen):
#         assigned_set = {}
#         for i in range(init_cluster_cen.shape[0]):
#             assigned_set[str(i)] = []
# 
#         for i in range(x.shape[0]):
#             cont_dis = torch.zeros((1, 1)).cuda()
#             for j in range(init_cluster_cen.shape[0]):
#                 if self.sel_dis == 'l2':
#                     dis_value = \
#                     self.l2_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1))
#                 elif self.sel_dis == 'l1':
#                     dis_value = \
#                     self.l1_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1))
#                 elif self.sel_dis == 'lp':
#                     dis_value = \
#                 self.lp_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1), p=self.p)
#                 elif self.sel_dis == 'lmax':
#                     dis_value = \
#                     self.lmax_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1))
#                 elif self.sel_dis == 'liad':
#                     self.instance_adaptive_distance(x[i, :].reshape(x.shape[1], 1), init_cluster_cen[j, :].reshape(x.shape[1], 1))
#                 else:
#                     print('assign_data_point error!!!')
#                 cont_dis = torch.cat((cont_dis, dis_value.reshape(1, 1)))
#             cont_dis = cont_dis[1:, :]
#             max_id = torch.argmin(cont_dis).cpu().numpy()
#             assigned_set[str(max_id)].append(i)
#         return assigned_set
# 
#     def assign_data_point_mat_ver(self, x, init_cluster_cen):
#         assigned_set = {}
#         init_cluster_order_matrix = torch.zeros((x.shape[0], 1)).cuda()
#         for i in range(init_cluster_cen.shape[0]):
#             assigned_set[str(i)] = []
#             if self.sel_dis == 'l2':
#                 dis_value = self.l2_distance_mat_ver(x, init_cluster_cen[i])
#             else:
#                 assert print('assign_data_point_mat_ver error!!!')
#             init_cluster_order_matrix = torch.cat((init_cluster_order_matrix, dis_value), dim=1)
#         init_cluster_order_matrix = init_cluster_order_matrix[:, 1:]
#         init_cluster_order = torch.argmin(init_cluster_order_matrix, dim=1)
#         for i in range(init_cluster_cen.shape[0]):
#             k = torch.nonzero(init_cluster_order == torch.tensor(i)).detach().cpu().numpy()
#             k = list(k.reshape((k.shape[0])))
#             assigned_set[str(i)] = k
#         return assigned_set
# 
#     def upgrade_cluster_centre(self, x, assigned_set):
#         new_centre = torch.zeros((1, x.shape[1])).cuda()
#         for i in range(len(assigned_set)):
#             new_inter = torch.mean(x[assigned_set[str(i)], :], dim=0)
#             new_centre = torch.cat((new_centre, new_inter.reshape(1, x.shape[1])))
#         new_centre = new_centre[1:, :]
#         return new_centre
# 
#     def forward(self, x):
#         k = self.k_nums
#         clus_center = self.init_cluster_centre(x, self.k_nums)
#         for train_i in range(self.train_iters):
#             assigned_set = self.assign_data_point_mat_ver(x, clus_center)
#             new_centre = self.upgrade_cluster_centre(x, assigned_set)
#             if torch.mean(new_centre) == torch.mean(clus_center):
#                 break
#             else:
#                 clus_center = new_centre
#         #print('train_i:', train_i)
#         assign_y_0 = x[assigned_set['0'], :]
#         assign_y_1 = x[assigned_set['1'], :]
#         # print(assign_y_0.shape, assign_y_1.shape)
# 
#         if assign_y_0.shape == (0, 768) or assign_y_1.shape == (0, 768):
#             c0_feats = torch.zeros((1, 768)).cuda()
#             c1_feats = torch.zeros((1, 768)).cuda()
#             assign_y_0 = torch.zeros((1, 768)).cuda()
#             assign_y_1 = torch.zeros((1, 768)).cuda()
#             c0_proba = torch.zeros((1, self.class_num)).cuda()
#             c1_proba = torch.zeros((1, self.class_num)).cuda()
#         else:
#             assign_y_0_exp = torch.concat((assign_y_0, torch.randn(1, assign_y_0.shape[1]).cuda()), dim=0)
#             assign_y_1_exp = torch.concat((assign_y_1, torch.randn(1, assign_y_1.shape[1]).cuda()), dim=0)
#             c0_feats_all = self.cluster_cau_blcok_0(assign_y_0_exp.reshape((1, assign_y_0_exp.shape[0],
#                                                                             assign_y_0_exp.shape[1])))
#             c1_feats_all = self.cluster_cau_blcok_1(assign_y_1_exp.reshape((1, assign_y_1_exp.shape[0],
#                                                                             assign_y_1_exp.shape[1])))
#             c0_feats = c0_feats_all[:, -1] * 1
#             c1_feats = c1_feats_all[:, -1] * 1
#             c0_proba = self.head_c0(c0_feats)
#             c1_proba = self.head_c1(c1_feats)
# 
#         return c0_feats, c1_feats, c0_proba, c1_proba, assign_y_0, assign_y_1, assigned_set
# 
# class Mean_Layer(nn.Module):
#     def __init__(self, dim = 1, keepdim = True):
#         super(Mean_Layer, self).__init__()
#         self.dim = dim
#         self.keepdim = keepdim
# 
#     def forward(self, x):
#         y = torch.mean(x, dim=self.dim, keepdim=self.keepdim)
#         return y
# 
# class IMC_CMO_Head_Parallel(nn.Module):
#     def __init__(self, base_model = None, class_num = 3, bags_len = 1042, model_stats = 'train',
#                  proba_dis_gama = 0.5, batch_size = 2, clus_sum_gama = 0.3, d_model = 2, train_iters = 50, explain_gamma=0.2,
#                  test_seed=1):
#         super(IMC_CMO_Head_Parallel, self).__init__()
#         self.head = base_model.head
#         self.bags_len = bags_len
#         self.class_num = class_num
#         self.model_stats = model_stats
#         self.batch_size = batch_size
#         # self.head_sum = nn.Linear(in_features=768, out_features=class_num)
#         # nn.init.kaiming_normal_(self.head_sum.weight)
#         self.clus_sum_gama = clus_sum_gama
#         self.proba_dis_gama = proba_dis_gama
#         self.explain_gamma = explain_gamma
#         self.test_seed = test_seed
#         self.pooling = Mean_Layer(dim=0, keepdim=True)
#         self.mcc_block = Mamba_Causal_Cluster(k_nums=2, sel_dis='l2', d_model=d_model,
#                                               class_num=class_num, train_iters = train_iters)
# 
#     def get_relat_clus_fail(self, input_y, assign_set_list):
#         if self.model_stats == 'test':
#             dis_all_list = []
#             centre_inst = torch.mean(input_y, dim=0, keepdim=True).permute(1, 0)
#             # print(prior_inst.shape)
#             for tensor_i in range(input_y.shape[0]):
#                 dis_all_i = self.mcc_block.l2_distance(input_y[tensor_i, :].reshape(input_y.shape[1], 1), centre_inst)
#                 dis_all_list.append(dis_all_i.detach().cpu().numpy())
#             assign_set_list.append(dis_all_list)
#         else:
#             pass
# 
#     def get_relat_clus_succ(self, assign_y_0, assign_y_1, assign_sets, assign_set_list):
#         if self.model_stats == 'test':
#             total_instances = len(assign_sets['0']) + len(assign_sets['1'])
#             dis_all_np = np.zeros((total_instances, 1))
#             centre_0 = torch.mean(assign_y_0, dim=0, keepdim=True).permute(1, 0)
#             centre_1 = torch.mean(assign_y_1, dim=0, keepdim=True).permute(1, 0)
#             # print(prior_inst.shape)
#             for tensor_i, origin_idx in enumerate(assign_sets['0']):
#                 inter_tens = assign_y_0[tensor_i, :].reshape(assign_y_0.shape[1], 1)
#                 #print(inter_tens.shape, centre_0.shape)
#                 dis_all_i = self.mcc_block.l2_distance(inter_tens, centre_0)
#                 dis_all_np[origin_idx] = dis_all_i.detach().cpu().numpy()
# 
#             for tensor_i, origin_idx in enumerate(assign_sets['1']):
#                 dis_all_i = self.mcc_block.l2_distance(
#                     assign_y_1[tensor_i, :].reshape(assign_y_1.shape[1], 1),
#                     centre_1
#                 )
#                 dis_all_np[origin_idx] = dis_all_i.detach().cpu().numpy()
# 
#             assign_set_list.append(dis_all_np.tolist())
#         else:
#             pass
# 
#     def forward(self, x):
#         assign_set_list = []
#         empty_cluster = False
#         if self.model_stats == 'train':
#             pass
#         elif self.model_stats == 'test':
#             from Utils.Setup_Seed import setup_seed
#             setup_seed(self.test_seed)
#         else:
#             print('error!!!!')
# 
#         if x.dim() == 3:
#             y = torch.reshape(x, (x.shape[1], x.shape[2]))
#         else:
#             y = x + 0
#             y_instances = y.clone()
# 
#             c0_feats, c1_feats, c0_proba, c1_proba, assign_y_0, assign_y_1, assigned_set = self.mcc_block.forward(y.clone())
#             assign_set_list.append(assigned_set)
#             y = self.pooling(y)
#             y_proba = self.head(y)
#             empty_cluster = len(assigned_set['0']) == 0 or len(assigned_set['1']) == 0
#             # print(assign_y_0.shape, assign_y_1.shape)  # into 2 cluster groups with 768 feat_dim
#             # print(c0_feats.shape, c1_feats.shape)    # both in [1,768]
#             # print(c0_proba.shape, c1_proba.shape)     # both in [1,3]
#             if len(assigned_set['0']) == 0:
#                 assign_set_list.append(1)
#                 self.get_relat_clus_fail(y_instances, assign_set_list)
#                 d_proba_0 = torch.sum((y_proba - c0_proba) ** 2)
#                 d_proba_1 = torch.sum((y_proba - c1_proba) ** 2)
#             elif len(assigned_set['1']) == 0:
#                 assign_set_list.append(0)
#                 self.get_relat_clus_fail(y_instances, assign_set_list)
#                 d_proba_0 = torch.sum((y_proba - c0_proba) ** 2)
#                 d_proba_1 = torch.sum((y_proba - c1_proba) ** 2)
#             else:
#                 # KL divergence
#                 T = 2.0
#                 log_y = F.log_softmax(y_proba / T, dim=-1)
#                 c0 = F.softmax(c0_proba / T, dim=-1)
#                 c1 = F.softmax(c1_proba / T, dim=-1)
#                 d_proba_0 = F.kl_div(log_y, c0, reduction='batchmean') * (T * T)
#                 d_proba_1 = F.kl_div(log_y, c1, reduction='batchmean') * (T * T)
#                 cluster_list = [d_proba_0, d_proba_1]
#                 cluster_dis = torch.stack(cluster_list)
#                 min_ord = int(torch.argmin(cluster_dis.clone()))
#                 # max_ord = int(torch.argmax(cluster_dis.clone()))
#                 assign_set_list.append(min_ord)
#                 self.get_relat_clus_succ(assign_y_0, assign_y_1, assigned_set, assign_set_list)
# 
# 
# 
#         if empty_cluster:
#             active_explain_reg = torch.zeros_like(d_proba_0)
#             y_sum = y
#             d_proba_loss = torch.minimum(d_proba_0, d_proba_1) * self.proba_dis_gama
#         elif d_proba_1 > d_proba_0: #small --> tumor; large ---> non-tumor
#             with torch.no_grad():
#                 ape_shap = PDP_Loss(in_dim=768, num_classes=self.class_num, pdp_steps=20, head=self.mcc_block.head_c0)
#                 active_explain_reg = ape_shap.compute_explain_loss(assign_y_0) * self.explain_gamma
#             y_sum = y + self.clus_sum_gama * torch.mean(assign_y_0, dim=0, keepdim=True)
#             d_proba_loss = d_proba_0 * self.proba_dis_gama
#         else:
#             with torch.no_grad():
#                 ape_shap = PDP_Loss(in_dim=768, num_classes=self.class_num, pdp_steps=20, head=self.mcc_block.head_c1)
#                 active_explain_reg = ape_shap.compute_explain_loss(assign_y_1) * self.explain_gamma
#             y_sum = y + self.clus_sum_gama * torch.mean(assign_y_1, dim=0, keepdim=True)
#             d_proba_loss = d_proba_1 * self.proba_dis_gama
# 
#         # y_sum = self.head_sum(y_sum)
#         y_sum = self.head(y_sum)
#         if self.model_stats == 'test':
#             try:
#                 print(assign_set_list[2].shape)
#             except:
#                 print('instance_important:', len(assign_set_list[2]))
# 
#         return y_sum, d_proba_loss, active_explain_reg, assign_set_list
# 
# 
# class IMC_CMO_Feature_Parallel_Kidney(nn.Module):
#     def __init__(self, base_model=None):
#         super(IMC_CMO_Feature_Parallel_Kidney, self).__init__()
#         self.frozen_layers = torch.nn.Sequential(
#             base_model.patch_embed, base_model.pos_drop, base_model.layers[0].blocks[0], base_model.layers[0].blocks[1],
#             base_model.layers[0].downsample, base_model.layers[1].blocks[0], base_model.layers[1].blocks[1],
#             base_model.layers[1].downsample, base_model.layers[2].blocks[0], base_model.layers[2].blocks[1],
#             base_model.layers[2].blocks[2], base_model.layers[2].blocks[3]
#         )
#         self.training_layers = torch.nn.Sequential(
#             base_model.layers[2].blocks[4], base_model.layers[2].blocks[5], base_model.layers[2].downsample,
#             base_model.layers[3].blocks[0], base_model.layers[3].blocks[1], base_model.norm
#         )
#         self.avgp = nn.AvgPool1d(kernel_size=49, stride=49)
# 
#     def training_func(self, x):
#         with torch.no_grad():
#             y = self.frozen_layers(x)
# 
#         y = self.training_layers(y)
#         y = self.avgp(y.permute(0, 2, 1))
#         y = torch.reshape(y, (y.shape[0], y.shape[1]))
#         return y
# 
#     def forward(self, x, con_l):
#         y = self.training_func(x)
#         return y
# 
# 
# class IMC_CMO_Feature_Parallel_BCNB(nn.Module):
#     def __init__(self, base_model=None):
#         super(IMC_CMO_Feature_Parallel_BCNB, self).__init__()
#         self.frozen_layers = torch.nn.Sequential(
#             base_model.patch_embed, base_model.pos_drop, base_model.layers[0].blocks[0], base_model.layers[0].blocks[1],
#             base_model.layers[0].downsample, base_model.layers[1].blocks[0], base_model.layers[1].blocks[1],
#             base_model.layers[1].downsample, base_model.layers[2].blocks[0], base_model.layers[2].blocks[1],
#             base_model.layers[2].blocks[2], base_model.layers[2].blocks[3], base_model.layers[2].blocks[4],
#             base_model.layers[2].blocks[5], base_model.layers[2].blocks[6], base_model.layers[2].blocks[7],
#             base_model.layers[2].blocks[8], base_model.layers[2].blocks[9], base_model.layers[2].blocks[10],
#             base_model.layers[2].blocks[11], base_model.layers[2].blocks[12], base_model.layers[2].blocks[13],
#             base_model.layers[2].blocks[14]
#         )
#         self.training_layers = torch.nn.Sequential(
#             base_model.layers[2].blocks[15], base_model.layers[2].blocks[16], base_model.layers[2].blocks[17],
#             base_model.layers[2].downsample, base_model.layers[3].blocks[0], base_model.layers[3].blocks[1],
#             base_model.norm
#         )
#         self.avgp = nn.AvgPool1d(kernel_size=49, stride=49)
# 
#     def training_func(self, x):
#         with torch.no_grad():
#             y = self.frozen_layers(x)
# 
#         y = self.training_layers(y)
#         y = self.avgp(y.permute(0, 2, 1))
#         y = torch.reshape(y, (y.shape[0], y.shape[1]))
#         return y
# 
#     def forward(self, x, con_l):
#         y = self.training_func(x)
#         return y
# 
# 
# class IMC_CMO_Feature_Parallel_AMU(nn.Module):
#     def __init__(self, base_model=None):
#         super(IMC_CMO_Feature_Parallel_AMU, self).__init__()
#         self.layers_0 = base_model.layers[0]
#         self.layers_1 = base_model.layers[1]
#         self.layers_2 = base_model.layers[2]
#         self.layers_3 = base_model.layers[3]
#         self.patch_embed = base_model.patch_embed
#         self.pos_drop = base_model.pos_drop
#         self.norm = base_model.norm
#         self.avgp = nn.AvgPool1d(kernel_size=9, stride=9)
# 
#     def forward(self, x, con_l):
#         y = self.patch_embed(x)
#         y = self.pos_drop(y)
#         y = self.layers_0(y)
#         y = self.layers_1(y)
#         y = self.layers_2(y)
#         y = self.layers_3(y)
#         y = self.norm(y)
#         y = self.avgp(y.permute(0, 2, 1))
#         y = torch.reshape(y, (y.shape[0], y.shape[1]))
#         return y
# 
# 
# class IMC_CMO_Feature_Parallel_Public(nn.Module):
#     def __init__(self, base_model=None, pre_hot = 1):
#         super(IMC_CMO_Feature_Parallel_Public, self).__init__()
#         self.layers_1 = torch.nn.Sequential(
#             base_model.patch_embed, base_model.pos_drop, base_model.layers[0].blocks[0],
#             base_model.layers[0].blocks[1], base_model.layers[0].downsample, base_model.layers[1].blocks[0],
#             base_model.layers[1].blocks[1], base_model.layers[1].downsample,  base_model.layers[2].blocks[0],
#             base_model.layers[2].blocks[1], base_model.layers[2].blocks[2], base_model.layers[2].blocks[3],
# 
#         )
#         self.layers_2 = torch.nn.Sequential(
#             base_model.layers[2].blocks[4], base_model.layers[2].blocks[5],
#             base_model.layers[2].downsample, base_model.layers[3].blocks[0], base_model.layers[3].blocks[1],
#             base_model.norm
#         )
#         self.avgp = nn.AvgPool1d(kernel_size=49, stride=49)
#         self.pre_hot = pre_hot
# 
#     def training_func_1(self, x):
#         y = self.layers_1(x)
# 
#         with torch.no_grad():
#             y = self.layers_2(y)
# 
#         #print(y.shape)
#         y = self.avgp(y.permute(0, 2, 1))
#         y = torch.reshape(y, (y.shape[0], y.shape[1]))
#         return y
# 
#     def training_func_2(self, x):
#         with torch.no_grad():
#             y = self.layers_1(x)
# 
#         y = self.layers_2(y)
# 
#         #print(y.shape)
#         y = self.avgp(y.permute(0, 2, 1))
#         y = torch.reshape(y, (y.shape[0], y.shape[1]))
#         return y
# 
#     def forward(self, x, con_l):
#         if con_l <= self.pre_hot:
#             y = self.training_func_1(x)
#         else:
#             y = self.training_func_2(x)
#         return y
# 
# 
# class IMC_CMO_Head_Parallel_simple(nn.Module):
#     def __init__(self, base_model = None, class_num = 3):
#         super(IMC_CMO_Head_Parallel_simple, self).__init__()
#         self.head = base_model.head
# 
#     def forward(self, x):
#         y = torch.mean(x, dim=0, keepdim=True)
#         y = torch.reshape(y, (y.shape[0], y.shape[1]))
#         y = self.head(y)
#         return y
# 
# 
# class IMC_CMO_Head_Parallel_visual(nn.Module):
#     def __init__(self, base_model = None, class_num = 3):
#         super(IMC_CMO_Head_Parallel_visual, self).__init__()
#         self.head = base_model.head
# 
#     def forward(self, x):
#         y = torch.mean(x, dim=1, keepdim=True)
#         return y
# 
# 
# class Baseline_Head_Parallel(nn.Module):
#     def __init__(self, base_model = None, class_num = 3):
#         super(Baseline_Head_Parallel, self).__init__()
#         self.head = base_model.head
# 
#     def forward(self, x):
#         y = torch.mean(x, dim=0, keepdim=True)
#         y = torch.reshape(y, (y.shape[0], y.shape[1]))
#         y = self.head(y)
#         return y
# 
# 
# if __name__ == '__main__':
#     swinT_base = SwinTransformer(img_size=224, patch_size=4, in_chans=3, num_classes=3,
#                                  embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
#                                  window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
#                                  drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
#                                  norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
#                                  use_checkpoint=False, fused_window_process=False)
#     IMC_CMO_net = IMC_CMO_Feature_Parallel_CAMELYON16(swinT_base)
#     print(IMC_CMO_net)
# 
#     x = torch.randn((50, 3, 224, 224))
#     y = IMC_CMO_net(x, con_l = 2)
#     print(y.shape)
# 
# 
# 
