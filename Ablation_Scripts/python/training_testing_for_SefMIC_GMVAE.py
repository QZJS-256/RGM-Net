############################# training_testing_functions ##############################
#### Attempt: training&testing functions for SefMIC models (GMVAE version)

########################## API Section #########################
import torch
from torch import nn
import time
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve
from sklearn.decomposition import PCA
import numpy as np
from torch import optim
import pandas as pd
import random
import warnings
import os
import joblib



warnings.filterwarnings('ignore')


########################## seed_function #########################
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


########################## learning functions #########################
def vit_lr_schedule(epoch):
    if epoch < 80:
        lr = 1e-5
    elif epoch < 90:
        lr = 1e-6
    else:
        lr = 1e-7
    return lr


def one_hot(org_x=None, pre_dim=3):
    one_x = np.zeros((org_x.shape[0], pre_dim))
    for i in range(org_x.shape[0]):
        one_x[i, int(org_x[i])] = 1
    return one_x


# def _forward_head(mil_head, feat_tensor, epoch_idx=0):
#     """
#     统一兼容旧Head与GMVAE Head:
#     返回:
#       bag_logit: [1, num_class]
#       min_dis, non_min_dis, gmvae_reg: scalar tensor
#     """
#     head_out = mil_head(feat_tensor, epoch_idx) if 'GMVAE' in mil_head.__class__.__name__ else mil_head(feat_tensor)
#     if len(head_out) == 4:
#         bag_logit, min_dis, non_min_dis, gmvae_reg = head_out
#     else:
#         bag_logit, min_dis, non_min_dis = head_out
#         gmvae_reg = torch.zeros(1, device=bag_logit.device)
#     return bag_logit, min_dis, non_min_dis, gmvae_reg

#修订================================================================================
def _to_loss_scalar(x, device):
    """
    将 min_dis / non_min_dis / gmvae_reg 统一转换为可参与 loss 的 scalar tensor。
    """
    if torch.is_tensor(x):
        return x.mean()
    return torch.tensor(float(x), device=device)


def _forward_head(mil_head, feats, epoch_idx=0, return_vis=False):
    """
    兼容普通 SefMIC Head 与 GMVAE Head。

    返回:
        pred: [1, num_class]
        min_dis: scalar tensor
        non_min_dis: scalar tensor
        gmvae_reg: scalar tensor
        gmvae_info: dict or None
    """

    head_out = None
    last_error = None

    # 兼容以下几种 forward 写法：
    # 1. mil_head(feats, epoch_idx, return_vis=True)
    # 2. mil_head(feats, return_vis=True)
    # 3. mil_head(feats, epoch_idx)
    # 4. mil_head(feats)
    call_patterns = [
        ((feats, epoch_idx), {'return_vis': return_vis}),
        ((feats,), {'return_vis': return_vis}),
        ((feats, epoch_idx), {}),
        ((feats,), {})
    ]

    for args, kwargs in call_patterns:
        try:
            head_out = mil_head(*args, **kwargs)
            break
        except TypeError as e:
            last_error = e
            continue

    if head_out is None:
        raise last_error

    gmvae_info = None

    if isinstance(head_out, tuple):
        if len(head_out) == 5:
            pred, min_dis, non_min_dis, gmvae_reg, gmvae_info = head_out
        elif len(head_out) == 4:
            pred, min_dis, non_min_dis, gmvae_reg = head_out
        elif len(head_out) == 3:
            pred, min_dis, non_min_dis = head_out
            gmvae_reg = torch.zeros((), device=pred.device)
        else:
            raise RuntimeError("Unexpected GMVAE head output length: {}".format(len(head_out)))
    else:
        pred = head_out
        min_dis = torch.zeros((), device=pred.device)
        non_min_dis = torch.zeros((), device=pred.device)
        gmvae_reg = torch.zeros((), device=pred.device)

    min_dis = _to_loss_scalar(min_dis, pred.device)
    non_min_dis = _to_loss_scalar(non_min_dis, pred.device)
    gmvae_reg = _to_loss_scalar(gmvae_reg, pred.device)

    # 如果 head 没有直接返回 gmvae_info，但在模块中缓存了 last_visual_info，也尝试读取
    if gmvae_info is None and return_vis:
        head_model = mil_head.module if hasattr(mil_head, 'module') else mil_head
        gmvae_info = getattr(head_model, 'last_visual_info', None)

    return pred, min_dis, non_min_dis, gmvae_reg, gmvae_info


#===============================================================================



def _extract_instance_feature(mil_feature, img_data, epoch_idx, input_len, device):
    """
    从一个img_data中提取实例特征，返回形状 [N, 768]
    """
    feat_collect = torch.zeros((1, 768), device=device)

    if img_data.shape[0] <= input_len:
        feat_collect = torch.cat((feat_collect, mil_feature(img_data.cuda(), epoch_idx)), dim=0)
    else:
        xxx_count = int(img_data.shape[0] / input_len)
        for img_data_i in range(xxx_count):
            part = img_data[input_len * img_data_i:(input_len * (img_data_i + 1)), :, :, :].cuda()
            kkk = mil_feature(part, epoch_idx)
            feat_collect = torch.cat((feat_collect, kkk), dim=0)

        if xxx_count * input_len < img_data.shape[0]:
            tail = img_data[xxx_count * input_len:, :, :, :].cuda()
            k = mil_feature(tail, epoch_idx)
            feat_collect = torch.cat((feat_collect, k), dim=0)

    feat_collect = feat_collect[1:]  # 去掉占位
    return feat_collect


def view_results_sefmic_parallel(mil_feature=None, mil_head=None, train_loader=None, data_parallel=False,
                                 loss_fn=None, proba_mode=False, gpu_device=None, proba_value=0.85,
                                 batch_size=4, bags_len=100, input_len=1000, num_class=2, gmvae_reg_weight=0.01):
    mil_feature.eval()
    mil_head.eval()

    train_acc = []
    train_loss = []
    pre_y_sum = np.zeros((1, num_class))
    label_sum = np.zeros(1)

    with torch.no_grad():
        for train_img_list, train_label in train_loader:
            train_label = train_label.cuda().long()

            bag_logits_list = []
            min_dis_list = []
            non_min_dis_list = []
            gmvae_reg_list = []

            for train_img in train_img_list:
                feat_tensor = _extract_instance_feature(
                    mil_feature=mil_feature,
                    img_data=train_img,
                    epoch_idx=0,
                    input_len=input_len,
                    device=train_label.device
                )

                if feat_tensor.shape[0] == 0:
                    continue

                bag_logit, min_dis, non_min_dis, gmvae_reg, _ = _forward_head(
                    mil_head,
                    feat_tensor,
                    epoch_idx=0,
                    return_vis=False
                )

                bag_logits_list.append(bag_logit)
                min_dis_list.append(min_dis)
                non_min_dis_list.append(non_min_dis)
                gmvae_reg_list.append(gmvae_reg)

            if len(bag_logits_list) == 0:
                continue

            train_pre_sum = torch.stack(bag_logits_list, dim=0).mean(dim=0)  # [1, num_class]
            min_dis = torch.stack(min_dis_list).mean()
            non_min_dis = torch.stack(non_min_dis_list).mean()
            gmvae_reg = torch.stack(gmvae_reg_list).mean()

            # total_loss = loss_fn(train_pre_sum, train_label, ) + min_dis - non_min_dis + 0.01 * gmvae_reg
            total_loss = loss_fn(train_pre_sum, train_label) + min_dis - non_min_dis + gmvae_reg_weight * gmvae_reg
            train_loss.append(total_loss.detach().cpu().item())

            if proba_mode:
                prob = torch.softmax(train_pre_sum, dim=1)
                train_pre_label = torch.argmax(prob, dim=1)
                for proba_in in range(train_pre_label.shape[0]):
                    if prob[proba_in, train_pre_label[proba_in]] < torch.tensor(proba_value, device=prob.device):
                        train_pre_label[proba_in] = torch.tensor(3, device=prob.device)
            else:
                train_pre_label = torch.argmax(train_pre_sum, dim=1)

            train_acc.append(accuracy_score(
                train_label.detach().cpu().numpy(),
                train_pre_label.detach().cpu().numpy()
            ))

            pre_y_sum = np.concatenate((pre_y_sum, train_pre_sum.detach().cpu().numpy()), axis=0)
            label_sum = np.concatenate((label_sum, train_label.reshape(-1).detach().cpu().numpy()), axis=0)

    pre_y_sum = pre_y_sum[1:, :]
    label_sum = label_sum[1:]
    return train_acc, train_loss, label_sum, pre_y_sum

# 新增可视化结果保存函数
# #+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def _tensor_to_numpy(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _get_gmvae_value(gmvae_info, key_list):
    if gmvae_info is None:
        return None
    for key in key_list:
        if key in gmvae_info:
            return gmvae_info[key]
    return None


def _parse_gmvae_visual_info(feat_tensor, gmvae_info):
    """
    将 GMVAE head 输出的 gmvae_info 统一转换成 numpy 格式。

    返回:
        feats_np: [M, D]
        cluster_np: [M]
        distance_np: [M]
        prob_cat_np: [M, K]
        entropy_np: [M]
        boundary_np: [M]
    """

    feats_np = _tensor_to_numpy(feat_tensor)
    if feats_np.ndim == 3:
        feats_np = feats_np[0]

    M = feats_np.shape[0]

    prob_cat = _get_gmvae_value(gmvae_info, ['prob_cat'])
    cluster_label = _get_gmvae_value(gmvae_info, ['cluster_label', 'cluster_id'])
    entropy = _get_gmvae_value(gmvae_info, ['cluster_entropy', 'entropy'])
    boundary_score = _get_gmvae_value(gmvae_info, ['boundary_score'])
    distance_assigned = _get_gmvae_value(gmvae_info, ['distance_to_assigned', 'assigned_dist'])
    distance_centers = _get_gmvae_value(gmvae_info, ['distance_to_centers', 'dist_to_centers'])

    prob_cat_np = _tensor_to_numpy(prob_cat)
    cluster_np = _tensor_to_numpy(cluster_label)
    entropy_np = _tensor_to_numpy(entropy)
    boundary_np = _tensor_to_numpy(boundary_score)
    distance_np = _tensor_to_numpy(distance_assigned)
    distance_centers_np = _tensor_to_numpy(distance_centers)

    if prob_cat_np is not None and prob_cat_np.ndim == 3:
        prob_cat_np = prob_cat_np[0]

    if cluster_np is not None and cluster_np.ndim == 2:
        cluster_np = cluster_np[0]

    if entropy_np is not None and entropy_np.ndim == 2:
        entropy_np = entropy_np[0]

    if distance_np is not None and distance_np.ndim == 2:
        distance_np = distance_np[0]

    if boundary_np is not None:
        boundary_np = np.asarray(boundary_np)
        if boundary_np.ndim == 2:
            boundary_np = boundary_np[0]
        elif boundary_np.ndim == 0:
            boundary_np = np.ones(M) * float(boundary_np)

    # 如果没有 cluster_label，则由 prob_cat 得到
    if cluster_np is None:
        if prob_cat_np is not None:
            cluster_np = np.argmax(prob_cat_np, axis=1)
        else:
            cluster_np = np.zeros(M, dtype=np.int64)

    # 如果没有 entropy，则由 prob_cat 计算
    if entropy_np is None:
        if prob_cat_np is not None:
            eps = 1e-8
            K = prob_cat_np.shape[1]
            entropy_np = -np.sum(prob_cat_np * np.log(prob_cat_np + eps), axis=1)
            if K > 1:
                entropy_np = entropy_np / np.log(K)
        else:
            entropy_np = np.zeros(M, dtype=np.float32)

    # 如果没有 distance_to_assigned，则尝试从 distance_to_centers 中取对应簇距离
    if distance_np is None:
        if distance_centers_np is not None:
            if distance_centers_np.ndim == 3:
                distance_centers_np = distance_centers_np[0]
            distance_np = distance_centers_np[np.arange(M), cluster_np.astype(np.int64)]
        elif prob_cat_np is not None:
            confidence = np.max(prob_cat_np, axis=1)
            distance_np = 1.0 - confidence
        else:
            distance_np = np.zeros(M, dtype=np.float32)

    # 如果没有 boundary_score，则用 entropy 作为边界不确定性
    if boundary_np is None:
        if prob_cat_np is not None and prob_cat_np.shape[1] == 2:
            prob_gap = np.abs(prob_cat_np[:, 0] - prob_cat_np[:, 1])
            boundary_np = entropy_np * (1.0 - prob_gap)
        else:
            boundary_np = entropy_np

    return feats_np, cluster_np, distance_np, prob_cat_np, entropy_np, boundary_np


def _pca_transform_list(feats_list, n_components):
    result = []

    for feat_i in feats_list:
        feat_i = np.nan_to_num(feat_i, nan=0.0, posinf=0.0, neginf=0.0)

        if feat_i.shape[0] >= n_components and feat_i.shape[1] >= n_components:
            pca_feat = PCA(n_components=n_components).fit_transform(feat_i)
        else:
            pca_feat = np.zeros((feat_i.shape[0], n_components), dtype=np.float32)
            copy_dim = min(feat_i.shape[1], n_components)
            pca_feat[:, :copy_dim] = feat_i[:, :copy_dim]

        result.append(pca_feat)

    return result


def _save_classifier_layer(mil_head, layer_dir, num_class=2):
    """
    尝试保存最后一个输出维度为 num_class 的 Linear 层，生成 layers.npy。
    这个文件主要用于兼容 Results_codes 中的 ITPDP / ICALE 绘图代码。
    """

    os.makedirs(layer_dir, exist_ok=True)

    head_model = mil_head.module if hasattr(mil_head, 'module') else mil_head

    linear_layers = []

    for name, module in head_model.named_modules():
        if isinstance(module, nn.Linear) and module.out_features == num_class:
            linear_layers.append((name, module))

    if len(linear_layers) == 0:
        print('[Warning] No classifier Linear layer found. layers.npy was not saved.')
        return

    name, layer = linear_layers[-1]

    W = layer.weight.detach().cpu().numpy().T
    np.save(os.path.join(layer_dir, 'layers.npy'), W)

    if layer.bias is not None:
        b = layer.bias.detach().cpu().numpy()
        np.save(os.path.join(layer_dir, 'bias.npy'), b)

    print('[Info] Saved classifier layer from: {}'.format(name))


def save_visual_outputs_for_loader(mil_feature=None, mil_head=None, data_loader=None,
                                   input_len=1000, results_root=None,
                                   dataset_name='Yale_HER2', model_name='GMVAE_K2',
                                   num_class=2):
    """
    在 test_loader 上重新 forward 一遍，保存 Results_codes 绘图所需数据。

    保存内容:
        Features/.../feats_full.joblib
        Features/.../feats_1d.joblib
        Features/.../feats_2d.joblib
        Features/.../feats_3d.joblib

        Relations/.../relations.joblib
        Relations/.../labels.joblib
        Relations/.../distances.joblib
        Relations/.../gmvae_prob_cat.joblib
        Relations/.../gmvae_entropy.joblib
        Relations/.../boundary_score.joblib

        Predictions/.../predictions.csv
        Layers/.../layers.npy
    """

    if results_root is None:
        results_root = './Results'

    feature_dir = os.path.join(results_root, 'Features', dataset_name, model_name)
    relation_dir = os.path.join(results_root, 'Relations', dataset_name, model_name)
    pred_dir = os.path.join(results_root, 'Predictions', dataset_name, model_name)
    layer_dir = os.path.join(results_root, 'Layers', dataset_name, model_name)

    os.makedirs(feature_dir, exist_ok=True)
    os.makedirs(relation_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(layer_dir, exist_ok=True)

    mil_feature.eval()
    mil_head.eval()

    all_feats_full = []
    all_relations = []
    all_distances = []
    all_labels = []
    all_prob_cat = []
    all_entropy = []
    all_boundary_score = []

    all_true_label = []
    all_pred_label = []
    all_prob_class_0 = []
    all_prob_class_1 = []
    all_slide_boundary = []

    sample_index = 0

    with torch.no_grad():
        for img_data_list, img_label in data_loader:
            img_label = img_label.cuda().long()

            bag_logits_list = []

            slide_feats_list = []
            slide_cluster_list = []
            slide_distance_list = []
            slide_prob_cat_list = []
            slide_entropy_list = []
            slide_boundary_list = []

            for img_data in img_data_list:
                feat_tensor = _extract_instance_feature(
                    mil_feature=mil_feature,
                    img_data=img_data,
                    epoch_idx=0,
                    input_len=input_len,
                    device=img_label.device
                )

                if feat_tensor.shape[0] == 0:
                    continue

                bag_logit, min_dis, non_min_dis, gmvae_reg, gmvae_info = _forward_head(
                    mil_head,
                    feat_tensor,
                    epoch_idx=0,
                    return_vis=True
                )

                bag_logits_list.append(bag_logit)

                feats_np, cluster_np, distance_np, prob_cat_np, entropy_np, boundary_np = _parse_gmvae_visual_info(
                    feat_tensor=feat_tensor,
                    gmvae_info=gmvae_info
                )

                slide_feats_list.append(feats_np)
                slide_cluster_list.append(cluster_np)
                slide_distance_list.append(distance_np)
                slide_entropy_list.append(entropy_np)
                slide_boundary_list.append(boundary_np)

                if prob_cat_np is not None:
                    slide_prob_cat_list.append(prob_cat_np)

            if len(bag_logits_list) == 0:
                continue

            slide_logit = torch.stack(bag_logits_list, dim=0).mean(dim=0)
            slide_prob = torch.softmax(slide_logit, dim=1)
            slide_pred = torch.argmax(slide_prob, dim=1)

            slide_feats = np.concatenate(slide_feats_list, axis=0)
            slide_cluster = np.concatenate(slide_cluster_list, axis=0)
            slide_distance = np.concatenate(slide_distance_list, axis=0)
            slide_entropy = np.concatenate(slide_entropy_list, axis=0)
            slide_boundary = np.concatenate(slide_boundary_list, axis=0)

            if len(slide_prob_cat_list) > 0:
                slide_prob_cat = np.concatenate(slide_prob_cat_list, axis=0)
            else:
                slide_prob_cat = None

            label_int = int(img_label.detach().cpu().numpy().reshape(-1)[0])
            pred_int = int(slide_pred.detach().cpu().numpy().reshape(-1)[0])
            prob_np = slide_prob.detach().cpu().numpy().reshape(-1)

            all_feats_full.append(slide_feats)
            all_relations.append(slide_cluster.reshape(1, -1))
            all_distances.append(slide_distance)
            all_labels.append(label_int)
            all_entropy.append(slide_entropy)
            all_boundary_score.append(slide_boundary)

            if slide_prob_cat is not None:
                all_prob_cat.append(slide_prob_cat)
            else:
                all_prob_cat.append(np.zeros((slide_feats.shape[0], 0), dtype=np.float32))

            all_true_label.append(label_int)
            all_pred_label.append(pred_int)
            all_prob_class_0.append(float(prob_np[0]))

            if num_class > 1:
                all_prob_class_1.append(float(prob_np[1]))
            else:
                all_prob_class_1.append(0.0)

            all_slide_boundary.append(float(np.mean(slide_boundary)))

            sample_index += 1

    joblib.dump(all_feats_full, os.path.join(feature_dir, 'feats_full.joblib'))
    joblib.dump(_pca_transform_list(all_feats_full, 1), os.path.join(feature_dir, 'feats_1d.joblib'))
    joblib.dump(_pca_transform_list(all_feats_full, 2), os.path.join(feature_dir, 'feats_2d.joblib'))
    joblib.dump(_pca_transform_list(all_feats_full, 3), os.path.join(feature_dir, 'feats_3d.joblib'))

    joblib.dump(all_relations, os.path.join(relation_dir, 'relations.joblib'))
    joblib.dump(all_labels, os.path.join(relation_dir, 'labels.joblib'))
    joblib.dump(all_distances, os.path.join(relation_dir, 'distances.joblib'))
    joblib.dump(all_prob_cat, os.path.join(relation_dir, 'gmvae_prob_cat.joblib'))
    joblib.dump(all_entropy, os.path.join(relation_dir, 'gmvae_entropy.joblib'))
    joblib.dump(all_boundary_score, os.path.join(relation_dir, 'boundary_score.joblib'))

    pred_df = pd.DataFrame({
        'sample_index': list(range(len(all_true_label))),
        'true_label': all_true_label,
        'pred_label': all_pred_label,
        'prob_class_0': all_prob_class_0,
        'prob_class_1': all_prob_class_1,
        'boundary_score': all_slide_boundary
    })

    pred_df.to_csv(os.path.join(pred_dir, 'predictions.csv'), index=False)

    _save_classifier_layer(
        mil_head=mil_head,
        layer_dir=layer_dir,
        num_class=num_class
    )

    print('[Info] Visual results saved to: {}'.format(results_root))


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#修订在下面
#=============================================================================================
#=============================================================================================
#=============================================================================================
# def testing_sefmic_parallel(mil_feature=None, mil_head=None, train_loader=None, data_parallel=False,
#                             loss_fn=None, proba_mode=False, gpu_device=None, proba_value=0.85,
#                             batch_size=4, bags_len=100, val_loader=None, test_loader=None, input_len=1000,
#                             num_class=2, roc_save_path=None):
#     loss_fn = nn.CrossEntropyLoss()
#
#     train_acc, train_loss, _, _ = view_results_sefmic_parallel(
#         mil_feature=mil_feature, mil_head=mil_head,
#         train_loader=train_loader, data_parallel=data_parallel,
#         loss_fn=loss_fn, proba_mode=proba_mode, gpu_device=gpu_device,
#         proba_value=proba_value, batch_size=batch_size,
#         bags_len=bags_len, input_len=input_len, num_class=num_class
#     )
#
#     val_acc, val_loss, val_true_label, val_pre_label = view_results_sefmic_parallel(
#         mil_feature=mil_feature, mil_head=mil_head,
#         train_loader=val_loader, data_parallel=data_parallel,
#         loss_fn=loss_fn, proba_mode=proba_mode, gpu_device=gpu_device,
#         proba_value=proba_value, batch_size=batch_size,
#         bags_len=bags_len, input_len=input_len, num_class=num_class
#     )
#
#     test_acc, test_loss, test_true_label, test_pre_y = view_results_sefmic_parallel(
#         mil_feature=mil_feature, mil_head=mil_head,
#         train_loader=test_loader, data_parallel=data_parallel,
#         loss_fn=loss_fn, proba_mode=proba_mode, gpu_device=gpu_device,
#         proba_value=proba_value, batch_size=batch_size,
#         bags_len=bags_len, input_len=input_len, num_class=num_class
#     )
#
#     true_y_sum = one_hot(org_x=test_true_label, pre_dim=num_class)
#     pre_label_sum = np.argmax(test_pre_y, axis=1)
#
#     print('train_acc:{:.4}'.format(np.mean(train_acc)),
#           ' val_acc:{:.4}'.format(np.mean(val_acc)),
#           ' test_acc:{:.4}'.format(np.mean(test_acc)))
#     print('train_loss:{:.4}'.format(np.mean(train_loss)),
#           ' val_loss:{:.4}'.format(np.mean(val_loss)),
#           ' test_loss:{:.4}'.format(np.mean(test_loss)))
#
#     print('########################## testing set results #########################')
#     print(classification_report(test_true_label, pre_label_sum, digits=4))
#
#     print('########################## auc results #########################')
#     print(roc_auc_score(np.reshape(true_y_sum, (true_y_sum.shape[0] * true_y_sum.shape[1])),
#                         np.reshape(test_pre_y, (test_pre_y.shape[0] * test_pre_y.shape[1]))))
#
#     fpr, tpr, _ = roc_curve(np.reshape(true_y_sum, (true_y_sum.shape[0] * true_y_sum.shape[1])),
#                             np.reshape(test_pre_y, (test_pre_y.shape[0] * test_pre_y.shape[1])))
#
#     print(fpr.shape, tpr.shape)
#
#     write_dict = {'fpr': fpr, 'tpr': tpr}
#     roc_pd = pd.DataFrame(write_dict)
#     if roc_save_path is not None:
#         roc_pd.to_csv(roc_save_path, index=False)

#替换 testing_sefmic_parallel
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def testing_sefmic_parallel(mil_feature=None, mil_head=None, train_loader=None, data_parallel=False,
                            loss_fn=None, proba_mode=False, gpu_device=None, proba_value=0.85,
                            batch_size=4, bags_len=100, val_loader=None, test_loader=None, input_len=1000,
                            num_class=2, roc_save_path=None,
                            save_visual_results=False,
                            results_root='./Results',
                            dataset_name='Yale_HER2',
                            model_name='GMVAE_K2',
                            gmvae_k=2,
                            gmvae_reg_weight=0.01):

    loss_fn = nn.CrossEntropyLoss()

    train_acc, train_loss, _, _ = view_results_sefmic_parallel(
        mil_feature=mil_feature, mil_head=mil_head,
        train_loader=train_loader, data_parallel=data_parallel,
        loss_fn=loss_fn, proba_mode=proba_mode, gpu_device=gpu_device,
        proba_value=proba_value, batch_size=batch_size,
        bags_len=bags_len, input_len=input_len, num_class=num_class,
        gmvae_reg_weight=gmvae_reg_weight

    )

    val_acc, val_loss, val_true_label, val_pre_label = view_results_sefmic_parallel(
        mil_feature=mil_feature, mil_head=mil_head,
        train_loader=val_loader, data_parallel=data_parallel,
        loss_fn=loss_fn, proba_mode=proba_mode, gpu_device=gpu_device,
        proba_value=proba_value, batch_size=batch_size,
        bags_len=bags_len, input_len=input_len, num_class=num_class,
        gmvae_reg_weight=gmvae_reg_weight
    )

    test_acc, test_loss, test_true_label, test_pre_y = view_results_sefmic_parallel(
        mil_feature=mil_feature, mil_head=mil_head,
        train_loader=test_loader, data_parallel=data_parallel,
        loss_fn=loss_fn, proba_mode=proba_mode, gpu_device=gpu_device,
        proba_value=proba_value, batch_size=batch_size,
        bags_len=bags_len, input_len=input_len, num_class=num_class,
        gmvae_reg_weight=gmvae_reg_weight
    )

    true_y_sum = one_hot(org_x=test_true_label, pre_dim=num_class)
    pre_label_sum = np.argmax(test_pre_y, axis=1)

    print('train_acc:{:.4}'.format(np.mean(train_acc)),
          ' val_acc:{:.4}'.format(np.mean(val_acc)),
          ' test_acc:{:.4}'.format(np.mean(test_acc)))

    print('train_loss:{:.4}'.format(np.mean(train_loss)),
          ' val_loss:{:.4}'.format(np.mean(val_loss)),
          ' test_loss:{:.4}'.format(np.mean(test_loss)))

    print('########################## testing set results #########################')
    print(classification_report(test_true_label, pre_label_sum, digits=4))

    print('########################## auc results #########################')
    auc_value = roc_auc_score(
        np.reshape(true_y_sum, (true_y_sum.shape[0] * true_y_sum.shape[1])),
        np.reshape(test_pre_y, (test_pre_y.shape[0] * test_pre_y.shape[1]))
    )

    print(auc_value)

    fpr, tpr, _ = roc_curve(
        np.reshape(true_y_sum, (true_y_sum.shape[0] * true_y_sum.shape[1])),
        np.reshape(test_pre_y, (test_pre_y.shape[0] * test_pre_y.shape[1]))
    )

    print(fpr.shape, tpr.shape)

    write_dict = {'fpr': fpr, 'tpr': tpr}
    roc_pd = pd.DataFrame(write_dict)

    if roc_save_path is not None:
        roc_dir = os.path.dirname(os.path.abspath(roc_save_path))
        os.makedirs(roc_dir, exist_ok=True)
        roc_pd.to_csv(roc_save_path, index=False)
        print('[ROC] Saved ROC curve to: {}'.format(roc_save_path))

    if save_visual_results:
        save_visual_outputs_for_loader(
            mil_feature=mil_feature,
            mil_head=mil_head,
            data_loader=test_loader,
            input_len=input_len,
            results_root=results_root,
            dataset_name=dataset_name,
            model_name=model_name,
            num_class=num_class
        )

    return test_acc



# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


########################## single-out-parallel fitting function #########################
def training_sefmic_parallel(mil_feature=None, mil_head=None, train_loader=None, val_loader=None, test_loader=None,
                             proba_mode=False, lr_fn=None, epoch=100, gpu_device=0, onecycle_mr=1e-2, proba_value=0.85,
                             weight_path=r'E:\SOTA_Model_Interpretable_Learning\SIL_Weights\Larynx\SwinT_1.pth',
                             batch_size=4, bags_len=100, weight_head_path=None, current_lr=None, input_len=1000,
                             num_class=2,gmvae_reg_weight=0.01):
    loss_fn = nn.CrossEntropyLoss()
    mil_paras = [{'params': mil_feature.parameters()},
                 {'params': mil_head.parameters()}]
    print('########################## training results #########################')

    if lr_fn == 'onecycle':
        rmp_optim = torch.optim.AdamW(mil_paras, lr=1e-5)
        scheduler = optim.lr_scheduler.OneCycleLR(rmp_optim, max_lr=onecycle_mr,
                                                  epochs=epoch, steps_per_epoch=len(train_loader))
    else:
        scheduler = None

    bench_acc = 0.0

    for i in range(epoch):
        start_time = time.time()

        if lr_fn == 'vit':
            rmp_optim = torch.optim.AdamW(mil_paras, lr=vit_lr_schedule(i))
        elif lr_fn == 'cnn':
            if current_lr is None:
                current_lr = 1e-4
            rmp_optim = torch.optim.AdamW(mil_paras, lr=current_lr)
        elif lr_fn == 'onecycle':
            pass
        else:
            print('error!!!! lr_fn should be vit/cnn/onecycle')
            return 0

        mil_feature.train()
        mil_head.train()

        for img_data_list, img_label in train_loader:
            img_label = img_label.cuda().long()

            bag_logits_list = []
            min_dis_list = []
            non_min_dis_list = []
            gmvae_reg_list = []

            for img_data in img_data_list:
                feat_tensor = _extract_instance_feature(
                    mil_feature=mil_feature,
                    img_data=img_data,
                    epoch_idx=i,
                    input_len=input_len,
                    device=img_label.device
                )

                if feat_tensor.shape[0] == 0:
                    continue

                bag_logit, min_dis, non_min_dis, gmvae_reg, _ = _forward_head(
                    mil_head,
                    feat_tensor,
                    epoch_idx=i,
                    return_vis=False
                )

                bag_logits_list.append(bag_logit)
                min_dis_list.append(min_dis)
                non_min_dis_list.append(non_min_dis)
                gmvae_reg_list.append(gmvae_reg)


            if len(bag_logits_list) == 0:
                continue

            pre_sum = torch.stack(bag_logits_list, dim=0).mean(dim=0)  # [1, num_class]
            min_dis = torch.stack(min_dis_list).mean()
            non_min_dis = torch.stack(non_min_dis_list).mean()
            gmvae_reg = torch.stack(gmvae_reg_list).mean()

            # loss_value = loss_fn(pre_sum, img_label) + min_dis - non_min_dis + 0.01 * gmvae_reg
            loss_cls = loss_fn(pre_sum, img_label)
            loss_value = loss_cls + min_dis - non_min_dis + gmvae_reg_weight * gmvae_reg

            rmp_optim.zero_grad()
            loss_value.backward()
            rmp_optim.step()

            if scheduler is not None and lr_fn == 'onecycle':
                scheduler.step()

        val_acc, val_loss, _, _ = view_results_sefmic_parallel(
            mil_feature=mil_feature, mil_head=mil_head,
            train_loader=val_loader, loss_fn=loss_fn,
            proba_mode=proba_mode, gpu_device=gpu_device,
            proba_value=proba_value, batch_size=batch_size,
            bags_len=bags_len, input_len=input_len, num_class=num_class,
            gmvae_reg_weight=gmvae_reg_weight
        )

        if np.mean(val_acc) >= bench_acc:
            torch.save(mil_feature.state_dict(), weight_path)
            if weight_head_path is not None:
                torch.save(mil_head.state_dict(), weight_head_path)
            bench_acc = np.mean(val_acc)

        end_time = time.time()
        print('epoch ' + str(i + 1),
              ' Time:{:.3}'.format(end_time - start_time),
              ' val_loss:{:.4}'.format(np.mean(val_loss)),
              ' val_acc:{:.4}'.format(np.mean(val_acc)))

    test_acc, test_loss, _, _ = view_results_sefmic_parallel(
        mil_feature=mil_feature, mil_head=mil_head,
        train_loader=test_loader, loss_fn=loss_fn,
        proba_mode=proba_mode, gpu_device=gpu_device,
        proba_value=proba_value, batch_size=batch_size,
        bags_len=bags_len, input_len=input_len, num_class=num_class,
        gmvae_reg_weight=gmvae_reg_weight
    )

    print('########################## testing results #########################')
    print(' val_acc:{:.4}'.format(np.mean(val_acc)),
          ' test_acc:{:.4}'.format(np.mean(test_acc)))

    return test_acc


if __name__ == '__main__':
    max_lr = 1e-3
    min_lr = 1e-7
    max_boundary = -np.log10(max_lr)
    min_boundary = -np.log10(min_lr)

    change_log = 0
    for k in range(int(min_boundary - max_boundary) * 10):
        if k % 10 == 0:
            change_log += 1
        lr = (max_lr / (10 ** (change_log - 1))) - (k - (change_log - 1) * 10) * (max_lr / (10 ** change_log))
        print(lr)
