############################# SefMIC Demo main function ##############################
#### Email: XXx
#### Attempt: Testing SefMIC Demo
#### SefMIC

########################## API Section #########################
import skimage.color
import torch
from torch import nn
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, TensorDataset
import numpy as np
import os
import matplotlib.pyplot as plt
import random
from torchsummary import summary
from tensorboardX import SummaryWriter
from Models.SwinT_models.models.swin_transformer import SwinTransformer
# from Models.SefMIC_model_modules import SefMIC_Feature_Parallel_Kidney, SefMIC_Head_Parallel
# from Models.SefMIC_model_modules_GMVAE import SefMIC_Feature_Parallel_Kidney, SefMIC_Head_Parallel
# from Utils.training_testing_for_SefMIC import testing_sefmic_parallel, training_sefmic_parallel

# Load the ablation implementations from the same directory first.
# This prevents Python from silently importing the original non-ablation Head
# from Models/SefMIC_model_modules_GMVAE2.py.
try:
    import SefMIC_model_modules_GMVAE2_ablation as _ablation_model_module
except ImportError:
    from Models import SefMIC_model_modules_GMVAE2_ablation as _ablation_model_module

SefMIC_Feature_Parallel_Kidney = _ablation_model_module.SefMIC_Feature_Parallel_Kidney
SefMIC_Head_Parallel_GMVAE = _ablation_model_module.SefMIC_Head_Parallel_GMVAE

# Use the training/testing implementation shipped with this ablation package.
try:
    import training_testing_for_SefMIC_GMVAE as _training_module
except ImportError:
    from Utils import training_testing_for_SefMIC_GMVAE as _training_module

testing_sefmic_parallel = _training_module.testing_sefmic_parallel
training_sefmic_parallel = _training_module.training_sefmic_parallel

# from Models.RGM.RGM import LEG_Module
# from Models.SefMIC_model_modules_RGM import SefMIC_Feature_Parallel_Kidney, SefMIC_Head_Parallel
# from Models.SefMIC_model_modules_scMFC import SefMIC_Feature_Parallel_Kidney, SefMIC_Head_Parallel
# from Utils.training_testing_for_SefMIC_scMFC import testing_sefmic_parallel, training_sefmic_parallel
# from Models.scMFC.scMFC_soft_cluster import SoftClusterLayer
# from Models.SefMIC_model_modules_ATC import SefMIC_Feature_Parallel_Kidney, SefMIC_Head_Parallel
# from Utils.training_testing_for_SefMIC_ATC import testing_sefmic_parallel, training_sefmic_parallel
# from Utils.training_testing_for_SefMIC_SHADE import testing_sefmic_parallel, training_sefmic_parallel
# from Utils.SHADE import SHADEDensityLoss, SHADEController
from Utils.Setup_Seed import setup_seed
from Utils.Read_MIL_Datasets import Read_MIL_Datasets
from Utils.ablation_experiments import save_model, acc_scores, to_np_category
import cv2
from skimage import io
from sklearn.metrics import roc_curve, accuracy_score, roc_auc_score
import PIL
import seaborn as sns
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import to_pil_image
from torch.nn.parallel import DataParallel
import argparse
import inspect

# Fail early with a clear message if an old/non-ablation Head is imported.
_required_ablation_args = {"use_soft_assignment", "use_psl"}
_loaded_head_args = set(
    inspect.signature(SefMIC_Head_Parallel_GMVAE.__init__).parameters
)
_missing_ablation_args = _required_ablation_args - _loaded_head_args
if _missing_ablation_args:
    raise RuntimeError(
        "Loaded SefMIC_Head_Parallel_GMVAE does not support ablation arguments {}. "
        "Loaded module: {}".format(
            sorted(_missing_ablation_args),
            getattr(_ablation_model_module, "__file__", "<unknown>")
        )
    )

print("[Import] Ablation model module: {}".format(
    getattr(_ablation_model_module, "__file__", "<unknown>")
))
print("[Import] Training module: {}".format(
    getattr(_training_module, "__file__", "<unknown>")
))



sns.set(font='Times New Roman', font_scale=0.6)

def worker_init_fn(worker_id):
    random.seed(7 + worker_id)
    np.random.seed(7 + worker_id)
    torch.manual_seed(7 + worker_id)
    torch.cuda.manual_seed(7 + worker_id)
    torch.cuda.manual_seed_all(7 + worker_id)

########################## main_function #########################
if __name__ == '__main__':
    ########################## Hyparameters #########################
        # 创建了一个ArgumentParser对象,多次调用add_argument()方法添加各种参数
    paras = argparse.ArgumentParser(description='SefMIC Hyparameters')
    paras.add_argument('--random_seed', type=int, default=1)   #随机种子，默认1
    paras.add_argument('--gpu_device', type=int, default=0)   #使用的GPU设备ID，默认0
    paras.add_argument('--class_num', type=int, default=2)   #分类类别数，默认5
    paras.add_argument('--batch_size', type=int, default=1)   #批大小，默认1
    paras.add_argument('--epochs', type=int, default=100)
    paras.add_argument('--img_size', type=list, default=[224, 224])
    paras.add_argument('--bags_len', type=int, default=2000)   #数据包长度，默认2000
    paras.add_argument('--input_len', type=int, default=500)    #输入长度
    paras.add_argument('--num_workers', type=int, default=16)   # 数据加载的worker数量，默认16
    paras.add_argument('--worker_time_out', type=int, default=0)     #worker超时时间，默认0
    paras.add_argument('--data_parallel', type=bool, default=True)    #是否使用数据并行，默认True
    paras.add_argument('--run_mode', type=str, default='train')  # train or test or visual
    # paras.add_argument('--parallel_gpu_ids', nargs='+', type=int, default=[0, 1, 2])
    paras.add_argument(
        '--parallel_gpu_ids',
        nargs='+',
        type=int,
        default=[0, 1, 2, 3]
    )

    paras.add_argument('--train_read_path', type=str,     #训练读取路径
                default=r'/data/user/Data/Yale_HER2_cohort/Train')
    paras.add_argument('--test_read_path', type=str,
                default=r'/data/user/Data/Yale_HER2_cohort/Test')
    paras.add_argument('--val_read_path', type=str,
                default=r'/data/user/Data/Yale_HER2_cohort/Test')

    paras.add_argument('--weights_save_path', type=str,
     default=r'/data/user/SefMIC_Public2/Weights_Result_Text/user/SefMIC_Feature_Yale_HER2_RA82GMVAE_K2_wo.pth')
    paras.add_argument('--test_weights_path', type=str,
      default=r'/data/user/SefMIC_Public2/Weights_Result_Text/user/SefMIC_Head_Yale_HER2_RA82GMVAE_K2_wo.pth')


    ### Parallel save
    paras.add_argument('--weights_save_feature', type=str,
     default=r'/data/user/SefMIC_Public2/Weights_Result_Text/user/SefMIC_Feature_Yale_HER2_RA82GMVAE_K2_wo.pth')
    paras.add_argument('--weights_save_head', type=str,
     default=r'/data/user/SefMIC_Public2/Weights_Result_Text/user/SefMIC_Head_Yale_HER2_RA82GMVAE_K2_wo.pth')

    ### Parallel test
    paras.add_argument('--test_weights_feature', type=str,
     default=r'/data/user/SefMIC_Public2/Weights_Result_Text/user/SefMIC_Feature_Yale_HER2_RA82GMVAE_K2_wo.pth')
    paras.add_argument('--test_weights_head', type=str,
     default=r'/data/user/SefMIC_Public2/Weights_Result_Text/user/SefMIC_Head_Yale_HER2_RA82GMVAE_K2_wo.pth')

    # 添加=========================================================================
    paras.add_argument('--gmvae_k', type=int, default=2)

    paras.add_argument('--save_visual_results', action='store_true',default=True,
                       help='Save intermediate outputs for visualization and perturbation analysis.')

    paras.add_argument('--results_root', type=str,
                       default=r'/data/user/SefMIC_Public2/Results')

    paras.add_argument('--dataset_name', type=str, default='Yale_HER2_RA82' )


    paras.add_argument(

        '--roc_save_path', type=str, default=None,

        help='CSV path used to save ROC curve points during test.'

    )
    paras.add_argument('--model_name', type=str, default='GMVAE_SefMIC_RA82_RD42_K2_wo')

    paras.add_argument('--gmvae_reg_weight', type=float, default=0.01,
                       help='Weight of GMVAE regularization. Set 0.0 for w/o GMVAE regularization.')

    paras.add_argument('--use_distance_reweight', type=int, default=1,
                       help='Whether to use distance-based instance reweighting. 1: use, 0: remove.')

    paras.add_argument('--use_soft_assignment', type=int, default=1,
                       help='Whether to use probability-weighted soft cluster centers. 1: soft, 0: hard argmax assignment.')

    paras.add_argument('--use_psl', type=int, default=1,
                       help='Whether to use PSL/GMVAE entropy regularization. 1: use, 0: remove.')

    paras.add_argument('--ablation_name', type=str, default='full',
                       help='Experiment name: full / wo_soft_assignment / wo_psl.')

    # ==========================================================================

    ### Pretrained
    paras.add_argument('--pretrained_weights_path', type=str,
        default=r'/data/user/Weights/SwinT/swin_tiny_patch4_window7_224_22k.pth')

    #调用之前定义的ArgumentParser对象paras的parse_args()方法
    args = paras.parse_args()

    # === AUTO GPU-ID VALIDATION (ablation scripts) ===
    visible_gpu_count = torch.cuda.device_count()
    requested_gpu_ids = [int(gid) for gid in args.parallel_gpu_ids]

    if visible_gpu_count < 1:
        raise RuntimeError(
            "No CUDA GPU is visible. Check CUDA_VISIBLE_DEVICES and server allocation."
        )

    valid_gpu_ids = [
        gid for gid in requested_gpu_ids
        if 0 <= gid < visible_gpu_count
    ]
    invalid_gpu_ids = [
        gid for gid in requested_gpu_ids
        if gid < 0 or gid >= visible_gpu_count
    ]

    if not valid_gpu_ids:
        raise RuntimeError(
            "None of the requested logical GPU IDs are valid. "
            f"requested={requested_gpu_ids}, visible_count={visible_gpu_count}"
        )

    if invalid_gpu_ids:
        print(
            "[GPU Warning] Ignoring invalid logical GPU IDs: "
            f"{invalid_gpu_ids}; visible logical IDs are 0..{visible_gpu_count - 1}"
        )

    args.parallel_gpu_ids = valid_gpu_ids
    args.gpu_device = valid_gpu_ids[0]
    print(
        "[GPU] CUDA_VISIBLE_DEVICES="
        f"{os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>')}, "
        f"visible_count={visible_gpu_count}, "
        f"DataParallel device_ids={args.parallel_gpu_ids}"
    )

    # Explicit ablation control:
    # w/o PSL must not retain any PSL contribution even if a non-zero
    # gmvae_reg_weight is accidentally supplied by a shell script.
    effective_gmvae_reg_weight = (
        args.gmvae_reg_weight if bool(args.use_psl) else 0.0
    )

    print(
        '[Ablation] name={}, use_soft_assignment={}, use_psl={}, '
        'gmvae_reg_weight={}'.format(
            args.ablation_name,
            int(bool(args.use_soft_assignment)),
            int(bool(args.use_psl)),
            effective_gmvae_reg_weight
        )
    )

    setup_seed(args.random_seed)   #随机种子设置

    ########################## reading datas and processing datas #########################
    print('########################## reading datas and processing datas #########################')
    #使用Read_MIL_Datasets读取训练数据，创建训练DataLoader，shuffle=True：打乱训练数据顺序，
    train_data = Read_MIL_Datasets(read_path=args.train_read_path ,img_size=args.img_size, bags_len=args.bags_len)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              timeout=args.worker_time_out)

    test_data = Read_MIL_Datasets(read_path=args.test_read_path, img_size=args.img_size, bags_len=args.bags_len)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                              timeout=args.worker_time_out)

    val_data = Read_MIL_Datasets(read_path=args.val_read_path, img_size=args.img_size, bags_len=args.bags_len)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                              timeout=args.worker_time_out)
    print('train_data:', '\n', train_data, '\n')

    #for i, j in train_loader:
    #    print(i.shape)
    #    print(j.shape)

    ########################## creating models and visuling models #########################
    print('########################## creating models and visuling models #########################')
    # in_chans输入通道数(RGB)，num_classes=args.class_num分类类别数，embed_dim=96嵌入维度；depths=[2, 2, 6, 2]各阶段Transformer块数量，
    #num_heads=[3, 6, 12, 24] 各阶段注意力头数，window_size=7局部窗口大小；mlp_ratio=4 MLP扩展比例； qkv_bias=True是否在QKV线性层添加偏置；
    #qk_scale=None QK缩放因子(注意拼写错误:qk_seale应为qk_scale)；drop_rate=0 随机丢弃率；attn_drop_rate=0. 注意力丢弃率；
    #drop_path_rate=0.1随机深度率； norm_layer=nn.LayerNorm归一化层类型； ape=False是否使用绝对位置编码；
    #patch_norm=True 是否在patch嵌入后使用归一化； use_checkpoint=False是否使用梯度检查点；fused_window_process=False是否使用融合窗口处理
    swinT_base = SwinTransformer(img_size=args.img_size[0], patch_size=4, in_chans=3, num_classes=args.class_num,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, fused_window_process=False)

    #预训练权重加载
    checkpoint = torch.load(args.pretrained_weights_path, map_location='cpu')
    state_dict = checkpoint['model']   #提取checkpoint中的模型状态字典

    # delete relative_position_index since we always re-init it
    #移除相对位置索引参数
    relative_position_index_keys = [k for k in state_dict.keys() if "relative_position_index" in k]
    for k in relative_position_index_keys:    #删除所有包含"relative_position_index"的键
        del state_dict[k]

    # delete relative_coords_table since we always re-init it
    #移除相对坐标表参数
    relative_position_index_keys = [k for k in state_dict.keys() if "relative_coords_table" in k]
    for k in relative_position_index_keys:   #：删除所有包含"relative_coords_table"的键
        del state_dict[k]

    # delete attn_mask since we always re-init it
    # 移除注意力掩码参数
    attn_mask_keys = [k for k in state_dict.keys() if "attn_mask" in k]
    for k in attn_mask_keys:     #删除所有包含"attn_mask"的键
        del state_dict[k]

    # bicubic interpolate relative_position_bias_table if not match
    relative_position_bias_table_keys = [k for k in state_dict.keys() if "relative_position_bias_table" in k]
    #查找相对位置偏置表参数：len 12
    for k in relative_position_bias_table_keys:
        #获取预训练和当前模型的偏置表
        relative_position_bias_table_pretrained = state_dict[k]
        relative_position_bias_table_current = swinT_base.state_dict()[k]
        L1, nH1 = relative_position_bias_table_pretrained.size() #13*13  nH1:24
        L2, nH2 = relative_position_bias_table_current.size() ##13*13  nH1:24
        if nH1 != nH2:    # 注意力头数不匹配
            #logger.warning(f"Error in loading {k}, passing......")
            pass   # 跳过不处理
        else:
            if L1 != L2:    # 位置表长度不匹配
                # bicubic interpolate relative_position_bias_table if not match
                S1 = int(L1 ** 0.5)
                S2 = int(L2 ** 0.5)
                # 双三次插值调整尺寸
                relative_position_bias_table_pretrained_resized = torch.nn.functional.interpolate(
                    relative_position_bias_table_pretrained.permute(1, 0).view(1, nH1, S1, S1), size=(S2, S2),
                    mode='bicubic')
                # 调整维度后存回state_dict
                state_dict[k] = relative_position_bias_table_pretrained_resized.view(nH2, L2).permute(1, 0)

    # bicubic interpolate absolute_pos_embed if not match
    #查找绝对位置编码参数
    absolute_pos_embed_keys = [k for k in state_dict.keys() if "absolute_pos_embed" in k]
    #参数尺寸检查与处理
    for k in absolute_pos_embed_keys:
        # dpe
        absolute_pos_embed_pretrained = state_dict[k]
        absolute_pos_embed_current = swinT_base.state_dict()[k]
        _, L1, C1 = absolute_pos_embed_pretrained.size()   # 预训练尺寸 (1, L1, C1)
        _, L2, C2 = absolute_pos_embed_current.size()      # 当前模型尺寸 (1, L2, C2)
        if C1 != C1:
            #logger.warning(f"Error in loading {k}, passing......")
            pass
        else:
            if L1 != L2:     # 如果序列长度不同
                S1 = int(L1 ** 0.5)   #21841
                S2 = int(L2 ** 0.5)  # 新窗口大小
                # 4D化并调整维度 [1, L, C] -> [1, S1, S1, C] -> [1, C, S1, S1]
                absolute_pos_embed_pretrained = absolute_pos_embed_pretrained.reshape(-1, S1, S1, C1)
                absolute_pos_embed_pretrained = absolute_pos_embed_pretrained.permute(0, 3, 1, 2)
                absolute_pos_embed_pretrained_resized = torch.nn.functional.interpolate(
                    absolute_pos_embed_pretrained, size=(S2, S2), mode='bicubic')
                absolute_pos_embed_pretrained_resized = absolute_pos_embed_pretrained_resized.permute(0, 2, 3, 1)
                absolute_pos_embed_pretrained_resized = absolute_pos_embed_pretrained_resized.flatten(1, 2)
                state_dict[k] = absolute_pos_embed_pretrained_resized

    # check classifier, if not match, then re-init classifier to zero
    # 从预训练模型加载的分类头偏置
    head_bias_pretrained = state_dict['head.bias']
    # 预训练模型的类别数(21841)
    Nc1 = head_bias_pretrained.shape[0]
    # 当前模型的类别数(5)
    Nc2 = swinT_base.head.bias.shape[0]
    if (Nc1 != Nc2):
        if Nc1 == 21841 and Nc2 == 1000:
            #logger.info("loading ImageNet-22K weight to ImageNet-1K ......")
            # 加载22K到1K的映射文件
            map22kto1k_path = f'data/map22kto1k.txt'
            with open(map22kto1k_path) as f:
                map22kto1k = f.readlines()
                # 根据映射选择对应类别的参数
            map22kto1k = [int(id22k.strip()) for id22k in map22kto1k]
            state_dict['head.weight'] = state_dict['head.weight'][map22kto1k, :]
            state_dict['head.bias'] = state_dict['head.bias'][map22kto1k]
        else:
            # 1. 初始化当前模型的分类头
            torch.nn.init.constant_(swinT_base.head.bias, 0.)
            torch.nn.init.constant_(swinT_base.head.weight, 0.)
            # 2. 移除预训练分类头参数
            del state_dict['head.weight']
            del state_dict['head.bias']

    # 3. 加载其他参数(非严格模式)
    swinT_base.load_state_dict(state_dict, strict=False)
    # 4. 重新初始化分类头权重
    nn.init.trunc_normal_(swinT_base.head.weight, std=.02)
    print(swinT_base.layers[0].blocks[0].mlp.fc2.weight)

    ### creating a SPE-MIL model
    if args.data_parallel == False:
        sefmic_net = None
        with torch.no_grad():
            print('########################## SwinT_summary #########################')
            summary(sefmic_net, (3, args.img_size[0], args.img_size[1]), device='cpu')
            print('\n', '########################## SwinT_net #########################')
            print(sefmic_net, '\n')
            # 测试输入输出形状
            print(sefmic_net(torch.zeros(10, 3, args.img_size[0], args.img_size[1])).shape)
        sefmic_net = sefmic_net.cuda(args.gpu_device)
    else:
        # 初始化特征提取和分类头
        sefmic_feature = SefMIC_Feature_Parallel_Kidney(base_model=swinT_base)

        # sefmic_head = SefMIC_Head_Parallel(base_model=swinT_base, class_num=args.class_num, dis_rate_lamda=0.1)
# #修改此行上一行的命令，改为GMVAEhead 实例化
        sefmic_head = SefMIC_Head_Parallel_GMVAE(
            base_model=swinT_base,
            class_num=args.class_num,
            dis_rate_lamda=0.1,
            feat_dim=768,
            gmvae_k=args.gmvae_k,
            use_distance_reweight=bool(args.use_distance_reweight),
            use_soft_assignment=bool(args.use_soft_assignment),
            use_psl=bool(args.use_psl)
        )



        #SefMIC_head = TransMIL(768, n_classes=args.class_num, mDim=484)
        with torch.no_grad():
            print('########################## SwinT_summary #########################')
            #summary(SefMIC_feature, (3, args.img_size[0], args.img_size[1]), device='cpu')
            #summary(SefMIC_head, (768,), device='cpu')
            print('\n', '########################## SwinT_net #########################')
            print(sefmic_feature, '\n')
            print(sefmic_head, '\n')
            # 设备转移和并行化
        sefmic_feature = sefmic_feature.cuda()
        sefmic_feature = DataParallel(sefmic_feature, device_ids=args.parallel_gpu_ids)
        sefmic_head = sefmic_head.cuda()
        #ticmil_head = DataParallel(ticmil_head, device_ids=[0, 1])


    ########################## fitting models and testing models #########################
    if args.run_mode == 'train':
        print('########################## fitting models #########################')
        if args.data_parallel == False:
            training_sefmic_parallel(mil_net=sefmic_net, train_loader=train_loader, val_loader=val_loader,
                           proba_mode=args.proba_mode, test_loader=test_loader, lr_fn='vit', epoch=args.epochs,
                           gpu_device=args.gpu_device, weight_path=args.weights_save_path,
                           data_parallel=args.data_parallel, proba_value=args.proba_value,
                           class_num=args.class_num, bags_stat=args.bags_stat)

        else:
            training_sefmic_parallel(mil_feature=sefmic_feature, mil_head=sefmic_head, train_loader=train_loader,
                                    val_loader=val_loader, test_loader=test_loader,
                                    lr_fn='vit', epoch=args.epochs, gpu_device=args.gpu_device,
                                    weight_path=args.weights_save_feature, num_class=args.class_num,
                                    bags_len=args.bags_len, batch_size=args.batch_size,
                                    weight_head_path=args.weights_save_head, input_len=args.input_len,
                                     gmvae_reg_weight=effective_gmvae_reg_weight
                                     )





    if args.run_mode == 'test':
        print('########################## testing function #########################')
        if args.data_parallel == False:
            larynx_weight = torch.load(args.test_weights_path, map_location='cuda:0')
            sefmic_net.load_state_dict(larynx_weight, strict=True)
            testing_sefmic_parallel(test_model=sefmic_net, train_loader=test_loader, val_loader=val_loader,
                              proba_value=args.proba_value, test_loader=test_loader, gpu_device=args.gpu_device,
                              out_mode=None, proba_mode=args.proba_mode, class_num=args.class_num,
                              roc_save_path=args.roc_save_path, bags_stat=args.bags_stat,
                              bag_relations_path=args.bag_relations_path)
        elif args.data_parallel == True:
            head_weight = torch.load(args.test_weights_head, map_location='cuda:0')
            feature_weight = torch.load(args.test_weights_feature, map_location='cuda:0')
            sefmic_feature.load_state_dict(feature_weight, strict=True)
            sefmic_head.load_state_dict(head_weight, strict=True)
            # testing_sefmic_parallel(mil_feature=sefmic_feature, mil_head=sefmic_head, train_loader=train_loader,
            #                        data_parallel=args.data_parallel, num_class=args.class_num,
            #                         batch_size=args.batch_size,input_len = args.input_len,
            #                        bags_len=args.bags_len, val_loader=val_loader, test_loader=test_loader)


            #修改处===============================================================================================
            testing_sefmic_parallel(
                mil_feature=sefmic_feature,
                mil_head=sefmic_head,
                train_loader=train_loader,
                data_parallel=args.data_parallel,
                num_class=args.class_num,
                batch_size=args.batch_size,
                input_len=args.input_len,
                bags_len=args.bags_len,
                val_loader=val_loader,
                test_loader=test_loader,

                roc_save_path=args.roc_save_path,

                save_visual_results=args.save_visual_results,
                results_root=args.results_root,
                dataset_name=args.dataset_name,
                model_name=args.model_name,
                gmvae_k=args.gmvae_k,
                gmvae_reg_weight=effective_gmvae_reg_weight

            )






