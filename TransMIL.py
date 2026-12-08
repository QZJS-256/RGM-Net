import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from nystrom_attention import NystromAttention
from Read_Feats_Datasets import Read_Feats_Datasets
from Training_Testing_for_SOTA.training_testing_for_transmil import training_for_transmil, testing_for_transmil
from torch.utils.data import DataLoader
from Utils.Setup_Seed import setup_seed

class TransLayer(nn.Module):
    def __init__(self, norm_layer=nn.LayerNorm, dim=512):
        super().__init__()
        self.norm = norm_layer(dim)
        self.attn = NystromAttention(
            dim = dim,
            dim_head = dim//8,
            heads = 8,
            num_landmarks = dim//2,    # number of landmarks
            pinv_iterations = 6,    # number of moore-penrose iterations for approximating pinverse. 6 was recommended by the paper
            residual = True,         # whether to do an extra residual with the value or not. supposedly faster convergence if turned on
            dropout=0.4
        )

    def forward(self, x):
        x = x + self.attn(self.norm(x))

        return x


class PPEG(nn.Module):
    def __init__(self, dim=512):
        super(PPEG, self).__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 7//2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5//2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3//2, groups=dim)

    def forward(self, x, H, W):
        B, _, C = x.shape
        cls_token, feat_token = x[:, 0], x[:, 1:]
        cnn_feat = feat_token.transpose(1, 2).view(B, C, H, W)
        x = self.proj(cnn_feat)+cnn_feat+self.proj1(cnn_feat)+self.proj2(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat((cls_token.unsqueeze(1), x), dim=1)
        return x


class TransMIL(nn.Module):
    def __init__(self, input_size, n_classes, mDim=512):
        super(TransMIL, self).__init__()
        self.pos_layer = PPEG(dim=mDim)
        self._fc1 = nn.Sequential(nn.Linear(input_size, mDim), nn.ReLU(), nn.Dropout(0.25))
        self.cls_token = nn.Parameter(torch.randn(1, 1, mDim))
        self.n_classes = n_classes
        self.layer1 = TransLayer(dim=mDim)
        self.layer2 = TransLayer(dim=mDim)
        self.norm = nn.LayerNorm(mDim)
        self._fc2 = nn.Linear(mDim, self.n_classes)


    def forward(self, x):
        h = x #[B, n, 1024]

        #h = self._fc1(h) #[B, n, 512]
        h = self._fc1(h.squeeze(0)).unsqueeze(0)
        #h = self.sc_layer(h.squeeze(0)).unsqueeze(0)

        #---->pad
        H = h.shape[1]
        _H, _W = int(np.ceil(np.sqrt(H))), int(np.ceil(np.sqrt(H)))
        add_length = _H * _W - H
        h = torch.cat([h, h[:,:add_length,:]],dim = 1) #[B, N, 512]

        #---->cls_token
        B = h.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        h = torch.cat((cls_tokens, h), dim=1)

        #---->Translayer x1
        h = self.layer1(h) #[B, N, 512]

        #---->PPEG
        h = self.pos_layer(h, _H, _W) #[B, N, 512]

        #---->Translayer x2
        h = self.layer2(h) #[B, N, 512]

        #---->cls_token
        h = self.norm(h)[:,0]

        #---->predict
        logits = self._fc2(h) #[B, n_classes]

        return logits, h

if __name__ == "__main__":
    random_seed = 1
    batch_size = 1
    num_classes = 2   # CAMELYON16: 2, Kidney: 5
    epoch = 100
    gpu_device = 1
    mode_stats = 'training' ### training or testing
    weight_path = \
      r'/root/autodl-tmp/Weights/SwinT/100_SLN-Breast/RA82_RD42ZH_TransMIL.pth'
    testing_weights_path = \
      r'/root/autodl-tmp/Weights/SwinT/100_SLN-Breast/RA82_RD42ZH_TransMIL.pth'
    read_path = r'/root/autodl-tmp/Datasets1/100_SLN-Breast_RA82_RD42ZH_features'
    roc_save_path = r'/root/autodl-tmp/SefMIC_Public/Results/100_SLN-Breast_RA82_RD42ZH_TransMIL.xlsx'
    setup_seed(random_seed)
    train_dataset = Read_Feats_Datasets(data_path = read_path + r'/Train/Feats',
                                        label_path = read_path + r'/Train/Labels')
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=16)

    test_dataset = Read_Feats_Datasets(data_path = read_path + r'/Test/Feats',
                                        label_path = read_path + r'/Test/Labels')
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=16)

    val_dataset = Read_Feats_Datasets(data_path = read_path + r'/Test/Feats',
                                        label_path = read_path + r'/Test/Labels')
    val_loader = DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False, num_workers=16)

    # 在创建 dataset 后加入以下代码：
    # print("Train labels:", np.unique(train_dataset.labels, return_counts=True))
    # print("Val labels:", np.unique(val_dataset.labels, return_counts=True))
    # print("Test labels:", np.unique(test_dataset.labels, return_counts=True))



    transmil_net = TransMIL(768, n_classes=num_classes)
    #test_x = torch.randn((85, 768))
    #pre_y, _, _ = abmil_net(test_x)

    #print(abmil_net)

    #print(pre_y.shape)

    transmil_net = transmil_net.cuda(gpu_device)

    if mode_stats == 'training':
        training_for_transmil(mil_net=transmil_net, train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
                           proba_mode=False, lr_fn='vit', epoch=epoch, gpu_device=gpu_device, onecycle_mr=1e-2, current_lr=None,
                           data_parallel=False, weight_path=weight_path, proba_value=0.85, class_num = num_classes,
                           bags_stat = True)
    elif mode_stats == 'testing':
        transmil_weight = torch.load(testing_weights_path, map_location='cuda:0')
        transmil_net.load_state_dict(transmil_weight, strict=True)
        testing_for_transmil(test_model = transmil_net, train_loader=train_loader, val_loader=val_loader,
                           proba_value = None, test_loader=test_loader, gpu_device=gpu_device,
                           out_mode = None, proba_mode=False, class_num=num_classes,
                           roc_save_path = roc_save_path, bags_stat=True, bag_relations_path = None)
