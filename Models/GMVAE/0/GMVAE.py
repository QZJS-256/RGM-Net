"""
---------------------------------------------------------------------
-- Author: Jhosimar George Arias Figueroa
---------------------------------------------------------------------

Gaussian Mixture Variational Autoencoder for Unsupervised Clustering

"""
import torch
import numpy as np
from torch import nn, optim
from torch.utils.data.sampler import SubsetRandomSampler
from Models.GMVAE.Networks import  *
# from Models.GMVAE.LossFunctions import *
# from Models.GMVAE.Metrics import *
import matplotlib.pyplot as plt


# 定义 GMVAE 主类
class GMVAE:

    def __init__(self, args):
        # 从参数中提取训练相关设置
        self.num_epochs = args.epochs
        self.cuda = args.cuda
        self.verbose = args.verbose

        # 批次大小和学习率设置
        self.batch_size = args.batch_size
        self.batch_size_val = args.batch_size_val
        self.learning_rate = args.learning_rate
        self.decay_epoch = args.decay_epoch
        self.lr_decay = args.lr_decay
        # 损失函数权重
        self.w_cat = args.w_categ
        self.w_gauss = args.w_gauss
        self.w_rec = args.w_rec
        self.rec_type = args.rec_type

        # 模型架构参数
        self.num_classes = args.num_classes
        self.gaussian_size = args.gaussian_size
        self.input_size = args.input_size

        # gumbel  # Gumbel-Softmax 参数
        self.init_temp = args.init_temp
        self.decay_temp = args.decay_temp
        self.hard_gumbel = args.hard_gumbel
        self.min_temp = args.min_temp
        self.decay_temp_rate = args.decay_temp_rate
        self.gumbel_temp = self.init_temp

        # 初始化网络、损失函数和评估指标
        self.network = GMVAENet(self.input_size, self.gaussian_size, self.num_classes)
        self.losses = LossFunctions()
        self.metrics = Metrics()

        # 如果使用CUDA，将网络移到GPU上
        if self.cuda:
            self.network = self.network.cuda()

    # 未标记损失函数
    def unlabeled_loss(self, data, out_net):
        """Method defining the loss functions derived from the variational lower bound
        Args:
            data: (array) corresponding array containing the input data
            out_net: (dict) contains the graph operations or nodes of the network output

        Returns:
            loss_dic: (dict) contains the values of each loss function and predictions
        """
        # obtain network variables   # 从网络输出中提取各种变量
        z, data_recon = out_net['gaussian'], out_net['x_rec']
        logits, prob_cat = out_net['logits'], out_net['prob_cat']
        y_mu, y_var = out_net['y_mean'], out_net['y_var']
        mu, var = out_net['mean'], out_net['var']

        # reconstruction loss  # 计算重构损失
        loss_rec = self.losses.reconstruction_loss(data, data_recon, self.rec_type)

        # gaussian loss  # 计算高斯损失
        loss_gauss = self.losses.gaussian_loss(z, mu, var, y_mu, y_var)

        # categorical loss  # 计算分类损失
        loss_cat = -self.losses.entropy(logits, prob_cat) - np.log(0.1)

        # total loss  # 计算总损失
        loss_total = self.w_rec * loss_rec + self.w_gauss * loss_gauss + self.w_cat * loss_cat

        # obtain predictions  # 获取预测标签
        _, predicted_labels = torch.max(logits, dim=1)

        # 返回损失字典
        loss_dic = {'total': loss_total,
                    'predicted_labels': predicted_labels,
                    'reconstruction': loss_rec,
                    'gaussian': loss_gauss,
                    'categorical': loss_cat}
        return loss_dic

    # 训练单个epoch的函数
    def train_epoch(self, optimizer, data_loader):
        """Train the model for one epoch

        Args:
            optimizer: (Optim) optimizer to use in backpropagation
            data_loader: (DataLoader) corresponding loader containing the training data

        Returns:
            average of all loss values, accuracy, nmi
        """
        # 设置网络为训练模式
        self.network.train()
        # 初始化各种损失和指标
        total_loss = 0.
        recon_loss = 0.
        cat_loss = 0.
        gauss_loss = 0.

        accuracy = 0.
        nmi = 0.
        num_batches = 0.

        true_labels_list = []
        predicted_labels_list = []

        # iterate over the dataset  # 遍历数据集
        for (data, labels) in data_loader:
            if self.cuda == 1:  # 如果使用CUDA，将数据移到GPU上
                data = data.cuda()

            optimizer.zero_grad()  # 清除梯度

            # flatten data   # 展平数据
            data = data.view(data.size(0), -1)

            # forward call  # 前向传播
            out_net = self.network(data, self.gumbel_temp, self.hard_gumbel)
            unlab_loss_dic = self.unlabeled_loss(data, out_net)
            total = unlab_loss_dic['total']

            # accumulate values  # 累加损失值
            total_loss += total.item()
            recon_loss += unlab_loss_dic['reconstruction'].item()
            gauss_loss += unlab_loss_dic['gaussian'].item()
            cat_loss += unlab_loss_dic['categorical'].item()

            # perform backpropagation  # 反向传播和优化
            total.backward()
            optimizer.step()

            # save predicted and true labels  # 保存预测和真实标签
            predicted = unlab_loss_dic['predicted_labels']
            true_labels_list.append(labels)
            predicted_labels_list.append(predicted)

            num_batches += 1.

            # average per batch  # 计算平均损失
        total_loss /= num_batches
        recon_loss /= num_batches
        gauss_loss /= num_batches
        cat_loss /= num_batches

        # concat all true and predicted labels   # 合并所有真实和预测标签
        true_labels = torch.cat(true_labels_list, dim=0).cpu().numpy()
        predicted_labels = torch.cat(predicted_labels_list, dim=0).cpu().numpy()

        # compute metrics   # 计算评估指标
        accuracy = 100.0 * self.metrics.cluster_acc(predicted_labels, true_labels)
        nmi = 100.0 * self.metrics.nmi(predicted_labels, true_labels)
        ari = 100.0 * self.metrics.ari(predicted_labels, true_labels)

        return total_loss, recon_loss, gauss_loss, cat_loss, accuracy, nmi, ari

    def test(self, data_loader, return_loss=False):
        """Test the model with new data

        Args:
            data_loader: (DataLoader) corresponding loader containing the test/validation data
            return_loss: (boolean) whether to return the average loss values

        Return:
            accuracy and nmi for the given test data

        """
        # 设置网络为评估模式
        self.network.eval()
        # 初始化各种损失和指标
        total_loss = 0.
        recon_loss = 0.
        cat_loss = 0.
        gauss_loss = 0.

        accuracy = 0.
        nmi = 0.
        num_batches = 0.

        true_labels_list = []
        predicted_labels_list = []

        with torch.no_grad():  # 不计算梯度
            for data, labels in data_loader:
                if self.cuda == 1:
                    data = data.cuda()

                # flatten data # 展平数据
                data = data.view(data.size(0), -1)

                # forward call   # 前向传播
                out_net = self.network(data, self.gumbel_temp, self.hard_gumbel)
                unlab_loss_dic = self.unlabeled_loss(data, out_net)

                # accumulate values  # 累加损失值
                total_loss += unlab_loss_dic['total'].item()
                recon_loss += unlab_loss_dic['reconstruction'].item()
                gauss_loss += unlab_loss_dic['gaussian'].item()
                cat_loss += unlab_loss_dic['categorical'].item()

                # save predicted and true labels   # 保存预测和真实标签
                predicted = unlab_loss_dic['predicted_labels']
                true_labels_list.append(labels)
                predicted_labels_list.append(predicted)

                num_batches += 1.

                # average per batch   # 计算平均损失
        if return_loss:
            total_loss /= num_batches
            recon_loss /= num_batches
            gauss_loss /= num_batches
            cat_loss /= num_batches

        # concat all true and predicted labels   # 合并所有真实和预测标签
        true_labels = torch.cat(true_labels_list, dim=0).cpu().numpy()
        predicted_labels = torch.cat(predicted_labels_list, dim=0).cpu().numpy()

        # compute metrics   # 计算评估指标
        accuracy = 100.0 * self.metrics.cluster_acc(predicted_labels, true_labels)
        nmi = 100.0 * self.metrics.nmi(predicted_labels, true_labels)
        ari = 100.0 * self.metrics.ari(predicted_labels, true_labels)

        # 根据参数决定返回的内容
        if return_loss:
            return total_loss, recon_loss, gauss_loss, cat_loss, accuracy, nmi, ari
        else:
            return accuracy, nmi, ari

    # 训练函数
    def train(self, train_loader, val_loader):
        """Train the model

        Args:
            train_loader: (DataLoader) corresponding loader containing the training data
            val_loader: (DataLoader) corresponding loader containing the validation data

        Returns:
            output: (dict) contains the history of train/val loss
        """
        # 初始化优化器
        optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate)
        # 初始化历史记录列表
        train_history_acc, val_history_acc = [], []
        train_history_nmi, val_history_nmi = [], []
        train_history_ari, val_history_ari = [], []

        # 遍历每个epoch
        for epoch in range(1, self.num_epochs + 1):
            # 训练一个epoch并验证
            train_loss, train_rec, train_gauss, train_cat, train_acc, train_nmi, train_ari = self.train_epoch(optimizer,
                                                                                                              train_loader)
            val_loss, val_rec, val_gauss, val_cat, val_acc, val_nmi, val_ari = self.test(val_loader, True)

            # if verbose then print specific information about training
            # 根据详细程度输出不同信息
            if self.verbose == 1:
                print("(Epoch %d / %d)" % (epoch, self.num_epochs))
                print("Train - REC: %.5lf;  Gauss: %.5lf;  Cat: %.5lf;" % \
                      (train_rec, train_gauss, train_cat))
                print("Valid - REC: %.5lf;  Gauss: %.5lf;  Cat: %.5lf;" % \
                      (val_rec, val_gauss, val_cat))
                print(
                    "Accuracy=Train: %.5lf; Val: %.5lf   NMI=Train: %.5lf; Val: %.5lf Train_ARI: %.3lf; Val_ARI: %.3lf   Total Loss=Train: %.5lf; Val: %.5lf" % \
                    (train_acc, val_acc, train_nmi, val_nmi, train_ari, val_ari, train_loss, val_loss))
            else:
                print(
                    '(Epoch %d / %d) Train_Loss: %.3lf; Val_Loss: %.3lf   Train_ACC: %.3lf; Val_ACC: %.3lf   Train_NMI: %.3lf; Val_NMI: %.3lf Train_ARI: %.3lf; Val_ARI: %.3lf' % \
                    (epoch, self.num_epochs, train_loss, val_loss, train_acc, val_acc, train_nmi, val_nmi, train_ari,
                     val_ari))

            # decay gumbel temperature
            # 衰减Gumbel温度
            if self.decay_temp == 1:
                self.gumbel_temp = np.maximum(self.init_temp * np.exp(-self.decay_temp_rate * epoch), self.min_temp)
                if self.verbose == 1:
                    print("Gumbel Temperature: %.3lf" % self.gumbel_temp)

            # 保存历史记录
            train_history_acc.append(train_acc)
            val_history_acc.append(val_acc)
            train_history_nmi.append(train_nmi)
            val_history_nmi.append(val_nmi)
            train_history_ari.append(train_ari)
            val_history_ari.append(val_ari)

            # 返回训练历史
        return {'train_history_nmi': train_history_nmi, 'val_history_nmi': val_history_nmi,
                'train_history_ari': train_history_ari, 'val_history_ari': val_history_ari,
                'train_history_acc': train_history_acc, 'val_history_acc': val_history_acc}

    def latent_features(self, data_loader, return_labels=False):
        """Obtain latent features learnt by the model

        Args:
            data_loader: (DataLoader) loader containing the data
            return_labels: (boolean) whether to return true labels or not

        Returns:
           features: (array) array containing the features from the data
        """
        # 设置网络为评估模式
        self.network.eval()
        # 初始化特征数组
        N = len(data_loader.dataset)
        features = np.zeros((N, self.gaussian_size))
        if return_labels:
            true_labels = np.zeros(N, dtype=np.int64)
        start_ind = 0
        # 不计算梯度
        with torch.no_grad():
            for (data, labels) in data_loader:
                if self.cuda == 1:
                    data = data.cuda()
                # flatten data  # 展平数据
                data = data.view(data.size(0), -1)
                # 推理获取潜在特征
                out = self.network.inference(data, self.gumbel_temp, self.hard_gumbel)
                latent_feat = out['mean']
                end_ind = min(start_ind + data.size(0), N + 1)

                # return true labels  # 如果需要返回真实标签
                if return_labels:
                    true_labels[start_ind:end_ind] = labels.cpu().numpy()
                # 保存特征
                features[start_ind:end_ind] = latent_feat.cpu().detach().numpy()
                start_ind += data.size(0)
        # 根据参数决定返回内容
        if return_labels:
            return features, true_labels
        return features

    # 重构数据函数
    def reconstruct_data(self, data_loader, sample_size=-1):
        """Reconstruct Data

        Args:
            data_loader: (DataLoader) loader containing the data
            sample_size: (int) size of random data to consider from data_loader

        Returns:
            reconstructed: (array) array containing the reconstructed data
        """
        # 设置网络为评估模式
        self.network.eval()

        # sample random data from loader  # 从数据加载器中随机采样
        indices = np.random.randint(0, len(data_loader.dataset), size=sample_size)
        test_random_loader = torch.utils.data.DataLoader(data_loader.dataset, batch_size=sample_size,
                                                         sampler=SubsetRandomSampler(indices))

        # obtain values  # 获取数据
        it = iter(test_random_loader)
        test_batch_data, _ = next(it)
        original = test_batch_data.data.numpy()
        if self.cuda:
            test_batch_data = test_batch_data.cuda()

            # obtain reconstructed data    # 获取重构数据
        out = self.network(test_batch_data, self.gumbel_temp, self.hard_gumbel)
        reconstructed = out['x_rec']
        return original, reconstructed.data.cpu().numpy()

    # 绘制潜在空间函数
    def plot_latent_space(self, data_loader, save=False):
        """Plot the latent space learnt by the model

        Args:
            data: (array) corresponding array containing the data
            labels: (array) corresponding array containing the labels
            save: (bool) whether to save the latent space plot

        Returns:
            fig: (figure) plot of the latent space
        """
        # obtain the latent features   # 获取潜在特征
        features = self.latent_features(data_loader)

        # plot only the first 2 dimensions  # 绘制前两个维度
        fig = plt.figure(figsize=(8, 6))
        plt.scatter(features[:, 0], features[:, 1], c=labels, marker='o',
                    edgecolor='none', cmap=plt.cm.get_cmap('jet', 10), s=10)
        plt.colorbar()
        if (save):  # 如果需要保存图像
            fig.savefig('latent_space.png')
        return fig

    def random_generation(self, num_elements=1):
        """Random generation for each category

        Args:
            num_elements: (int) number of elements to generate

        Returns:
            generated data according to num_elements
        """
        # categories for each element   # 为每个类别创建标签
        arr = np.array([])
        for i in range(self.num_classes):
            arr = np.hstack([arr, np.ones(num_elements) * i])
        indices = arr.astype(int).tolist()

        # 创建one-hot编码的类别向量
        categorical = F.one_hot(torch.tensor(indices), self.num_classes).float()

        if self.cuda:  # 如果使用CUDA，将数据移到GPU上
            categorical = categorical.cuda()

        # infer the gaussian distribution according to the category
        # 根据类别推断高斯分布
        mean, var = self.network.generative.pzy(categorical)

        # gaussian random sample by using the mean and variance
        # 使用均值和方差生成高斯随机样本
        noise = torch.randn_like(var)
        std = torch.sqrt(var)
        gaussian = mean + noise * std

        # generate new samples with the given gaussian
        # 使用给定高斯生成新样本
        generated = self.network.generative.pxz(gaussian)

        return generated.cpu().detach().numpy()

