# SefMIC GMVAE 两个消融实验（按当前上传主程序重新修订）

## 1. 数据集路径

两个实验均保持当前数据集路径不变：

- Train: `/data/user/Data/Yale_HER2_cohort/Train`
- Test: `/data/user/Data/Yale_HER2_cohort/Test`
- Val: 当前主程序没有独立 Val，因此沿用 `/data/user/Data/Yale_HER2_cohort/Test`

## 2. 两个消融的实际实现

### wo_soft_assignment

```text
use_soft_assignment = 0
use_psl = 1
gmvae_reg_weight = 0.01
```

GMVAE 推断网络仍保留，`prob_cat` 仍用于得到 `argmax` 硬类别；但是簇中心由硬分配实例的普通均值计算，不再使用 `prob_cat[:, k]` 概率加权。

### wo_psl

```text
use_soft_assignment = 1
use_psl = 0
gmvae_reg_weight = 0.0
```

概率加权软分配保持不变；但 `entropy_regularization(logits, prob)` 不再计算，且主程序强制有效 PSL 权重为 0。

## 3. 目录结构

```text
Ablation_Scripts/
├── python/
│   ├── SefMIC_main_for_DHMC_Kidney_GMVAE_ablation.py
│   ├── SefMIC_model_modules_GMVAE2_ablation.py
│   └── training_testing_for_SefMIC_GMVAE.py
├── wo_soft_assignment/
└── wo_psl/
```

## 4. 部署

将整个 `SefMIC_GMVAE_ablation_revised` 目录放到服务器：

```text
/data/user/SefMIC_Public2/Ablation_Scripts/
```

如果实际目录不是这个路径，只需修改两个 `00_config.sh` 中的 `PROJECT_ROOT` 或 `MAIN_SCRIPT`。

## 5. 运行

去掉软分配：

```bash
cd /data/user/SefMIC_Public2/Ablation_Scripts/wo_soft_assignment
bash 05_check_environment.sh
bash 06_run_all_nohup.sh
```

去掉 PSL：

```bash
cd /data/user/SefMIC_Public2/Ablation_Scripts/wo_psl
bash 05_check_environment.sh
bash 06_run_all_nohup.sh
```

`06_run_all_nohup.sh` 会后台启动完整流程，并立即显示实时 `pipeline_launcher_*.log`。

按 `Ctrl+C` 只退出日志查看，不停止后台训练。

## 6. 日志

每个实验独立保存：

```text
Ablation_Results/Yale_HER2_cohort/<ablation>/Logs/
├── train_*.log
├── test_*.log
├── export_*.log
├── pipeline_launcher_*.log
├── environment_*.txt
└── *.pid
```

权重：

```text
Ablation_Results/Yale_HER2_cohort/<ablation>/Weights/
```

结果：

```text
Ablation_Results/Yale_HER2_cohort/<ablation>/Results/
```

