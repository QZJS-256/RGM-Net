# 修正版说明

本版本修复了以下问题：

1. 主程序不再导入原始 `Models.SefMIC_model_modules_GMVAE2`。
2. 主程序优先导入同目录的 `SefMIC_model_modules_GMVAE2_ablation.py`。
3. 主程序优先导入同目录的 `training_testing_for_SefMIC_GMVAE.py`。
4. 启动时打印实际加载的模型模块和训练模块路径。
5. 启动时检查 Head 是否支持 `use_soft_assignment` 和 `use_psl`，避免训练开始后才报错。
6. `parallel_gpu_ids` 保持 `nargs='+'` 与 Shell 的 `0 1 2 3` 传参方式一致。
7. Head 中：
   - `use_soft_assignment=False` 使用 argmax 硬分配计算簇中心；
   - `use_psl=False` 完全跳过 entropy_regularization；
   - 三个开关统一转换为 bool。

## 部署

将三个 Python 文件放到：

`/data/user/SefMIC_Public2/Ablation_Scripts/python/`

覆盖前建议备份原文件。

## 验证

```bash
cd /data/user/SefMIC_Public2/Ablation_Scripts/python
/home/user/miniconda3/envs/user/bin/python verify_ablation_files.py
```

然后重新运行对应消融目录中的：

```bash
bash 06_run_all_nohup.sh
```

日志开头应打印：

```text
[Import] Ablation model module: .../Ablation_Scripts/python/SefMIC_model_modules_GMVAE2_ablation.py
[Import] Training module: .../Ablation_Scripts/python/training_testing_for_SefMIC_GMVAE.py
```
