# 电能质量扰动分类实验

本仓库保存 IEEE 1159 26 类合成波形的生成器、分噪声训练与评估程序、模型、测试及实验记录。当前基线为 dual_spectral_bands，低频 1D 与高频 2D 双分支 RepVGG，使用 tone 和 envelope 频带。FHSCST 和 NCME 尚待实现和验证。

## 复现

在仓库根目录使用带 CUDA 的 PyTorch 环境，安装 numpy、scipy、scikit-learn 和 matplotlib，再执行：

```shell
python data/generate_ieee1159_26.py
python -m unittest discover -s tests -p test_snr_benchmark.py
python -m snr_benchmark.run --models dual_spectral_bands --conditions clean 40dB 30dB 20dB --seed 42 --output experiments/reproduction_seed42
```

训练集、验证集与测试集由固定种子生成。每种噪声条件分别训练，以验证集选轮次。历史训练配方、数据哈希和逐类测试结果见 experiments/ieee1159_26_snr 下各条件的 metrics.json。原基线使用 RTX 4060，复测环境为 PyTorch 2.7.1+cu118。
