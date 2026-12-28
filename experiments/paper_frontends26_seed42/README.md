# 26 类 FHSCST 前端对照

运行命令（项目根目录）：

```shell
python -m snr_benchmark.run_fhscst --models fhscst --conditions 20dB 30dB 40dB clean --output experiments/paper_frontends26_seed42 --gpu-memory-fraction 0.7
```

本次固定种子 42。与 dual_spectral_bands 共用数据生成、带噪划分、网络分支、低高频切分、训练与评估程序。替换原 Morlet 前端，保留 96 行与 320 帧接口。训练均值和方差按新前端重新估计。

FHSCST 依据 Yin 等（DOI 10.1016/j.epsr.2025.112197）。在单边幅度谱上五次五点均值平滑，归一化峰阈值 0.007，仅对选中 FFT 频点计算自卷积 Hann 窗变换。3200 Hz 下长度 65 和 160 的周期 Hann 原窗按采样率缩放，项目 6400 Hz 下取 130 和 320。沿用项目 130–400 Hz tone 频段配置长窗，其余短窗。将 20–3000 Hz 峰映射到最近对数频率行，同格多峰逐时刻取最大值。该映射和频段边界是适配现有网络的决定。CUDA 合成检查验证零输入、50 Hz 单音定位和幅值。归档本版时训练已启动。
