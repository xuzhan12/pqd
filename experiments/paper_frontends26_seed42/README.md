# 26 类 FHSCST 前端对照

运行命令（项目根目录）：

```shell
python -m snr_benchmark.run_fhscst --models fhscst --conditions 20dB 30dB 40dB clean --output experiments/paper_frontends26_seed42 --gpu-memory-fraction 0.7
```

本次固定种子 42。与 dual_spectral_bands 共用数据生成、带噪划分、网络分支、低高频切分、训练与评估程序。替换原 Morlet 前端，保留 96 行与 320 帧接口。训练均值和方差按新前端重新估计。

FHSCST 依据 Yin 等（DOI 10.1016/j.epsr.2025.112197）。在单边幅度谱上五次五点均值平滑，归一化峰阈值 0.007，仅对选中 FFT 频点计算自卷积 Hann 窗变换。3200 Hz 下长度 65 和 160 的周期 Hann 原窗按采样率缩放，项目 6400 Hz 下取 130 和 320。沿用项目 130–400 Hz tone 频段配置长窗，其余短窗。将 20–3000 Hz 峰映射到最近对数频率行，同格多峰逐时刻取最大值。该映射和频段边界是适配现有网络的决定。CUDA 合成检查验证零输入、50 Hz 单音定位和幅值。归档本版时训练已启动。

## NCME 实验

先执行 `python -m snr_benchmark.prepare_ncme --workers 6`，随后执行 `python -m snr_benchmark.run_ncme`。使用原始波形的训练均值和标准差；两路共享增益与循环平移，额外训练噪声分配给残差。低频行由目标模态的 Morlet 系数构成，高频行由输入减去目标模态后的 Morlet 系数构成。这样保留了未分配的噪声。以验证集选轮次，每个条件独立训练。预处理在 CPU 上用带状线性方程求解器并行运行，网络训练在 CUDA 上进行。

根据 Xu 与 Liao 的目标函数式 (29)，取 q=x−uC−vS−ω−λ/α，d 为解调得到的瞬时频率偏差。闭式残差为 r=αd⁴q/(2τ²+αd⁴)，在 d=0 处取连续极限 0。采用 50 Hz 初始化、二阶差分边界、基于差分 MAD 的噪声半径估计及最多 80 次迭代；指标记录各划分达到上限的比例。以上为项目适配参数。两条已知调幅基波加五次谐波的合成波形，相对基波误差分别为 8.49% 和 4.11%，两条均达到迭代上限。
