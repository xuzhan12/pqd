# IEEE 1159 26 类数据集 SNR 对比（seed 42）

每个条件（无噪声、40、30、20 dB）各自训练并在同条件测试集上评估；所有模型共用同一训练配方，
同一条件下看到的带噪数据完全相同（按种子生成）。表中为测试集准确率（%）。

DualBranchRepVGG 有两个候选配置（DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss)；DualBranchRepVGG (1-D LF + 2-D HF, tone + envelope bands, no HF aux loss)），
每个条件取验证集准确率最高的那个；这个选择不看测试集。

## 主表：DualBranchRepVGG（每个条件按验证集选配置）与两个对照

| 条件 | DualBranchRepVGG 所选配置 | 验证 | 测试 | RepVGG-A0 | 2D-DSCNN | 目标 | 达标 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| clean | DualBranchRepVGG (1-D LF + 2-D HF, tone + envelope bands, no HF aux loss) | 99.54 | 99.60 | 98.33 | 99.50 | 99% | 是 |
| 40dB | DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss) | 99.46 | 99.54 | 98.86 | 99.60 | 99% | 否 |
| 30dB | DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss) | 99.29 | 99.08 | 98.03 | 98.78 | 99% | 是 |
| 20dB | DualBranchRepVGG (1-D LF + 2-D HF, tone + envelope bands, no HF aux loss) | 90.59 | 90.08 | 89.19 | 89.69 | 90% | 是 |

## 单一配置：DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss)

每个条件都用同一配置时的结果，便于与主表对照。

| 条件 | 测试 | 对照最高 | 目标 | 达标 |
| --- | ---: | ---: | ---: | --- |
| clean | 99.56 | 99.50 | 99% | 是 |
| 40dB | 99.54 | 99.60 | 99% | 否 |
| 30dB | 99.08 | 98.78 | 99% | 是 |
| 20dB | 89.82 | 89.69 | 90% | 否 |

## 消融：其他配置与读同一前端的对照

| 条件 | DualBranchRepVGG (1-D LF + 2-D HF, no HF aux loss) | 2D-DSCNN (tone band) | 2D-DSCNN (tone + envelope bands) | DualBranchRepVGG (raw input) | DualBranchRepVGG (scalogram, 1-D branches, no HF aux loss) |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 99.38 | 99.59 | 99.69 | 98.21 | 98.73 |
| 40dB | 99.44 | 99.58 | 99.60 | 98.05 | 99.04 |
| 30dB | 98.77 | 99.05 | 99.27 | 96.45 | 97.81 |
| 20dB | 87.79 | 90.91 | 91.33 | 87.05 | 88.24 |

## 各运行的验证集最佳轮次与参数量

| 条件 | 模型 | 参数量 | 最佳轮次 / 运行轮数 | 验证准确率 (%) | 测试准确率 (%) | 宏 F1 (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 20dB | 2D-DSCNN | 0.68 M | 23 / 38 | 89.88 | 89.69 | 89.69 |
| 20dB | 2D-DSCNN (tone + envelope bands) | 0.68 M | 20 / 35 | 91.68 | 91.33 | 91.35 |
| 20dB | 2D-DSCNN (tone band) | 0.68 M | 18 / 33 | 90.76 | 90.91 | 90.96 |
| 20dB | DualBranchRepVGG (raw input) | 0.79 M | 91 / 100 | 86.81 | 87.05 | 87.06 |
| 20dB | DualBranchRepVGG (scalogram, 1-D branches, no HF aux loss) | 0.83 M | 31 / 46 | 88.40 | 88.24 | 88.27 |
| 20dB | DualBranchRepVGG (1-D LF + 2-D HF, tone + envelope bands, no HF aux loss) | 0.58 M | 64 / 79 | 90.59 | 90.08 | 90.13 |
| 20dB | DualBranchRepVGG (1-D LF + 2-D HF, no HF aux loss) | 0.58 M | 99 / 100 | 88.18 | 87.79 | 87.88 |
| 20dB | DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss) | 0.58 M | 47 / 62 | 90.28 | 89.82 | 89.89 |
| 20dB | RepVGG-A0 | 3.18 M | 87 / 100 | 89.47 | 89.19 | 89.23 |
| 30dB | 2D-DSCNN | 0.68 M | 39 / 54 | 98.90 | 98.78 | 98.78 |
| 30dB | 2D-DSCNN (tone + envelope bands) | 0.68 M | 47 / 62 | 99.29 | 99.27 | 99.27 |
| 30dB | 2D-DSCNN (tone band) | 0.68 M | 36 / 51 | 99.21 | 99.05 | 99.05 |
| 30dB | DualBranchRepVGG (raw input) | 0.79 M | 86 / 100 | 96.69 | 96.45 | 96.44 |
| 30dB | DualBranchRepVGG (scalogram, 1-D branches, no HF aux loss) | 0.83 M | 25 / 40 | 97.58 | 97.81 | 97.81 |
| 30dB | DualBranchRepVGG (1-D LF + 2-D HF, tone + envelope bands, no HF aux loss) | 0.58 M | 41 / 56 | 99.08 | 99.01 | 99.01 |
| 30dB | DualBranchRepVGG (1-D LF + 2-D HF, no HF aux loss) | 0.58 M | 47 / 62 | 98.71 | 98.77 | 98.77 |
| 30dB | DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss) | 0.58 M | 91 / 100 | 99.29 | 99.08 | 99.08 |
| 30dB | RepVGG-A0 | 3.18 M | 92 / 100 | 97.79 | 98.03 | 98.01 |
| 40dB | 2D-DSCNN | 0.68 M | 50 / 65 | 99.60 | 99.60 | 99.60 |
| 40dB | 2D-DSCNN (tone + envelope bands) | 0.68 M | 47 / 62 | 99.54 | 99.60 | 99.60 |
| 40dB | 2D-DSCNN (tone band) | 0.68 M | 46 / 61 | 99.58 | 99.58 | 99.58 |
| 40dB | DualBranchRepVGG (raw input) | 0.79 M | 100 / 100 | 98.09 | 98.05 | 98.04 |
| 40dB | DualBranchRepVGG (scalogram, 1-D branches, no HF aux loss) | 0.83 M | 81 / 96 | 99.19 | 99.04 | 99.04 |
| 40dB | DualBranchRepVGG (1-D LF + 2-D HF, tone + envelope bands, no HF aux loss) | 0.58 M | 31 / 46 | 99.32 | 99.46 | 99.46 |
| 40dB | DualBranchRepVGG (1-D LF + 2-D HF, no HF aux loss) | 0.58 M | 46 / 61 | 99.47 | 99.44 | 99.44 |
| 40dB | DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss) | 0.58 M | 62 / 77 | 99.46 | 99.54 | 99.54 |
| 40dB | RepVGG-A0 | 3.18 M | 87 / 100 | 98.97 | 98.86 | 98.86 |
| clean | 2D-DSCNN | 0.68 M | 28 / 43 | 99.60 | 99.50 | 99.50 |
| clean | 2D-DSCNN (tone + envelope bands) | 0.68 M | 62 / 77 | 99.65 | 99.69 | 99.69 |
| clean | 2D-DSCNN (tone band) | 0.68 M | 38 / 53 | 99.60 | 99.59 | 99.59 |
| clean | DualBranchRepVGG (raw input) | 0.79 M | 71 / 86 | 98.24 | 98.21 | 98.19 |
| clean | DualBranchRepVGG (scalogram, 1-D branches, no HF aux loss) | 0.83 M | 75 / 90 | 98.88 | 98.73 | 98.73 |
| clean | DualBranchRepVGG (1-D LF + 2-D HF, tone + envelope bands, no HF aux loss) | 0.58 M | 60 / 75 | 99.54 | 99.60 | 99.60 |
| clean | DualBranchRepVGG (1-D LF + 2-D HF, no HF aux loss) | 0.58 M | 51 / 66 | 99.38 | 99.38 | 99.38 |
| clean | DualBranchRepVGG (1-D LF + 2-D HF, tone band, no HF aux loss) | 0.58 M | 68 / 83 | 99.53 | 99.56 | 99.56 |
| clean | RepVGG-A0 | 3.18 M | 87 / 100 | 98.42 | 98.33 | 98.33 |
