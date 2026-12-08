# 中心含球孔立方体的拉伸荷载反演

在边长 2 m、球孔半径 0.30 m 的立方体上，用稀疏带噪位移识别均匀拉伸面力，真值为 **100 kPa**。FEM-NN 与 FE-SOCP 使用相同的有限元平衡方程、观测数据和平衡权重。几何、加载和反演目标见[试验方案](球孔立方体_拉伸荷载反演试验方案.md)与[网格图](results/octant_hex8_mesh_1764_graded.png)。

## 试验设置

八分之一对称模型含 1,764 个 Hex8 单元、2,197 个节点和 6,006 个未约束自由度。材料为各向同性线弹性体，$E=100$ MPa，泊松比为 0.30。每组无放回抽取 439 个节点，只在未约束的位移分量上加噪。**参考位移 $U_{\rm ref}=1.0870$ mm**，取自第 1 组加噪前 407 个可观测轴向位移分量中的最大值，供全部试验共用。每个观测分量独立加上零均值高斯噪声。3% 和 9% 指噪声标准差分别为参考位移的 3%（**0.03261 mm**）和 9%（**0.09783 mm**）。在相同组号下，两档噪声复用相同的节点和标准正态随机数，9% 的扰动逐分量为 3% 的三倍。

| 试验 | 观测组 | 平衡权重 $\omega_{\rm eq}$ | 结果 |
| --- | --- | --- | --- |
| 3% 噪声，基线对照 | 第 1 至 20 组 | 1、5 | [20 组统计](results/noise_03pct/baseline_summary.csv) |
| 3% 噪声，权重扫描 | 第 2 至 6 组 | 1、5、10、1000、3000、5000 | [3% 全部结果](results/noise_03pct/per_run_metrics.csv) |
| 9% 噪声，权重扫描 | 第 2 至 6 组 | 1、5、10、1000、3000 | [9% 全部结果](results/noise_09pct/per_run_metrics.csv) |

3% 扫描在权重 1 和 5 处直接复用相同组号的基线解。共 170 个不同的反演结果，3% 噪声 120 个，9% 噪声 50 个，两种方法各占一半。各次 FEM-NN 采用相同初始化，荷载初值为 54.352 kPa，训练 50,000 步 Adam。FE-SOCP 使用 MATLAB R2025b、CVX 2.2、SDPT3 和 `cvx_precision best`。对 1000 及以上的权重，FE-SOCP 采用等价变量代换，并按原方程核验最终结果。

## 3% 噪声下的 20 组基线

下表给出 20 组的均值 ± 样本标准差，计算时间仅列均值。荷载绝对相对误差先逐组取绝对值，再求平均。位移误差的参照是对应自由度上的无噪 FEM 位移，相对平衡残差的分母是识别荷载对应的外力向量范数。FEM-NN 计 50,000 步 Adam 的训练时间，FE-SOCP 计 CVX 求解时间。

| 方法 | 平衡项权重 | 识别荷载（kPa） | 荷载绝对相对误差（%） | 观测自由度位移误差（%） | 全场位移误差（%） | 相对平衡残差（%） | 平均计算时间（s） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始带噪观测 | — | — | — | 10.25 ± 0.39 | — | — | — |
| FEM-NN | 1 | 103.29 ± 6.72 | 5.81 ± 4.59 | 10.09 ± 0.37 | 12.12 ± 0.30 | 182.33 ± 11.64 | 112.23 |
| FEM-NN | 5 | 100.11 ± 3.08 | 2.47 ± 1.75 | 5.57 ± 0.54 | 5.11 ± 0.40 | 32.60 ± 4.80 | 112.14 |
| FE-SOCP | 1 | 101.23 ± 5.37 | 4.63 ± 2.79 | 10.25 ± 0.39 | 7.23 ± 0.20 | 88.91 ± 4.07 | 17.37 |
| FE-SOCP | 5 | 101.23 ± 5.37 | 4.63 ± 2.79 | 10.25 ± 0.39 | 7.23 ± 0.20 | 88.91 ± 4.07 | 13.52 |

“原始带噪观测”每组计算一次。取实际观测自由度上的带噪位移减去同点无噪位移，求向量的 $L_2$ 范数，再除以同点无噪位移的 $L_2$ 范数。各方法的“观测自由度位移误差”使用相同分母，将分子中的带噪读数换成反演位移。“全场位移误差”覆盖全部节点的三个位移分量。

## 第 2 至 6 组的权重扫描

两张图使用相同的五个权重，横轴为对数坐标。左图给出荷载绝对相对误差，右图给出全场位移相对 $L_2$ 误差。曲线连接五组的均值，同色阴影覆盖逐组最小值至最大值。细部图放大 0% 至 5% 的误差。3% 试验额外计算的权重 5000 保存在逐组结果表中。

权重为 10 时，在两种噪声水平下，五组 FEM-NN 的荷载误差和全场位移误差都逐组低于相同权重的 FE-SOCP。权重从 1000 增至 3000 后，FEM-NN 的平均全场位移误差在 3% 噪声下从 0.70% 升至 7.91%，在 9% 噪声下从 1.96% 升至 25.95%。FE-SOCP 在这两个权重下的平均全场位移误差分别稳定在 0.268%（3% 噪声）和 0.805%（9% 噪声）。

![3% 噪声下的荷载与全场位移误差](results/noise_03pct/weight_sensitivity_noise_03pct.png)

*Effect of the equilibrium weight at 3% displacement noise. (a) Absolute relative error in identified traction. (b) Relative $L_2$ error in the full displacement field. Lines and shading show the mean and range across five observation groups. Insets show errors up to 5%.* [矢量 PDF](results/noise_03pct/weight_sensitivity_noise_03pct.pdf)

![9% 噪声下的荷载与全场位移误差](results/noise_09pct/weight_sensitivity_noise_09pct.png)

*Effect of the equilibrium weight at 9% displacement noise. (a) Absolute relative error in identified traction. (b) Relative $L_2$ error in the full displacement field. Lines and shading show the mean and range across five observation groups. Insets show errors up to 5%.* [矢量 PDF](results/noise_09pct/weight_sensitivity_noise_09pct.pdf)

## 数据与复现

`results/hex8_system.mat` 保存两档噪声共用的有限元矩阵、单位荷载向量、自由度编号及参考尺度。两档噪声各有一份观测清单，记录组号、采样与噪声种子、观测自由度数和带噪位移误差。[3% 观测清单](results/noise_03pct/observation_groups.csv) · [9% 观测清单](results/noise_09pct/observation_groups.csv)

各组的 `observations.mat` 保存本组两个方法共用的输入。`femnn_w10.pt` 和 `socp_w10.mat` 分别是同组权重 10 的两种方法结果。前者包含模型权重、训练设置和完整记录的 Adam 历史，后者包含自由位移解、识别荷载和求解器记录。

- 在本目录运行 `python plot_weight_sensitivity.py`，直接读取已核验的逐组 CSV，输出用于排版的 PDF 和 400 dpi PNG。
- 从已保存的解重算误差时，运行 `python summarize_paired_inversions.py`。
- 从头复算时，先用 `python prepare_paired_observations.py` 准备观测，运行 `python run_paired_femnn.py`（PyTorch、CUDA）和 MATLAB 的 `run_paired_socp()`（CVX、SDPT3），再汇总、绘图。入口会核验并复用已有解。上述 Python 命令均支持 `--noise 3` 或 `--noise 9`，MATLAB 对应 `run_paired_socp(3)` 或 `run_paired_socp(9)`。
- 重画几何与网格时，运行 `python plot_octant_mesh.py`。
