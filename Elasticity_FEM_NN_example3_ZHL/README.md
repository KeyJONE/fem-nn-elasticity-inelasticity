# 圆孔梁在顶边剪切荷载下的响应

本项目比较同一圆孔梁上的 FEM-NN、DFEM 和标准强形式 PINN。

## 算例与网格

矩形梁长 2 m、高 1 m，圆孔中心在 (0.5, 0.5) m，半径为 0.1 m。模型采用小应变平面应力和单位厚度，弹性模量为 1000 Pa，泊松比为 0.3。左边界规定水平位移 `u = 0`、竖向面力 `t_y = 0`，底边约束 `u = v = 0`。顶边面力为 `t_x = -(10 Pa/m) * x`、`t_y = 0`。孔壁和右边界的面力均为零，体力为零。

| 用途 | 节点数 | Q4 单元数 | 数据 |
| --- | ---: | ---: | --- |
| FEM-NN 和 DFEM 的训练网格，也是 PINN 配点的来源 | 1,004 | 928 | [坐标、连接关系、刚度矩阵、荷载和约束自由度](data/coarse_system.mat) |
| FEM 参考解和三种网络的场评估 | 15,152 | 14,848 | [加密网格、位移、应变和应力](data/refined_q4_reference.mat) |

两份 MAT 保留了各自的索引约定。粗网格文件中的单元连接关系和自由度从 0 开始，加密网格文件中的单元连接关系从 1 开始。[MATLAB 求解器](fem/solve_refined_q4_reference.m) 从粗网格连续加密两次，会把孔壁上的新节点投影到圆弧。参考解中的张量剪应变为工程剪应变的一半，即 `epsilon_xy = gamma_xy / 2`。

## 训练与评估

[FEM-NN](train_femnn.py) 最小化未约束节点自由度上的无量纲离散力平衡残差范数（L2）。[DFEM](train_dfem.py) 最小化无量纲离散总势能。两种方法在同一粗网格上分别训练，使用相同的[网络结构](model.py)和初始权重。从输入坐标到输出位移共有 7 个 tanh 隐藏层，每层 60 个神经元。代码将第一层命名为 `input_layer`，其余六层列在 `hidden_layers` 中。训练使用双精度、Xavier 初始化和随机种子 1234。两组均训练 50,000 步 Adam，初始学习率为 0.001，在第 20,000 和 35,000 步完成后各乘以 0.1。本算例使用的参考尺度为 2 m、0.04 m、20 Pa 和 40 N，分别对应长度、位移、应力和力。

[results/femnn](results/femnn/) 和 [results/dfem](results/dfem/) 各含训练后的模型权重、训练历史、加密网格预测、顶边五个指定位置的预测值，以及各场的误差。

在圆孔梁算例目录 `Elasticity_FEM_NN_example3_ZHL` 下运行以下命令。Python 依赖见 [requirements.txt](requirements.txt)，绘图使用 Times New Roman。训练记录的 PyTorch 版本为 2.6.0+cu124。前两条命令读取已有权重并更新各自的评估结果。后两条从头训练，并把新结果写入单独的目录。

```powershell
python evaluate_fields.py femnn
python evaluate_fields.py dfem
python train_femnn.py --output results/new_femnn
python train_dfem.py --output results/new_dfem
```

如需独立重算加密 FEM 参考解，可将 MATLAB 当前文件夹设为圆孔梁算例目录，再运行以下命令。参数指定新文件的路径。

```matlab
addpath('fem')
solve_refined_q4_reference('refined_q4_check.mat');
```

## 网格、位移与应力结果

| 图表 | 生成命令 |
| --- | --- |
| [几何与网格](figures/Fig08_beam_geometry_meshes.pdf)、[FEM 参考应变](figures/Fig09_beam_reference_strains.pdf)、[采样点布置](figures/Fig10_beam_sampling_comparison.pdf) | `python plots/plot_geometry_strains_sampling.py` |
| [FEM-NN 位移、应力及误差](figures/Fig11_FEM_NN_residual_fields.pdf)、[DFEM 位移、应力及误差](figures/Fig12_DFEM_energy_fields.pdf) | `python plots/plot_method_comparisons.py` |
| 顶边五个位置的位移与应力（[CSV 数据](tables/Table04_top_boundary.csv)、[LaTeX 表格](tables/Table04_top_boundary.tex)） | `python tables/make_top_boundary_table.py` |

采样点布置图中的 mDEM 网格根据 Fuhg 和 Bouklas 的文献重建。300 × 150 的网格在圆孔以外有 44,296 个点。

应力云图中，只有 Q4 FEM 参考场需要外推。每个 Q4 单元先将 4 个高斯点的应变外推到角节点，在共享节点按相邻单元面积加权平均，再由平面应力本构得到参考应力。FEM-NN 和 DFEM 都直接在同一加密网格的节点处对网络位移做自动微分，由位移梯度和同一平面应力本构得到预测应力。

云图中标注的相对 $L_2$ 误差按 $\sigma_{xx}$、$\sigma_{yy}$、$\sigma_{xy}$ 三个应力分量分别计算。对每个分量，将节点预测值与参考值之差的二范数除以节点参考值的二范数，全部 15,152 个节点等权。

## 无量纲应力散度

散度有两个分量，$r_x$ 衡量水平方向的平衡，$r_y$ 衡量竖直方向的平衡。本算例体力为零，精确解在域内满足 $r_x=r_y=0$。用 2 m 归一化坐标、用 20 Pa 归一化应力后，对无量纲坐标求导得到

$$
r_x=\frac{\partial\sigma_{xx,\mathrm{nd}}}{\partial x_{\mathrm{nd}}}+\frac{\partial\sigma_{xy,\mathrm{nd}}}{\partial y_{\mathrm{nd}}},\qquad r_y=\frac{\partial\sigma_{xy,\mathrm{nd}}}{\partial x_{\mathrm{nd}}}+\frac{\partial\sigma_{yy,\mathrm{nd}}}{\partial y_{\mathrm{nd}}}.
$$

### 应力散度云图与分量 RMS

[三种方法的应力散度云图](stress_divergence/stress_divergence_three_methods_linear.png)（[可下载的 PDF 图](stress_divergence/stress_divergence_three_methods_linear.pdf)）从左到右依次比较 Q4 FEM、FEM-NN 和 DFEM。每个数字概括梁域内一个方向的局部平衡残差。例如，FEM-NN 上排的 **2.62** 是水平分量 $r_x$ 的面积加权均方根（RMS），下排的 **3.44** 是竖直分量 $r_y$ 的面积加权均方根。[四列扩展图](stress_divergence/stress_divergence_four_methods_linear.pdf) 增加了标准 PINN，计算方法相同。

Q4 FEM 在加密网格上求解。FEM-NN 和 DFEM 在粗网格上训练，再到同一张加密网格上评估。计算各方法的 RMS 时，每个 Q4 单元取 $2\times2=4$ 个高斯点，14,848 个单元合计 59,392 点。计算水平 RMS 时，将每个点的 $r_x$ 平方，按该点代表的物理面积 $w_g$ 加权求平均，再开平方。计算竖直 RMS 时，把 $r_x$ 换成 $r_y$。$w_g$ 等于参考单元的高斯积分权重乘以该点映射的雅可比行列式绝对值。所有点的权重之和等于这些 Q4 单元的总面积，约为 1.96860 平方米。

$$
\mathrm{RMS}(r_a)=\sqrt{\frac{\sum_g w_g\,r_a(g)^2}{\sum_g w_g}},\qquad a=x,y.
$$

**图中的颜色**表示带符号的局部散度，共用 $-1$ 至 $1$ 的线性色标。超出范围的值显示为端点颜色。计算 RMS 时使用完整数值。

- **第一列 Q4 FEM** 用[加密 FEM 参考解](data/refined_q4_reference.mat)恢复节点应力。先把高斯点应变外推至单元节点，在共享节点按相邻单元面积平均，再乘材料矩阵得到节点应力。在单元内用 Q4 型函数插值该应力并求导，得到四个高斯点的散度。上排用四个 $r_x$ 的算术平均值给该单元上色，下排同理。图下的 RMS 使用单元平均之前的高斯点值。
- **其余各列（神经网络）** 在加密网格的节点处用自动微分求散度，将每个 Q4 划分成两个三角形，在三角形内线性插值节点值来画云图。计算 RMS 时，在各高斯点用自动微分对网络预测的应力求散度。此处 Q4 型函数用于确定积分点的位置和面积权重。

### 三种网络的散度与位移误差

表中的“散度向量 RMS”用一个数概括两个方向的平衡残差。先在每个高斯点算 $r_x^2+r_y^2$，再按面积加权求平均并开平方。例如，FEM-NN 的散度向量 RMS 为 **4.322**。位移误差在加密网格的 15,152 个节点上与 Q4 FEM 位移比较。

| 方法 | 散度向量 RMS | 水平位移相对 L2 误差 | 竖直位移相对 L2 误差 |
| --- | ---: | ---: | ---: |
| FEM-NN | 4.322 | 0.393% | 0.676% |
| DFEM | 3.800 | 0.239% | 0.513% |
| 标准 PINN | 0.00154 | 87.50% | 101.30% |

在同一高斯点比较两种网络的散度大小 $\sqrt{r_x^2+r_y^2}$。把 FEM-NN 散度较小的点所代表的面积相加，估得这部分区域在加密网格上占总面积的 **74.35%**，用粗网格估算为 74.11%。

表中的散度向量 RMS、上述面积占比和[双列对照图](stress_divergence/stress_divergence_comparison_linear.pdf)中标注的分量 RMS，均用每个单元的 3×3 个高斯点计算。

### 计算与重绘

[网络散度脚本](stress_divergence/compute_stress_divergence.py)读取已有权重。[FEM-NN](stress_divergence/stress_divergence_nd.mat)、[DFEM](stress_divergence/dfem_stress_divergence_nd.mat) 和 [PINN](stress_divergence/pinn_stress_divergence_nd.mat) 的数据文件保存了节点和高斯点处的散度、积分权重及 RMS。[Q4 散度脚本](stress_divergence/compute_q4_stress_divergence.py)可重新生成[高斯点散度和单元平均值](stress_divergence/q4_refined_stress_divergence.mat)。FEM-NN 数据中记录的检查点哈希来自早期目录，其网络参数已与本项目权重逐张量核对。

从算例根目录运行以下命令。使用已保存的数据重绘时，直接运行对应的绘图命令即可。

```powershell
python stress_divergence/compute_stress_divergence.py --method femnn
python stress_divergence/compute_stress_divergence.py --method dfem
python stress_divergence/plot_stress_divergence.py --compare-q4
python stress_divergence/plot_stress_divergence.py --compare-pinn
```

不带参数运行 `python stress_divergence/plot_stress_divergence.py` 可重绘 FEM-NN 和 DFEM 在粗、密网格上的双列对照图。

## 标准强形式 PINN

[训练入口](train_pinn.py) 使用与 FEM-NN、DFEM 相同的位移网络、初始权重、参考尺度和 50,000 步 Adam 学习率计划。两项位移硬约束仍由网络输出实现，底边满足 `u = v = 0`，左边满足 `u = 0`。训练点取自 1,004 节点的粗网格。

| 损失项 | 配点数 | 逐点计算的无量纲残差 |
| --- | ---: | --- |
| 域内平衡 | 852 | `(r_x, r_y)` |
| 顶边牵引 | 39 | `(sigma_xy_nd + x_nd, sigma_yy_nd)` |
| 右边牵引 | 19 | `(sigma_xx_nd, sigma_xy_nd)` |
| 圆孔壁牵引 | 32 | `sigma_nd * n`，即无量纲应力张量乘以指向孔内的单位外法向量 |
| 左边竖向牵引 | 19 | `-sigma_xy_nd` |

每一项把该组所有点及分量放入同一个向量，取普通 L2 范数，五个范数的权重均为 1，直接相加。训练时，域内平衡损失取粗网格的 852 个内部节点。底边施加位移约束，矩形外边界的四个角点均不计入牵引损失。训练结束后，在加密网格的高斯点上计算前表所列的散度向量 RMS。位移和应力的相对 L2 误差分别以加密 Q4 FEM 在 15,152 个节点上的对应分量为参照。

独立重训会把新结果写入 `results/new_pinn`。

```powershell
python train_pinn.py --output results/new_pinn
```

复现随仓库提供的 PINN 结果时，在算例目录运行以下命令。前两条读取[已有权重](results/pinn/model.pt)，后两条读取相应的评估数据并重绘云图。

```powershell
python evaluate_fields.py pinn
python stress_divergence/compute_stress_divergence.py --method pinn
python stress_divergence/plot_stress_divergence.py --compare-pinn
python plots/plot_method_comparisons.py --pinn
```

[四列散度云图](stress_divergence/stress_divergence_four_methods_linear.pdf)的最后一列为标准 PINN。[PINN 位移与应力对照图](figures/PINN_strong_form_fields.pdf)给出加密 Q4 FEM 参考解、PINN 预测、绝对误差，以及各分量的节点相对 L2 误差。

标准 PINN 的域内散度向量 RMS 为 0.00154。单独检查顶边的 39 个牵引配点，把各点的预测牵引减去规定牵引，所得残差向量的 L2 范数为规定牵引向量 L2 范数的 84.02%。这说明该网络在顶边仍有较大的荷载误差。
