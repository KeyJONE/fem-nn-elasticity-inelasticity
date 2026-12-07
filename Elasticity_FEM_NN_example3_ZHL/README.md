# 圆孔梁在顶边剪切荷载下的响应

本项目比较同一圆孔梁上的 FEM-NN、DFEM 和标准强形式 PINN。目录中图 8 至图 12 和表 4 的文件名沿用早期修改稿第 3.3 节的编号。三列应力散度对照图在当前稿件中为图 7。

## 算例与网格

矩形梁长 2 m、高 1 m，圆孔中心在 (0.5, 0.5) m，半径为 0.1 m。模型采用小应变平面应力和单位厚度，弹性模量为 1000 Pa，泊松比为 0.3。左边约束 `u = 0`，底边约束 `u = v = 0`。顶边面力为 `t_x = -(10 Pa/m) * x`、`t_y = 0`。孔壁和右边界无面力，体力为零。

| 用途 | 节点数 | Q4 单元数 | 数据 |
| --- | ---: | ---: | --- |
| FEM-NN 和 DFEM 的训练网格，也是 PINN 配点的来源 | 1,004 | 928 | [坐标、连接关系、刚度矩阵、荷载和约束自由度](data/coarse_system.mat) |
| FEM 参考解和三种网络的场评估 | 15,152 | 14,848 | [加密网格、位移、应变和应力](data/refined_q4_reference.mat) |

两份 MAT 保留了各自的索引约定。粗网格文件中的单元连接关系和自由度从 0 开始，加密网格文件中的单元连接关系从 1 开始。[MATLAB 求解器](fem/solve_refined_q4_reference.m) 从粗网格连续加密两次，会把孔壁上的新节点投影到圆弧。图 9 绘制的是张量剪应变，为工程剪应变的一半，即 `epsilon_xy = gamma_xy / 2`。

## 训练与评估

[FEM-NN](train_femnn.py) 最小化未约束自由度上无量纲平衡残差的 L2 范数。[DFEM](train_dfem.py) 最小化无量纲离散总势能。两组使用同一个[位移网络](model.py)、同一粗网格和相同的初始参数。网络有 7 个 tanh 隐层，每层 60 个神经元，使用双精度、Xavier 初始化和种子 1234。两组均训练 50,000 步 Adam，初始学习率为 0.001，在第 20,000 和 35,000 步完成后各乘以 0.1。论文计算使用的参考尺度为 2 m、0.04 m、20 Pa 和 40 N，分别对应长度、位移、应力和力。

[results/femnn](results/femnn/) 和 [results/dfem](results/dfem/) 各含论文的模型权重、训练历史、加密网格预测、顶边五个测点的结果，以及各场的误差。预测应力由位移网络对无量纲坐标自动微分得到。

在项目根目录运行以下命令。Python 依赖见 [requirements.txt](requirements.txt)，论文图使用 Times New Roman。训练记录的 PyTorch 版本为 2.6.0+cu124。前两条命令读取已有权重并更新各自的评估结果。后两条从头训练，并把新结果写入单独的目录。

```powershell
python evaluate_fields.py femnn
python evaluate_fields.py dfem
python train_femnn.py --output results/new_femnn
python train_dfem.py --output results/new_dfem
```

如需独立重算加密 FEM 参考解，可在项目根目录的 MATLAB 命令窗口执行以下命令。参数指定新文件的路径。

```matlab
addpath('fem')
solve_refined_q4_reference('refined_q4_check.mat');
```

## 论文图表

| 结果 | 内容 | 生成命令 |
| --- | --- | --- |
| [图 8](figures/Fig08_beam_geometry_meshes.pdf)、[图 9](figures/Fig09_beam_reference_strains.pdf)、[图 10](figures/Fig10_beam_sampling_comparison.pdf) | 几何与网格、FEM 参考应变、采样布置 | `python plots/plot_geometry_strains_sampling.py` |
| [图 11](figures/Fig11_FEM_NN_residual_fields.pdf)、[图 12](figures/Fig12_DFEM_energy_fields.pdf) | FEM-NN 和 DFEM 的位移、应力及误差 | `python plots/plot_method_comparisons.py` |
| [表 4 数据](tables/Table04_top_boundary.csv) 和 [LaTeX 表格](tables/Table04_top_boundary.tex) | 顶边五点的位移与应力 | `python tables/make_top_boundary_table.py` |

图 10(a) 按 Fuhg 和 Bouklas 的文献重建 300 x 150 的 mDEM 采样网格，孔外有 44,296 个网格点。该面板用于比较布点，图 11、图 12 和表 4 使用本地 FEM、FEM-NN 和 DFEM 的结果。

## 无量纲应力散度

散度有两个分量，$r_x$ 衡量水平方向的平衡，$r_y$ 衡量竖直方向的平衡。本算例体力为零，精确解在域内满足 $r_x=r_y=0$。用 2 m 归一化坐标、用 20 Pa 归一化应力后，对无量纲坐标求导得到

$$
r_x=\frac{\partial\sigma_{xx,\mathrm{nd}}}{\partial x_{\mathrm{nd}}}+\frac{\partial\sigma_{xy,\mathrm{nd}}}{\partial y_{\mathrm{nd}}},\qquad r_y=\frac{\partial\sigma_{xy,\mathrm{nd}}}{\partial x_{\mathrm{nd}}}+\frac{\partial\sigma_{yy,\mathrm{nd}}}{\partial y_{\mathrm{nd}}}.
$$

### 论文图 7 的数字怎么读

图 7（[PDF](stress_divergence/stress_divergence_three_methods_linear.pdf)、[PNG](stress_divergence/stress_divergence_three_methods_linear.png)）从左到右依次比较 Q4 FEM、FEM-NN 和 DFEM。上排每幅图下面的数字是水平方向的 RMS（均方根），下排是竖直方向的 RMS。例如，FEM-NN 上排的 **2.62** 衡量整个梁的水平平衡残差，下排的 **3.44** 衡量整个梁的竖直平衡残差。[四列扩展图](stress_divergence/stress_divergence_four_methods_linear.pdf) 增加了标准 PINN，计算方法相同。

**图下的数字**按论文式 (28) 计算。三种方法都在同一张加密网格上评估，每个 Q4 单元取 $2\times2=4$ 个高斯点，14,848 个单元合计 59,392 点。计算水平 RMS 时，将每个点的 $r_x$ 平方，按该点代表的物理面积 $w_g$ 加权求平均，再开平方。计算竖直 RMS 时，把 $r_x$ 换成 $r_y$。$w_g$ 等于参考单元的高斯积分权重乘以该点映射的雅可比行列式绝对值，所有点的权重之和就是梁扣除圆孔后的面积（约 1.96860 平方米）。

$$
\mathrm{RMS}(r_a)=\sqrt{\frac{\sum_g w_g\,r_a(g)^2}{\sum_g w_g}},\qquad a=x,y.
$$

**图中的颜色**表示带符号的局部散度，共用 $-1$ 至 $1$ 的线性色标。超出范围的值显示为端点颜色。计算 RMS 时使用完整数值。

- **第一列 Q4 FEM** 用[加密 FEM 参考解](data/refined_q4_reference.mat)恢复节点应力。先把高斯点应变外推至单元节点，在共享节点按相邻单元面积平均，再乘材料矩阵得到节点应力。在单元内用 Q4 型函数插值该应力并求导，得到四个高斯点的散度。上排用四个 $r_x$ 的算术平均值给该单元上色，下排同理。图下的 RMS 使用单元平均之前的高斯点值。
- **其余各列（神经网络）** 在加密网格的节点处用自动微分求散度，将每个 Q4 划分成两个三角形，在三角形内线性插值节点值来画云图。计算 RMS 时，另在高斯点直接对网络求导。此处 Q4 型函数用于确定积分点的位置和面积权重。

### 为什么还计算每单元 3 × 3 个高斯点

为检查四个点是否足以算准网络的 RMS，保持网格和训练好的网络不变，将每个单元的积分点从 4 个增加到 9 个，全网格共 133,632 点。重新计算后，FEM-NN 和 DFEM 在两个方向上的 RMS 与图 7 所用结果的绝对差都小于 0.00003。

这组 9 点数据也用于比较残差出现在梁的哪些区域。在每个高斯点计算散度大小 $\sqrt{r_x^2+r_y^2}$，再把 FEM-NN 的散度大小低于 DFEM 的点所代表的面积加起来，约占梁面积的 **74.35%**（加密网格）。同样计算在粗网格上得到 74.11%。

### 三种网络的整体散度与位移误差

表中每种网络只列**一个整体散度值**。在加密网格每个单元的 9 个高斯点上，先算 $r_x^2+r_y^2$，再按面积加权求平均并开平方。以 FEM-NN 为例，在这组点上分别算得两个方向的 RMS 为 2.61736 和 3.43897，合起来就是 $\sqrt{2.61736^2+3.43897^2}\approx 4.322$。位移误差则在加密网格的 15,152 个节点上与 Q4 FEM 位移比较。

| 方法 | 整体散度 RMS | 水平位移相对 L2 误差 | 竖直位移相对 L2 误差 |
| --- | ---: | ---: | ---: |
| FEM-NN | 4.322 | 0.393% | 0.676% |
| DFEM | 3.800 | 0.239% | 0.513% |
| 标准 PINN | 0.00154 | 87.50% | 101.30% |

### 计算与重绘

[网络散度脚本](stress_divergence/compute_stress_divergence.py)读取已有权重。[FEM-NN](stress_divergence/stress_divergence_nd.mat)、[DFEM](stress_divergence/dfem_stress_divergence_nd.mat) 和 [PINN](stress_divergence/pinn_stress_divergence_nd.mat) 的数据文件保存了节点散度、每单元 9 个高斯点的散度和面积权重，以及加密网格每单元 4 点计算的分量 RMS。[Q4 散度脚本](stress_divergence/compute_q4_stress_divergence.py)可重新生成[四个高斯点的散度和单元平均值](stress_divergence/q4_refined_stress_divergence.mat)。FEM-NN 数据中记录的检查点哈希来自早期目录，其网络参数已与本项目权重逐张量核对。

从算例根目录运行以下命令。使用已保存的数据重绘时，直接运行对应的绘图命令即可。

```powershell
python stress_divergence/compute_stress_divergence.py --method femnn
python stress_divergence/compute_stress_divergence.py --method dfem
python stress_divergence/plot_stress_divergence.py --compare-q4
python stress_divergence/plot_stress_divergence.py --compare-pinn
```

不带参数运行 `python stress_divergence/plot_stress_divergence.py` 会生成[仅含 FEM-NN 和 DFEM 的粗、密网格对照图](stress_divergence/stress_divergence_comparison_linear.pdf)。这份补充图使用各自网格上每单元 9 个高斯点，分别标出两个方向的 RMS。

## 标准强形式 PINN

[训练入口](train_pinn.py) 使用与 FEM-NN、DFEM 相同的位移网络、初始权重、参考尺度和 50,000 步 Adam 学习率计划。两项位移硬约束仍由网络输出实现，底边满足 `u = v = 0`，左边满足 `u = 0`。训练点取自 1,004 节点的粗网格。

| 损失项 | 配点数 | 逐点计算的无量纲残差 |
| --- | ---: | --- |
| 域内平衡 | 852 | `(r_x, r_y)` |
| 顶边牵引 | 39 | `(sigma_xy_nd + x_nd, sigma_yy_nd)` |
| 右边牵引 | 19 | `(sigma_xx_nd, sigma_xy_nd)` |
| 圆孔壁牵引 | 32 | `sigma_nd * n`，即无量纲应力张量乘以指向孔内的单位外法向量 |
| 左边竖向牵引 | 19 | `-sigma_xy_nd` |

每一项把该组所有点及分量放入同一个向量，取普通 L2 范数，五个范数的权重均为 1，直接相加。散度损失只在严格内部节点计算。底边只施加位移约束，矩形的四个角点均不计入牵引损失。训练后的散度统计在单元内部高斯点上计算，位移和应力相对 L2 误差与论文一致，在同一组 15,152 个节点上与加密 FEM 比较。

```powershell
python train_pinn.py --output results/new_pinn
python evaluate_fields.py pinn
python stress_divergence/compute_stress_divergence.py --method pinn
python stress_divergence/plot_stress_divergence.py --compare-pinn
python plots/plot_method_comparisons.py --pinn
```

第一条命令将新训练写入独立目录。第二、三条使用随项目保存的 [PINN 权重](results/pinn/model.pt)。最后两条分别生成[四种方法的线性散度云图](stress_divergence/stress_divergence_four_methods_linear.pdf)和[按图 11、12 版式绘制的 PINN 位移与应力云图](figures/PINN_strong_form_fields.pdf)。PINN 位移与应力图同时显示加密 FEM 参考解、PINN 预测和绝对误差，并逐行标注节点相对 L2 误差。

标准 PINN 在本次等权训练后，顶边无量纲牵引的残差范数仍为规定牵引范数的 84.02%。这个解在域内接近平衡，但没有准确满足施加的面力。
