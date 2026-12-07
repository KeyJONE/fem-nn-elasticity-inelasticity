# 圆孔梁在顶边剪切荷载下的响应

本项目复现修改稿第 3.3 节的图 8 至图 12 和表 4，并用同一圆孔梁比较 FEM-NN、DFEM 和标准强形式 PINN。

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

## FEM-NN 与 DFEM 的无量纲应力散度

[计算脚本](stress_divergence/compute_stress_divergence.py) 分别读取两种方法训练 50,000 步后的权重，在相同的粗、密网格上对网络直接自动微分。下文用后缀 `_nd` 表示无量纲量。各应力分量除以 20 Pa，两个坐标分别为 `x_nd = x / (2 m)` 和 `y_nd = y / (2 m)`。散度的两个分量由下列偏导数组成。

```text
r_x = d(sigma_xx_nd)/d(x_nd) + d(sigma_xy_nd)/d(y_nd)
r_y = d(sigma_xy_nd)/d(x_nd) + d(sigma_yy_nd)/d(y_nd)
```

体力为零时，连续平衡方程要求两个分量均为零。[对照云图](stress_divergence/stress_divergence_comparison_linear.pdf) 绘制节点上的有符号分量，各方法共用线性色标。[FEM-NN 数据](stress_divergence/stress_divergence_nd.mat) 和 [DFEM 数据](stress_divergence/dfem_stress_divergence_nd.mat) 包含节点值、各单元 3 x 3 高斯点的散度及面积权重。原 FEM-NN 数据中记录的检查点文件哈希来自早期独立目录，已核对其模型参数与本项目权重逐张量相同。

按密网格的 133,632 个内部高斯点做面积加权比较，DFEM 在约 74.35% 的面积上散度模长比 FEM-NN 大，粗网格上为 74.11%。局部较大的残差使 FEM-NN 的全域均方根更高。

```powershell
python stress_divergence/compute_stress_divergence.py --method femnn
python stress_divergence/compute_stress_divergence.py --method dfem
python stress_divergence/plot_stress_divergence.py
```

使用已保存的数据重绘时，只需运行最后一条命令。默认比较 FEM-NN 和 DFEM，加上 `--compare-pinn` 可在密网格上依次比较 Q4 FEM、FEM-NN、DFEM 和 PINN。

运行 `python stress_divergence/plot_stress_divergence.py --compare-q4` 可单独生成三列发表版（[PNG](stress_divergence/stress_divergence_three_methods_linear.png)、[PDF](stress_divergence/stress_divergence_three_methods_linear.pdf)）。三列依次为 Q4 FEM、FEM-NN 和 DFEM，上下两行分别为 `r_x` 和 `r_y`，共用 `-1` 至 `1` 的线性色标。

### 密网格 Q4 FEM 的恢复应力散度

运行 `python stress_divergence/compute_q4_stress_divergence.py` 可重新生成 [Q4 高斯点与单元平均数据](stress_divergence/q4_refined_stress_divergence.mat)。[FEM 求解器](fem/solve_refined_q4_reference.m) 已将每个单元 2 x 2 高斯点的结果外推至四个节点，并在共享节点按相邻单元面积加权平均。本算例的材料矩阵为常量，所以先恢复应变再乘材料矩阵，与直接恢复应力等价。[散度计算](stress_divergence/compute_q4_stress_divergence.py) 读取同一参考解的 `stressNodal`，用四个 Q4 型函数分别插值节点上的 `sigma_xx`、`sigma_yy`、`sigma_xy`，在原四个高斯点计算空间导数并组成散度。乘以 (2 m)/(20 Pa) 后得到无量纲散度。

四方法图的第一列（Q4 FEM）按单元上色。上排取该单元四个高斯点上 `r_x` 的算术平均，下排取 `r_y` 的算术平均，均保留正负号。后三列（FEM-NN、DFEM、PINN）先在密网格节点处用自动微分求散度。绘图时，将每个 Q4 沿对角线分成两个三角形，在各三角形内对顶点的散度分量作线性插值，再按等值区间填色。四列共用 `-1` 至 `1` 的线性色标。

图中四列的分量 RMS 均按同一密网格的 59,392 个高斯点（每个单元 2 x 2 点）做面积加权。第一列使用单元平均前的恢复应力散度，`r_x` 和 `r_y` 的 RMS 分别为 1.22194 和 1.27127，向量 RMS 为 1.76331。恢复应力时的节点平均已平滑原始单元应力在公共边上的跳跃。后三列直接将各高斯点的无量纲坐标输入网络，在该点对应力自动微分求散度。计算这三列的 RMS 时，Q4 型函数仅用于确定高斯点的物理位置和积分权重。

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

第一条命令将新训练写入独立目录。第二、三条使用随项目保存的 [PINN 权重](results/pinn/model.pt)。最后两条分别生成[四种方法的线性散度云图](stress_divergence/stress_divergence_four_methods_linear.pdf)和[按图 11、12 版式绘制的 PINN 位移与应力云图](figures/PINN_strong_form_fields.pdf)。散度图上排为 `r_x`，下排为 `r_y`，共用 `-1` 至 `1` 的线性色标。PINN 位移与应力图同时显示加密 FEM 参考解、PINN 预测和绝对误差，并逐行标注节点相对 L2 误差。

下表的散度一栏采用每个单元 3 x 3 高斯点，汇总两个分量得到一个向量 RMS。上文的四方法图则采用每个单元 2 x 2 高斯点，逐行标出各分量的 RMS。位移两栏均使用密网格的 15,152 个节点。

| 方法 | 散度向量的面积加权 RMS | 水平位移相对 L2 误差 | 竖向位移相对 L2 误差 |
| --- | ---: | ---: | ---: |
| FEM-NN | 4.322 | 0.393% | 0.676% |
| DFEM | 3.800 | 0.239% | 0.513% |
| 标准 PINN | 0.00154 | 87.50% | 101.30% |

**面积权重 `w`** 表示一个高斯点在面积积分中代表多少物理面积，单位为平方米。在单元 `e` 的第 `(i,j)` 个高斯点，`a_i` 和 `a_j` 是参考单元两个方向的一维高斯积分权重，`J` 是从参考坐标到物理坐标（米）的雅可比矩阵。该点的面积权重为

```text
w = a_i * a_j * abs(det(J))
```

例如，对面积为 `A` 的矩形单元做 2 x 2 高斯积分时，每个点的 `w` 都是 `A/4`。一般四边形的 `det(J)` 可随高斯点的位置变化。

令 `g` 遍历全网格的所有高斯点。`sum_g(w[g])` 就是网格总面积，约为 1.96860 平方米。散度向量的面积加权均方根为

```text
RMS = sqrt(sum_g(w[g] * (r_x[g]^2 + r_y[g]^2)) / sum_g(w[g]))
```

单个分量的 RMS 只取该分量的平方。这里的 `w` 仅用于按面积汇总结果。Q4 图中一个单元的颜色取四个高斯点的算术平均，每点占 1/4。PINN 训练的五个损失项另按系数 1 相加。

位移相对 L2 误差采用节点值。例如水平位移为 `100% * sqrt(sum_k((u_pred[k] - u_FEM[k])^2) / sum_k(u_FEM[k]^2))`，其中 `k` 遍历全部评估节点。竖向位移用 `v` 作同样计算。

标准 PINN 在本次等权训练后，顶边无量纲牵引的残差范数仍为规定牵引范数的 84.02%。这个解在域内接近平衡，但没有准确满足施加的面力。
