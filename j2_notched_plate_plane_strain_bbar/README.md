# 平面应变缺口板的 J2 弹塑性分析

几何和循环位移加载取自 Borja 教材，本算例取泊松比 $\nu=0.20$（原例为 0.45）。模型采用小应变 J2 塑性和线性各向同性硬化，$E=200$ GPa，初始屈服应力为 300 MPa，屈服应力随等效塑性应变的斜率为 22.22222 GPa，对应 Borja 记号中的广义硬化模量 $H=400/27$ GPa。网格共有 1,500 个 Hex8 单元、3,172 个节点，厚度方向为一层单元。[几何、网格与加载示意图](data/notched_plate_geometry_loading.png) · [网格文件](data/notched_plate.inp)

## FEM 参考解与 NFEM-EP

上边界总位移从 0 加载到 +10 mm，再卸载到 0，最后反向加载到 −10 mm。三个阶段采用以下加载增量。

| 方法 | 每阶段的加载增量数 | 全程增量数 |
| --- | ---: | ---: |
| 论文中的 MATLAB FEM，纯 Newton（每次取完整 Newton 修正） | 40 | 120 |
| 本仓库六张对照图第一行的 Python FEM，Newton 加回溯线搜索 | 1 | 3 |
| NFEM-EP，每阶段直接训练到目标位移 | 1 | 3 |

用本仓库的 Python FEM 复核时，固定网格、材料、初始位移猜测和收敛准则，纯 Newton 在第一阶段一步加载到 +10 mm 时未能在 80 次迭代内收敛。将该阶段均分为 10 个增量时，第一个 +1 mm 增量仍未收敛。每阶段均分为 40 个增量（每次位移改变量为 0.25 mm）后，纯 Newton 完成了全部 120 个增量。启用线搜索时，第一阶段可一步加载到 +10 mm，经过 9 次 Newton 更新收敛。[本仓库的 FEM 参考求解器](fem_reference.py)

FEM 和 NFEM-EP 都采用二维平面应变 B-bar，每个 Hex8 用 $2\times2\times2$ 共 8 个高斯点积分。B-bar 用单元平均面内应变迹修正两个面内正应变，保持 $\varepsilon_{zz}=0$，应力按三维本构关系计算。两种方法各自从零塑性历史开始，在每个高斯点保存状态，待本步收敛后传入下一步。[二维 B-bar 修正说明](https://mp.weixin.qq.com/s/7Tn-LuvGMfGxOUnXCqdwWQ)

NFEM-EP 在节点上由网络预测位移，严格施加位移边界条件。训练仅最小化无量纲自由度平衡残差的预条件二次型 $\tfrac12\mathbf r_f^{\mathsf T}\mathbf K_{0,ff}^{-1}\mathbf r_f$，其中 $\mathbf K_{0,ff}$ 是初始弹性刚度在自由度上的子矩阵。支座合反力及合力矩仅作诊断。每步进行 5,000 次 Adam 更新，学习率从 $10^{-3}$ 起，在第 2,000 和 3,500 次更新后各乘 0.1；随后用 L-BFGS 精调，最多 5,000 次迭代、1,250 次函数评估。下一步继承网络权重，并重新初始化优化器。

## 各步结果

每张图从上到下依次为 FEM、NFEM-EP 和两者的逐节点绝对差。两种方法的位移直接取节点值。应力分量和等效塑性应变（PEEQ）先从单元的 8 个高斯点外推至 8 个节点，再对共享节点按相邻单元体积加权平均。节点 von Mises 应力由恢复后的节点应力张量计算。PEEQ 外推在弹塑性交界附近可能产生微小负值，绘图和误差统计均保留这些恢复值。

绝对差图上方的百分数为各分量的**无权节点相对 $L_2$ 误差**。对全部 3,172 个节点的预测值与 FEM 值作差，求向量的二范数，再除以同一分量 FEM 节点值的二范数。体积权重只用于上述共享节点的场恢复。

| 加载步 | 上边界总位移 | 位移、von Mises 应力和 PEEQ | 应力分量 |
|---|---:|---|---|
| 01 | +10 mm | [场对照图](results/step_01/fields.png) | [σxx、σyy、σzz、σxy](results/step_01/stress_components.png) |
| 02 | 0 mm | [场对照图](results/step_02/fields.png) | [σxx、σyy、σzz、σxy](results/step_02/stress_components.png) |
| 03 | −10 mm | [场对照图](results/step_03/fields.png) | [σxx、σyy、σzz、σxy](results/step_03/stress_components.png) |

## 运行与重绘

在安装 PyTorch、NumPy、SciPy 和 Matplotlib 的 Python 环境中运行以下命令，重新训练三步 NFEM-EP、求解 B-bar FEM 参考场并生成六张图。程序优先使用 CUDA，可用 `--output-dir` 指定另一个运行目录。

```powershell
python train_nfem_ep.py --no-show
```

[save_data](save_data/) 下的 `step_XX_fields.npz` 按加载步存放节点位移、高斯点场和恢复后的节点场。前缀 `fem_` 标记常规 B-bar FEM 参考值，`nodal_error_percent_` 标记图中的百分数。归档位移单位为 m，应力为 GPa，图中换算为 mm 和 MPa。`step_XX_displacement_z0.mat` 另存 $z=0$ 面的 NFEM-EP 位移。[save_model](save_model/) 中的 `step_XX_weights.pt` 保存每步结束时的网络权重。使用已有 NPZ 重绘六张图可直接运行：

```powershell
python plot_nodal_fields.py
```

## 无量纲 DEM 对照代码

[train_dfem.py](train_dfem.py) 在同一缺口板上实现 He 等的增量能量法。DEM 对每个 Hex8 在单元中心用普通形函数梯度作一点积分，无 B-bar 修正，塑性状态随三个加载步连续更新。优化量为 $\Pi/(F_{\rm ref}U_{\rm ref})$，其中 $U_{\rm ref}=0.01$ m，$F_{\rm ref}U_{\rm ref}=20$ MJ。运行以下命令会将 DEM 自己的结果写入独立目录 `dem_results/`。[He 等，International Journal of Plasticity (2023)](https://doi.org/10.1016/j.ijplas.2023.103531)

```powershell
python train_dfem.py
```
