# 三维弹塑性块体的局部压入（标准三维 B-bar）

**首次从 GitHub 下载后，训练必须从第 1 个加载步开始。** 仓库提供的 `final_result.npz` 可直接重画五步结果。续训需要 `candidate_checkpoint.pt`，这五个文件每个约 43 MB，均未上传。本地训练生成相应检查点后，即可从该步续训。

块体采用标准三维 B-bar。每个 Hex8 单元在八个高斯点上计算体积应变的体积加权平均值。平均值与当前高斯点体积应变之差的三分之一分别加到三个正应变分量上，再进行三维 J2 本构更新。

打开 `train_nfem_ep.py`，修改顶部设置，保存后点击运行。使用已配置的解释器，**脚本参数留空**；不需要 CMD。结果默认保存在项目 `results`。

## 1. 从头训练 1–4 步或 1–5 步

```python
RUN_MODE = 'train'
TRAIN_THROUGH_STEP = 4  # 改成 5 就从头计算 Step 1–5
```

当前默认算 1–4。运行会覆盖本轮对应步骤的结果。每步迭代次数改这里，元组依次为 **Adam、L-BFGS**：

```python
STEP_BUDGETS = {
    1: (5000, 10000),
    2: (5000, 10000),
    3: (5000, 10000),
    4: (5000, 20000),
    5: (5000, 100000),
}
```

例如可将 Step 3 改为 `(5000, 25000)`、Step 4 改为 `(5000, 50000)`，再运行验证。达到平衡阈值或优化器停止更新时，可能提前结束。

## 2. 只重画，不重新训练

字体、色标和视角改 `plot_fields.py`，然后在 `train_nfem_ep.py` 中设置：

```python
RUN_MODE = 'plot'
PLOT_STEPS = (1, 2, 3, 4, 5)  # 只画 Step 3 就写 (3,)
```

读取各步已保存的 `final_result.npz` 和 ABAQUS 参考，覆盖两张图并更新 `metrics.csv`。只选择部分步骤时，表格也只包含这些步骤；全部重画就选择 1–5。

## 3. 用本地检查点续训

例如，要接着计算第 5 步，需先在本地训练到第 4 步，生成下面的检查点。

```python
RUN_MODE = 'resume_next_step'
RESUME_CHECKPOINT = 'results/step_04/candidate_checkpoint.pt'
RESUME_THROUGH_STEP = 5
```

运行 `train_nfem_ep.py`，Step 5 使用 `STEP_BUDGETS[5]` 的预算，前四步保留。Step 5 累计沉降为 **1.75 mm**，不是 2 mm。

给已保存的 Step 5 追加 L-BFGS 迭代，则改为：

```python
RUN_MODE = 'resume_same_step'
RESUME_CHECKPOINT = 'results/step_05/candidate_checkpoint.pt'
RESUME_LBFGS_TOTAL = 150000  # 累计上限：已有 10 万，就最多追加 5 万
```

同一步续训保留优化器和步初塑性历史。若重算了 Step 3，后续 Step 4、5 也需从新的前一步重新计算，保持加载历史一致。

## 4. 保存内容与比较口径

加载分为 5 个阶段，阶段末的累计沉降依次为 0.15、0.25、0.65、1.10 和 1.75 mm。FEM-NN 每个阶段用一个加载增量直接求解到目标沉降，整个过程共 5 个增量。Abaqus 在相同的 5 个阶段内自动调整步长，每个阶段实际完成 13 个收敛增量，共 65 个增量。`step_01` 至 `step_05` 的场对比取自两种方法达到相同沉降的阶段末。[Abaqus 反力曲线](abaqus/load_settlement.csv)还包含阶段内的中间输出。

以这组 Abaqus 结果为参照，采用 30 个输入特征的 FEM-NN 仅用 5 个加载增量，五个阶段末的节点 von Mises 应力相对 L2 误差为 1.04% 至 2.80%，加载区总反力的相对误差最大为 0.61%。[各阶段误差](results/metrics.csv)

另一次 Abaqus 对照计算固定每阶段只走一个增量。前三个阶段均收敛，第 4 阶段从 0.65 mm 一步压至 1.10 mm 时未能收敛。仓库中的五个阶段末参考场和反力曲线均来自上述 65 增量计算。

GitHub 版本提供了五步[已提取的 Abaqus 参考场和荷载-沉降数据](abaqus/)及[FEM-NN 场结果](results/)，可直接重画五步对照图。原始 `block3d_1p75.odb`（约 152 MB）未上传。如需查看完整 Abaqus 分析历史，可用随附的[输入文件](data/block3d_1p75.inp)在 Abaqus 中重新求解。

每步保存原始场 NPZ、续算检查点、训练日志，以及两张 PNG：`result_comparison.png`（FEM/NN 对照，共用色标）和 `absolute_error.png`（FEM/绝对误差）。`summary.csv` 记录训练状态，`metrics.csv` 保存五项 L2、两侧反力及反力误差。

- **训练用完整模型，云图取 1/4 切开看。**
- ABAQUS 应力、PEEQ 使用原始积分点数据，与 NN 按同样规则外推到节点并按初始单元体积平均；不用 CAE 的 75% 平均规则。应力分量恢复后再算 von Mises；位移直接用节点值。
- 负值只在显示时截零；绝对误差和 L2 使用未截零值。L2 在完整模型所有节点计算，不加体积权重：`||NN−FEM||₂ / ||FEM||₂`。
- 反力统计完整顶部加载区，压缩取正，单位 kN。五项 L2 列保存比值；`reaction_relative_error_percent` 保存绝对相对误差的百分数。

## 5. 3 个与 30 个输入特征

两组均采用 `representation='symmetric_fourier'`，共享折叠坐标和位移构造。3 特征组设 `frequencies=[]`。30 特征组设 `frequencies=[1, 2, 4, 6]`，在 3 个折叠坐标之外加入 3 个网格层坐标、12 个正弦项和 12 个余弦项。

30 特征组的五个加载步位于 `results/step_01` 至 `results/step_05`。3 特征组保存了[第 1 步](results/feature_comparison/step_01/)和[第 2 步](results/feature_comparison/step_02/)的场文件 `fields_3_features.npz` 和对应的两组对照图。复算这组对照时，在主脚本设置 `TRAIN_THROUGH_STEP=2` 和独立的 `OUTPUT_DIRECTORY`。

**30 特征组的五个加载步均在达到各自预设的迭代次数后停止。** 第 1 至第 5 步结束时，自由度上的相对平衡残差依次为 2.54%、1.30%、2.60%、1.35% 和 0.27%，均高于 0.1% 的收敛阈值。[各步训练记录](results/summary.csv)

块体采用理想弹塑性材料，$E=10$ GPa，$\nu=0.48$，初始屈服应力为 0.8487 MPa。

换电脑复制整个项目，依赖见 `requirements.txt`。`DEVICE = 'auto'` 自动选可用 GPU，否则用 CPU；控制台会显示设备。随机种子固定，但不同 GPU 结果允许略有差异。
