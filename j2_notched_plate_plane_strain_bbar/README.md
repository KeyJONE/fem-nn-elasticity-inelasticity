# 平面应变缺口板的 J2 弹塑性 FEM-NN

本算例对应理论稿 `NN_FEM_Plasticity.pdf`（未收录于本仓库）第 4.2 节的 B-bar 计算。几何与循环加载取自 Borja 教材，泊松比从原例的 0.45 改为 0.20。材料采用线性各向同性硬化，$E=200$ GPa，初始屈服应力为 300 MPa。代码中的单轴硬化模量约为 22.22222 GPa，对应论文表 2 的广义硬化模量 $H=400/27$ GPa。

## 运行

在本目录使用已安装 PyTorch、NumPy、SciPy 和 Matplotlib 的 Python 环境运行以下命令，可重新生成主目录里的三步结果。

```powershell
python Main_DeepFEM_Plasticity.py --no-show
```

主程序读取 [Hole.inp](data/Hole.inp)。网格用一层厚度方向的 Hex8 单元实现平面应变，网络输入为 $(x,y)$，输出为 $(u,v)$。二维 B-bar 修正取面内应变迹 $\varepsilon_{xx}+\varepsilon_{yy}$ 的单元体积平均值，将它与高斯点处面内应变迹之差各分一半加到两个面内正应变分量上。总应变 $\varepsilon_{zz}=0$，材料仍按三维 J2 本构更新。[二维 B-bar 修正说明](https://mp.weixin.qq.com/s/7Tn-LuvGMfGxOUnXCqdwWQ)

三步依次把总规定位移从 0 加到 10 mm、卸回 0，再反向加到 −10 mm，各步继承上一步的网络和塑性状态。每步运行 5,000 次 Adam，再用 L-BFGS 精调，最多 5,000 次迭代、1,250 次函数评估。

程序自动选择可用的 CUDA 设备，否则使用 CPU。`--no-show` 关闭交互绘图窗口。主目录存有同一次运行的三个加载步（RTX 4060 Laptop GPU，PyTorch 2.6.0+cu124）。[场数据](save%20data/)中的每个 NPZ 保存该步的节点位移、积分点应力和塑性应变等原始数值，MAT 单独导出 $z=0$ 面的位移供 MATLAB 使用。[网络权重](save%20model/)与[图片](figures/)按加载步对应。独立试算时可用 `--output-dir` 指定其他输出目录。
