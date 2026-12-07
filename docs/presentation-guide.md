# 课堂 pre 展示指南

核验日期：2026-12-07。当前适合展示已经完成的仿真系统、验证方法与阶段结果；器件电磁精度研究仍作为后续工作。

## 1. 当前进度

| 层次 | 已完成的内容 | 展示时的范围 |
|---|---|---|
| Python 光路 | 复光场、单 MZI、Clements、SVD 方阵乘法、静态误差扫描 | 逐 MZI 传播，独立 NumPy 结果作参考 |
| 张量 | 同一光路沿指定通道轴处理多维输入 | 方阵线性变换；不是任意张量运算 |
| AI | Iris 与 MNIST、固定模型、理想/非理想对照 | 第一线性层光学化，PCA、偏置、ReLU、分类头仍在软件中 |
| INTERCONNECT | 单元/网格/SVD、4 路 I/Q、16 通道 H、单张 16 路时域闭环 | 电路级仿真；有原生工程和历史运行记录 |
| MODE/EME/FDTD | 网格、模式、边界、长度扫描及诊断记录 | 完整器件精度验收未通过，不能视作硬件测量 |

## 2. 展示前运行

在项目根目录激活自己的 Python 环境；依赖安装完成后，下列离线演示无需联网，也不需要 PyTorch 或 Lumerical。

```sh
python -m pip install -r requirements.txt
python check_presentation.py --output work/presentation-check.json
python demo_tensor.py
python demo_week05.py
python demo_week06.py
python lumerical/live_digit_ui.py --default-mode cached --out work/presentation-sessions
```

打开 <http://127.0.0.1:8765/>。在画板写一个数字，点击识别，展示输入、16 路输出对照和类别；再打开“查看已保存的仿真”。缓存模式必须保留“本次未启动求解器”标签。新 session 写入 `work/`，避免覆盖已保存的实验。

`check_presentation.py` 检查张量、Iris、20 张 MNIST 固定示例、缓存画板、历史 live 记录和 16 通道/240 MZI 拓扑。历史检查会重新计算 PCA 与数字线性输出，并核对图像、模型和 PCA；模型 JSON 只允许 Git 的 LF/CRLF 换行差异。**六项通过表示离线演示资产与计算可用，不表示重新训练了模型、重新测试了全量 MNIST 或启动了 Lumerical。**

2026-12-07 核验：六项离线检查通过；`python -m pytest -q` 为 **225 passed, 4 skipped**（未安装 PyTorch，跳过训练相关测试）。本次核验在 Mac 上完成；Windows 原生求解器没有重新运行。浏览器实测已验证画板缓存识别（数字/光路均预测 1）、历史记录回放、返回画板后状态恢复、仅数字模式及清空后旧结果撤下。

## 3. 建议的 8–10 分钟顺序

| 时长 | 内容 | 应展示的证据 |
|---|---|---|
| 1 分钟 | 任务：让光路完成向量、矩阵与张量通道轴运算，再验证 AI 第一层 | 项目要求与整体流程图 |
| 2 分钟 | `W=UΣV†`；`V† → Σ/s → U`；复光场、Clements、数字恢复比例 s | [统一标准](technical-standards.md)、16 通道拓扑 |
| 1 分钟 | 对 2×3×4 张量的 6 个四维向量复用同一光路 | `demo_tensor.py` 的形状、误差与被动性 |
| 2 分钟 | MNIST：数字 PCA → 光学第一层 → 数字分类头 | 测试集结果与非理想误差对照 |
| 2 分钟 | 手写数字交互与已保存的真实时域记录 | 缓存来源标记、16 路柱状图、历史耗时和 session |
| 1–2 分钟 | 局限与后续：器件精度验收、模型稳健性、可选校准 | 未完成项与下一步验证方法 |

光学传播的输入是复场 E=A exp(iφ)，输出也必须保留复场。光强 |E|² 用于功率检查；不能直接替代带符号的矩阵输出。电路被动衰减得到 Wx/s，软件乘回 s；时域单张输入还需要编码比例 g，通过相干 I/Q 恢复场的符号与相位。

## 4. 结果口径

| 结果 | 数值与来源 | 正确解释 |
|---|---|---|
| Python MNIST | 3 个模型的数字/理想光学平均准确率 92.41%；组合误差平均 91.25%（[第六阶段](../progress/06_mnist/README.md)） | 均使用完整 10,000 张官方测试集；不是现场手写识别率 |
| Lumerical MNIST | seed 20261109 数字与缓存 H 混合推理均为 91.99%（[第七阶段](../progress/07_lumerical/README.md)） | 先提取一次 H，再由 NumPy 完成全测试集推理；不是 10,000 次时域求解 |
| 单张 live | 两次历史运行约 97.1 / 124.4 秒（[第八阶段](../progress/08_live_digit/README.md)） | 实际搭建 16 通道、240 MZI 并进行 I/Q 读出；耗时是求解过程，不是光芯片推理延迟 |
| 张量 | 恢复输出相对误差约 7.01×10⁻¹⁶（[第九阶段](../progress/09_tensor/README.md)） | Python 理想模型的浮点一致性；不代表硬件精度 |

最新历史 session `5a8b4f9112` 的输入是程序生成的“1”，但数字和光路均预测 **0**。它证明两条计算路径的一致性，也展示了分类模型的局限；不能当作“识别正确”的例子。更早 session 的预测为 1/1。不要挑选单张成功样本来替代官方测试集统计，也不要把两次单张结果当成现场准确率。

## 5. 有 Lumerical 的 Windows 电脑

先确认相同仓库版本、冻结模型、可用 INTERCONNECT 许可证及 `lumapi` 路径，再在实际演示机器上提前跑一张图：

```powershell
python lumerical\live_digit_ui.py --default-mode live --out work\presentation-live
```

只有返回 `status=live_ok` 且 `live_interconnect_called=true` 才说明本次确实运行了求解器。现场应预留 2–3 分钟，并准备明确标注的历史回放；97–124 秒只是已有两次记录，其他机器可能更慢。安装与参数见 [Lumerical 指南](lumerical-guide.md)。

## 6. 后续工作与验收

- 器件精度：完成缺失的 FDE 网格档位、EME 第三个长度及实际网格/端口证据；满足预先规定的相位、被动性与完整性判据后，再把器件参数回灌电路。当前[汇总](../progress/07_lumerical/device_precision_20261118/summary.json)仍为 `complete=false`。
- 现场稳健性：固定输入预处理，收集独立手写样本，报告数字/光路一致率与真实分类准确率；先确认误差来自模型还是光路。
- 可选研究：在稳定基线上增加校准或噪声感知训练，用相同测试集和器件种子进行对照。现阶段没有实施，不列为已完成成果。

## 7. 最终检查表

- [ ] 组员使用同一提交，离线预检六项通过。
- [ ] 能解释复场与光强、Clements 与 SVD、s/g 恢复比例。
- [ ] 能演示张量、MNIST 和手写界面，并区分 cached、history、live。
- [ ] 每个准确率注明模型、数据集和计算方式。
- [ ] 讲清最新历史样本的误分类，不将“输出一致”等同于“类别正确”。
- [ ] 将未收敛器件精度、软件非线性和无硬件实测写入局限。
- [ ] 如使用 live，已在有许可证的演示机器上排练并保存新记录。
