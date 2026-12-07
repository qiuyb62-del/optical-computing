# 第九阶段：沿指定通道轴的张量计算

日期：2026-12-07。状态：Python 理想与固定非理想光路的接口和验证完成。

## 运算定义

给定复数方阵 W（4×4）与复数张量 X（2×3×4），计算：

```text
Y[a,b,i] = sum_j W[i,j] * X[a,b,j]
```

沿末轴取出 6 个四维向量，共用一次编译得到的 4 通道 SVD 电路。每个向量依次经过 V† 的 Clements 网格、幅度衰减器、U 的 Clements 网格，共 12 个 MZI。其他维度只是批次维度；这个 Python 批处理接口不等于硬件同时支持 6 组输入。

## 接口

```python
import numpy as np
from src.svd_matmul import compile_svd
from src.batch_optics import propagate_tensor

rng = np.random.default_rng(9)
W = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
X = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
circuit = compile_svd(W)
Y = propagate_tensor(X, circuit, axis=-1)
reference = np.einsum("ij,abj->abi", W, X)
np.testing.assert_allclose(Y, reference, rtol=1e-10, atol=1e-12)
```

`axis` 指定光场通道轴，长度必须等于电路通道数，其余维度顺序不变。接口接受向量或多维张量，统一使用 complex128，拒绝空数组、非有限值和无效轴。输入不会被修改。

默认恢复数字比例 s=max(1,σmax)，输出为对应的 Wx；`restore_scale=False` 返回被动光场 Wx/s。同一接口支持 `NonidealCircuit`，所有向量共享一次实现的静态器件误差，不会每次传播重新抽样。

## 验证和结果

运行 `python demo_tensor.py`。示例用 seed 9，可复现；当前 [results.json](results.json) 记录：

| 检查 | 结果 |
|---|---|
| 输入 / 权重 / 输出形状 | 2×3×4 / 4×4 / 2×3×4 |
| 共用同一电路的向量数 | 6 |
| MZI 数 | 12 |
| 恢复输出相对误差 | 约 7.01×10⁻¹⁶ |
| 原始光场相对误差 | 约 7.08×10⁻¹⁶ |
| 被动性 | 每个向量的原始输出功率不超过输入，通过 |

光路端使用既有逐 MZI 传播，参考端独立使用 `einsum`。单元测试覆盖不同通道轴、输入不变、固定非理想器件、恢复比例、零矩阵与非法输入。误差属于 Python 理想模型的浮点一致性，平台末位可能不同。

## 范围

本阶段实现的是**张量沿一个通道轴的方阵线性变换**，适用于批量向量和特征张量。不包含任意多轴张量收缩、长方形权重、光学卷积或新的 Lumerical 张量运行；既有 16 通道电路与 AI 记录保持原有范围。
