# 约束型缺失数据恢复估计器（CUR-E）

面向商用航空发动机退化过程的可靠缺失数据插补方法研究

英文说明见 [README.md](README.md)。

论文：*CUR-Estimator (CUR-E): Towards Reliable Missing Data Imputation for Aero-Engine Degradation Process*  
DOI：[10.1016/j.neucom.2025.130876](https://doi.org/10.1016/j.neucom.2025.130876)  
仓库地址：[github.com/haozewu/cur-estimator](https://github.com/haozewu/cur-estimator)  
PyPI 地址：[pypi.org/project/cur-estimator](https://pypi.org/project/cur-estimator/)

`cur-estimator` 是一个 Python 时序缺失值插补包，从原始实验代码中整理提炼而来。这个仓库提供的是当前代码路径下可发布、可复用的精简版本，而不是对原始研究系统全部细节的完整逐项复现。

当前实现的 Cur-E 流程包括：

- 双向循环插补核心
- 训练阶段基于 PCHIP 的插值正则
- 基于 NumPy 的训练与推理接口
- 可直接运行的独立 `demo.py` 示例入口

## 引用

如果你在研究或工程工作中使用了这个包，请引用：

```bibtex
@article{wu2025cur,
  title   = {CUR-Estimator (CUR-E): Towards Reliable Missing Data Imputation for Aero-Engine Degradation Process},
  author  = {Wu, Haoze and Zhong, Shisheng and Zhao, Minghang and Fu, Xuyun and Zhang, Yongjian and Fu, Song},
  journal = {Neurocomputing},
  volume  = {649},
  pages   = {130876},
  year    = {2025},
  doi     = {10.1016/j.neucom.2025.130876},
  url     = {https://doi.org/10.1016/j.neucom.2025.130876}
}
```

## 安装

安装已发布包：

```bash
pip install cur-estimator
```

本地开发安装：

```bash
pip install .
```

本地打包：

```bash
python -m build
```

## 快速开始

```python
import numpy as np
from cur_e import CurEImputer, make_holdout_validation

rng = np.random.default_rng(2024)
X = rng.normal(size=(32, 48, 8)).astype(np.float32)

mask = rng.random(X.shape) < 0.1
X_missing = X.copy()
X_missing[mask] = np.nan

val = make_holdout_validation(X_missing, holdout_rate=0.1, random_state=2024)

model = CurEImputer(
    n_steps=48,
    n_features=8,
    rnn_hidden_size=128,
    epochs=5,
    alpha=1.2,
)

model.fit(
    train_X=X_missing,
    train_timestamps=None,  # 可选：绝对时间戳 s，形状可为 (num_samples, seq_len) 或 (num_samples, seq_len, 1/feature_dim)
    val_X=val["X"],
    val_X_ori=val["X_ori"],
    val_indicating_mask=val["indicating_mask"],
    verbose=True,
)

imputed = model.predict(X_missing)
print(imputed.shape)
```

## CLI / Demo

直接运行自带示例：

```bash
python demo.py
```

使用 CSV 输入运行示例：

```bash
python demo.py --csv your_data.csv --n-steps 48
```

示例运行后会在 `demo_outputs/` 下输出：

- `cur_e_demo_model.pt`
- `imputed.npy`
- `input_with_nan.npy`
- `input_full.npy`

## 输入数据格式

核心 API 期望输入为形状 `(num_samples, seq_len, feature_dim)` 的 NumPy 数组。

- `train_X`、`val_X`、`test_X` 必须是三维数组
- 缺失值必须使用 `np.nan` 表示
- `val_X_ori` 必须包含完整的验证目标
- `val_indicating_mask` 中，被人工遮盖用于验证的位置应为 `1`，其余位置为 `0`
- `train_timestamps`、`val_timestamps`、`test_timestamps` 为可选输入；如果提供，表示论文中的绝对时间戳 `s`
- 模型内部会基于相邻时间戳差值派生 `delta`，用于时间衰减建模
- 如果未提供时间戳，默认使用等间隔时间轴 `0, 1, 2, ...`

最小示例：

```python
import numpy as np

X = np.array(
    [
        [
            [1.0, 2.0],
            [np.nan, 2.1],
            [1.2, np.nan],
        ],
        [
            [0.8, 1.5],
            [0.9, np.nan],
            [1.0, 1.7],
        ],
    ],
    dtype=np.float32,
)
```

这个例子里：

- `num_samples = 2`
- `seq_len = 3`
- `feature_dim = 2`

## CSV 示例输入格式

执行 `python demo.py --csv your_data.csv --n-steps 48` 时，CSV 会被解释为一张连续时间表：

- 每一行表示一个时间步
- 每一列表示一个特征
- 如果存在名为 `timestamp` 的列，会优先将其作为每个时间步的绝对时间戳使用，而不会把它当作特征列
- 总行数必须不少于 `n_steps`
- 数据会被重排为形状 `(n_steps, feature_dim)` 的多个样本
- 如果总行数不能被 `n_steps` 整除，末尾不足一个样本的行会被丢弃

训练阶段的 PCHIP 约束也会沿传入的 `timestamp` 时间轴执行，而不是默认按等间隔索引插值。

例如，一个有 `480` 行、`8` 列的 CSV，配合 `--n-steps 48`，会被转换为：

- `num_samples = 10`
- `seq_len = 48`
- `feature_dim = 8`

## 配置说明

```python
from cur_e import CurEImputer

model = CurEImputer(
    n_steps=48,
    n_features=8,
    rnn_hidden_size=128,
    batch_size=16,
    epochs=30,
    patience=3,
    learning_rate=1e-3,
    alpha=1.2,
)
```

- `n_steps` 表示每个样本的序列长度
- `n_features` 表示每个时间步的特征维度
- `rnn_hidden_size` 控制循环网络隐状态维度
- `batch_size` 控制训练和推理批大小
- `epochs` 与 `patience` 控制训练停止行为
- `alpha` 控制 Cur-E 插值正则项的强度

## 说明

这个仓库是 `cur-estimator` 包的源码分发仓库，面向研究复现、工程使用和二次开发。当前实现是从更大的实验代码库中提炼出来的包版本，并不等同于完整的原始研究环境。

这个打包后的仓库应理解为：

- 一个面向发布和复用的提炼版本
- 并不宣称完整复现论文系统中的全部细节

由于代码在打包过程中做了提炼和简化，相比更完整的实验系统，可能存在一些工程化改动。如果你需要面向特定数据集的预处理或实验编排能力，需要在这个包之上自行补充。

## 许可证

本项目采用 Apache License 2.0 发布。
