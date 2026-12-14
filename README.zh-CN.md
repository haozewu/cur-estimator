# 约束型缺失数据恢复估计器（CUR-E）

面向商用航空发动机退化过程的可靠缺失数据插补方法研究

英文说明见 [README.md](README.md)。

- 论文：*CUR-Estimator (CUR-E): Towards Reliable Missing Data Imputation for Aero-Engine Degradation Process*
- DOI：[10.1016/j.neucom.2025.130876](https://doi.org/10.1016/j.neucom.2025.130876)
- 仓库地址：[github.com/haozewu/cur-estimator](https://github.com/haozewu/cur-estimator)
- PyPI 地址：[pypi.org/project/cur-estimator](https://pypi.org/project/cur-estimator/)

## 安装与使用

在仓库根目录运行 `python -m pip install .` 安装 0.2.0，需要 Python 3.10 或更高版本。

输入为形状 `(样本数, 时间步数, 特征数)` 的 NumPy 数组，用 `np.nan` 标记缺失值。填补结果保留已有观测值。

```python
import numpy as np
from cur_e import CurEImputer, make_holdout_validation

rng = np.random.default_rng(2024)
X = rng.normal(size=(40, 48, 8)).astype(np.float32)
X[rng.random(X.shape) < 0.1] = np.nan
val = make_holdout_validation(X[32:], random_state=2024)

model = CurEImputer(n_steps=48, n_features=8, epochs=5, alpha=0.6, seed=2024)
model.fit(
    train_X=X[:32],
    val_X=val["X"],
    val_X_ori=val["X_ori"],
    val_indicating_mask=val["indicating_mask"],
)
model.save("cur_e.pt")
loaded = CurEImputer.load("cur_e.pt", map_location="cpu")
imputed = loaded.predict(X)
```

- `fit` 每次重新训练，`seed` 控制参数初始化和批次打乱。可省略验证参数，也可以用 `fit_predict(train_X, test_X)` 完成训练和填补。
- `train_timestamps`、`val_timestamps` 和预测时的 `timestamps` 可选。时间戳应有限且严格递增，形状为 `(N, T)`、`(N, T, 1)` 或 `(N, T, D)`。省略时采用单位间隔。
- `alpha` 为训练时的插值约束权重，范围为 `[0, 1]`，默认 `0.6`。只有两侧均有观测值的缺失位置参与约束。`alpha=1` 时至少需要一个这样的位置。
- 从 0.1 升级时，可省略原配置中的 `alpha`。0.1 模型可直接加载、预测和另存，使用新版训练时请新建 `CurEImputer`。

运行 `python demo.py` 或 `python demo.py --csv data.csv --n-steps 48`，结果保存在 `demo_outputs/`。CSV 每行一个时间步，可包含 `timestamp` 列，末尾不足一个窗口的行会被忽略。

## 0.2.0 版本升级

CUR-Estimator 0.2.0 引入跨特征多头时间间隔注意力机制，升级特征融合策略与 PCHIP 软约束训练目标，并优化训练效率与模型复用能力。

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

## 许可证

本项目采用 Apache License 2.0 发布。
