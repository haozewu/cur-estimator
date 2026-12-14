# Constrained Unseen Recovery Estimator (CUR-Estimator)

Towards reliable missing data imputation for commercial aero-engine degradation process

中文说明见 [README.zh-CN.md](README.zh-CN.md).

- Paper: *CUR-Estimator (CUR-E): Towards Reliable Missing Data Imputation for Aero-Engine Degradation Process*
- DOI: [10.1016/j.neucom.2025.130876](https://doi.org/10.1016/j.neucom.2025.130876)
- Repository: [github.com/haozewu/cur-estimator](https://github.com/haozewu/cur-estimator)
- PyPI: [pypi.org/project/cur-estimator](https://pypi.org/project/cur-estimator/)

## Installation and usage

Run `python -m pip install .` from the repository root to install 0.2.0 with Python 3.10 or later.

Pass a NumPy array of shape `(samples, steps, features)` with `np.nan` for missing values. Imputation preserves observed values.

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

- Each `fit` starts a new training run. The optional `seed` controls initialization and batch shuffling. Validation is optional. Use `fit_predict(train_X, test_X)` to train and impute in one call.
- Optional `train_timestamps`, `val_timestamps` and prediction `timestamps` must be finite and strictly increasing, with shape `(N, T)`, `(N, T, 1)` or `(N, T, D)`. The default is unit spacing.
- `alpha` is the interpolation weight during training, in `[0, 1]` with a default of `0.6`. Only gaps with observations on both sides receive guidance. At least one such gap is required for `alpha=1`.
- When upgrading from 0.1, omit the previous `alpha` to use the new default. You can load, use and re-save 0.1 models for prediction. Create a new `CurEImputer` for training with 0.2.0.

Run `python demo.py` or `python demo.py --csv data.csv --n-steps 48` to save results in `demo_outputs/`. The CSV accepts one row per time step and an optional `timestamp` column. The demo skips any incomplete final window.

## What's new in 0.2.0

CUR-Estimator 0.2.0 introduces multi-head attention across feature intervals, updates feature fusion and the PCHIP training objective, and improves training efficiency and model reuse.

## Citation

If you use this package in research or engineering work, please cite:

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

## License

This project is released under the Apache License 2.0.
