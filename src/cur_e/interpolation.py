from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .data import time_axis, validate_array_shape


def _interpolate_series(values: np.ndarray, timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    output = np.nan_to_num(values, nan=0.0)
    visible = np.isfinite(values)
    valid = np.zeros(values.shape, dtype=bool)
    if visible.all() or visible.sum() < 2:
        return output, valid
    times = timestamps[visible]
    valid = ~visible & (timestamps > times[0]) & (timestamps < times[-1])
    if valid.any():
        if times.size == 2:
            output[valid] = np.interp(timestamps[valid], times, values[visible])
        else:
            curve = PchipInterpolator(times, values[visible], extrapolate=False)
            output[valid] = curve(timestamps[valid])
    return output, valid


def interpolate_batch(
    X_with_nan: np.ndarray,
    timestamps: np.ndarray | None = None,
    return_valid_mask: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    X = validate_array_shape(X_with_nan)
    if timestamps is None:
        timestamps = np.broadcast_to(np.arange(X.shape[1], dtype=np.float64)[:, None], X.shape)
    else:
        timestamps = time_axis(timestamps, X)

    interpolated = np.empty_like(X)
    valid = np.empty(X.shape, dtype=bool)
    for sample in range(X.shape[0]):
        for feature in range(X.shape[2]):
            key = (sample, slice(None), feature)
            interpolated[key], valid[key] = _interpolate_series(X[key], timestamps[key])
    if return_valid_mask:
        return interpolated, valid
    return interpolated
