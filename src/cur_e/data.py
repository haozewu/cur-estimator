from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


def validate_array_shape(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or 0 in X.shape:
        raise ValueError(f"Expected nonempty X of shape (samples, steps, features), got {X.shape}.")
    if np.isinf(X).any():
        raise ValueError("X must contain finite values or NaN for missing observations.")
    return X


def validate_timestamp_shape(timestamps: np.ndarray, X: np.ndarray, *, legacy=False) -> np.ndarray:
    times = np.asarray(timestamps)
    if times.ndim == 2:
        times = times[:, :, None]
    if times.shape not in (X.shape, (*X.shape[:2], 1)):
        raise ValueError("Expected timestamps of shape (samples, steps), (samples, steps, 1) or X.shape.")
    if legacy or not np.issubdtype(times.dtype, np.integer):
        times = times.astype(np.float32 if legacy else np.float64, copy=False)
    if not np.isfinite(times).all():
        raise ValueError("timestamps must be finite.")
    previous, current = times[:, :-1], times[:, 1:]
    if (current < previous).any() or (not legacy and (current == previous).any()):
        raise ValueError("timestamps must be strictly increasing along the time axis.")
    return np.broadcast_to(times, X.shape)


def time_axis(timestamps: np.ndarray, X: np.ndarray, *, legacy=False) -> np.ndarray:
    times = validate_timestamp_shape(timestamps, X, legacy=legacy)
    if np.issubdtype(times.dtype, np.integer):
        times = times.astype(np.uint64, copy=False)
        times = (times - times[:, :1]).astype(np.float64)
    return times


def parse_delta_np(missing_mask: np.ndarray, timestamps: np.ndarray | None = None) -> np.ndarray:
    deltas = np.zeros_like(missing_mask, dtype=np.float32)
    for t in range(1, missing_mask.shape[1]):
        gap = 1.0 if timestamps is None else np.abs(timestamps[:, t] - timestamps[:, t - 1])
        deltas[:, t] = gap + (1 - missing_mask[:, t - 1]) * deltas[:, t - 1]
    if not np.isfinite(deltas).all():
        raise ValueError("Time intervals exceed float32 range. Use larger time units.")
    return deltas


def make_holdout_validation(
    X: np.ndarray,
    holdout_rate: float = 0.1,
    random_state: int | None = None,
    timestamps: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    X = validate_array_shape(X)
    if not 0.0 <= holdout_rate < 1.0:
        raise ValueError("holdout_rate must be in [0, 1).")
    rng = np.random.default_rng(random_state)
    observed = ~np.isnan(X)
    holdout = (rng.random(X.shape) < holdout_rate) & observed
    if holdout_rate > 0 and observed.any() and not holdout.any():
        holdout.flat[rng.choice(np.flatnonzero(observed))] = True

    X_masked = X.copy()
    X_masked[holdout] = np.nan
    result = {"X": X_masked, "X_ori": X.copy(), "indicating_mask": holdout.astype(np.float32)}
    if timestamps is not None:
        result["timestamps"] = validate_timestamp_shape(timestamps, X).copy()
    return result


def validation_targets(X, X_ori, indicating_mask):
    target = validate_array_shape(X_ori)
    mask = np.asarray(indicating_mask)
    if target.shape != X.shape or mask.shape != X.shape:
        raise ValueError("val_X, val_X_ori and val_indicating_mask must have identical shapes.")
    if not np.isin(mask, (0, 1)).all() or not mask.any():
        raise ValueError("val_indicating_mask must be binary with at least one validation position.")
    selected = mask.astype(bool)
    if not np.isnan(X[selected]).all() or not np.isfinite(target[selected]).all():
        raise ValueError("Validation positions must be hidden in val_X and finite in val_X_ori.")
    return np.where(selected, target, 0), selected


class CurEDataset(Dataset):
    def __init__(self, X, timestamps=None, targets=None, *, legacy=False):
        times = None if timestamps is None else time_axis(timestamps, X, legacy=legacy)
        mask = (~np.isnan(X)).astype(np.float32)
        reversed_times = None if times is None else times[:, ::-1]
        self.tensors = {
            "X": torch.from_numpy(np.nan_to_num(X, nan=0.0)),
            "mask": torch.from_numpy(mask),
            "deltas": torch.from_numpy(parse_delta_np(mask, times)),
            "back_deltas": torch.from_numpy(parse_delta_np(mask[:, ::-1], reversed_times)),
        }
        if targets is not None:
            target, selected = targets
            self.tensors["target"] = torch.from_numpy(target)
            self.tensors["selected"] = torch.from_numpy(selected)

    def __len__(self) -> int:
        return len(self.tensors["X"])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {key: value[idx] for key, value in self.tensors.items()}
