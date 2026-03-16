from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cur_e import CurEImputer, make_holdout_validation


def build_synthetic_data(
    n_samples: int,
    n_steps: int,
    n_features: int,
    missing_rate: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    time_axis = np.linspace(0.0, 4.0 * np.pi, n_steps, dtype=np.float32)

    series = []
    for sample_idx in range(n_samples):
        sample = []
        phase_bias = sample_idx * 0.05
        for feature_idx in range(n_features):
            signal = np.sin(time_axis + phase_bias + feature_idx * 0.4)
            trend = 0.03 * np.arange(n_steps, dtype=np.float32) * (feature_idx + 1)
            noise = rng.normal(0.0, 0.08, size=n_steps).astype(np.float32)
            sample.append(signal + trend + noise)
        series.append(np.stack(sample, axis=-1))

    X = np.stack(series, axis=0).astype(np.float32)
    missing = rng.random(X.shape) < missing_rate
    X_missing = X.copy()
    X_missing[missing] = np.nan
    timestamps = np.broadcast_to(
        np.arange(n_steps, dtype=np.float32)[None, :],
        (n_samples, n_steps),
    ).copy()
    return X, X_missing, timestamps


def load_csv_as_series(csv_path: Path, n_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    df = pd.read_csv(csv_path)
    timestamp_column = next((col for col in df.columns if str(col).lower() == "timestamp"), None)
    timestamps = None
    if timestamp_column is not None:
        timestamps = df[timestamp_column].to_numpy(dtype=np.float32)
        df = df.drop(columns=[timestamp_column])

    values = df.to_numpy(dtype=np.float32)
    if len(values) < n_steps:
        raise ValueError(f"CSV row count {len(values)} is smaller than n_steps={n_steps}.")
    if values.shape[1] == 0:
        raise ValueError("CSV must contain at least one feature column besides the optional timestamp column.")

    usable_rows = len(values) - (len(values) % n_steps)
    if usable_rows == 0:
        raise ValueError("CSV does not contain enough rows to form one sample.")
    if usable_rows != len(values):
        values = values[:usable_rows]
        if timestamps is not None:
            timestamps = timestamps[:usable_rows]

    X = values.reshape(-1, n_steps, values.shape[1]).astype(np.float32)
    timestamp_array = None
    if timestamps is not None:
        timestamp_array = timestamps.reshape(-1, n_steps).astype(np.float32)
    return X.copy(), X.copy(), timestamp_array


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a standalone Cur-E demo.")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV file. Rows will be reshaped into samples.")
    parser.add_argument("--n-steps", type=int, default=48, help="Sequence length.")
    parser.add_argument("--n-features", type=int, default=8, help="Feature count for synthetic mode.")
    parser.add_argument("--n-samples", type=int, default=32, help="Sample count for synthetic mode.")
    parser.add_argument("--missing-rate", type=float, default=0.1, help="Missing rate for synthetic mode.")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--hidden-size", type=int, default=64, help="ITIN hidden size.")
    parser.add_argument("--alpha", type=float, default=1.2, help="Cur-E interpolation regularization weight.")
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    output_dir = ROOT / "demo_outputs"
    output_dir.mkdir(exist_ok=True)

    if args.csv is None:
        X_full, X_missing, timestamps = build_synthetic_data(
            n_samples=args.n_samples,
            n_steps=args.n_steps,
            n_features=args.n_features,
            missing_rate=args.missing_rate,
            seed=args.seed,
        )
        data_source = "synthetic"
    else:
        csv_path = Path(args.csv).resolve()
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        X_full, X_missing, timestamps = load_csv_as_series(csv_path, n_steps=args.n_steps)
        data_source = str(csv_path)

    val = make_holdout_validation(
        X_missing,
        holdout_rate=0.1,
        random_state=args.seed,
        timestamps=timestamps,
    )

    model = CurEImputer(
        n_steps=X_missing.shape[1],
        n_features=X_missing.shape[2],
        rnn_hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        alpha=args.alpha,
    )

    print(f"Data source: {data_source}")
    print(f"Input shape: {X_missing.shape}")
    print("Training Cur-E...")
    model.fit(
        train_X=X_missing,
        train_timestamps=timestamps,
        val_X=val["X"],
        val_timestamps=val.get("timestamps"),
        val_X_ori=val["X_ori"],
        val_indicating_mask=val["indicating_mask"],
        verbose=True,
    )

    imputed = model.predict(X_missing, timestamps=timestamps)
    model_path = output_dir / "cur_e_demo_model.pt"
    imputed_path = output_dir / "imputed.npy"
    raw_path = output_dir / "input_with_nan.npy"
    full_path = output_dir / "input_full.npy"

    model.save(str(model_path))
    np.save(imputed_path, imputed)
    np.save(raw_path, X_missing)
    np.save(full_path, X_full)

    observed_mask = ~np.isnan(X_missing)
    filled_positions = ~observed_mask
    filled_count = int(filled_positions.sum())
    print("Finished.")
    print(f"Missing positions filled: {filled_count}")
    print(f"Best validation loss: {model.best_loss:.6f}")
    print(f"Saved model: {model_path}")
    print(f"Saved imputed result: {imputed_path}")
    print(f"Saved original input: {raw_path}")
    print(f"Saved intact reference: {full_path}")


if __name__ == "__main__":
    main()
