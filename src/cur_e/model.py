from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import CurEDataset, validate_array_shape, validation_targets
from .interpolation import interpolate_batch
from .legacy import LegacyITINCore
from .metrics import masked_mae
from .modules import ITINCore


@dataclass
class CurEConfig:
    n_steps: int
    n_features: int
    rnn_hidden_size: int = 128
    batch_size: int = 32
    epochs: int = 30
    patience: int = 3
    learning_rate: float = 1e-3
    alpha: float = 0.6
    device: str | None = None
    seed: int | None = None

    def __post_init__(self):
        for name in ("n_steps", "n_features", "rnn_hidden_size", "batch_size", "epochs", "patience"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
            setattr(self, name, int(value))
        if self.seed is not None:
            if not isinstance(self.seed, Integral) or not 0 <= self.seed < 2**64:
                raise ValueError("seed must be an integer in [0, 2**64).")
            self.seed = int(self.seed)
        self.learning_rate = float(self.learning_rate)
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        self.alpha = float(self.alpha)
        if self.device is not None:
            self.device = str(self.device)


class CurEImputer:
    def __init__(
        self,
        n_steps: int,
        n_features: int,
        rnn_hidden_size: int = 128,
        batch_size: int = 32,
        epochs: int = 30,
        patience: int = 3,
        learning_rate: float = 1e-3,
        alpha: float = 0.6,
        device: str | None = None,
        seed: int | None = None,
    ) -> None:
        config = CurEConfig(
            n_steps=n_steps,
            n_features=n_features,
            rnn_hidden_size=rnn_hidden_size,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            learning_rate=learning_rate,
            alpha=alpha,
            device=device,
            seed=seed,
        )
        self._initialize(config, "0.2.0")

    def _initialize(self, config: CurEConfig, version: str) -> None:
        if version == "0.2.0" and not 0 <= config.alpha <= 1:
            raise ValueError("Use alpha in [0, 1] for CUR-Estimator 0.2.0, or omit it for 0.6.")
        self.config = config
        self.version = version
        self.device = torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = self._new_model()
        self.best_state_dict = None
        self.best_loss = float("inf")

    def _new_model(self):
        c = self.config
        if self.version == "0.1.0":
            return LegacyITINCore(c.n_features, c.rnn_hidden_size).to(self.device)
        with torch.random.fork_rng(devices=[], enabled=c.seed is not None):
            if c.seed is not None:
                torch.random.default_generator.manual_seed(c.seed)
            return ITINCore(c.n_steps, c.n_features, c.rnn_hidden_size).to(self.device)

    def _validate_X(self, X):
        X = validate_array_shape(X)
        expected = (self.config.n_steps, self.config.n_features)
        if X.shape[1:] != expected:
            raise ValueError(f"Expected (steps, features) = {expected}, got {X.shape[1:]}.")
        return X

    def _loader(self, dataset, shuffle=False):
        generator = None
        if self.config.seed is not None:
            generator = torch.Generator().manual_seed(self.config.seed)
        return DataLoader(
            dataset, batch_size=self.config.batch_size, shuffle=shuffle, generator=generator
        )

    def _training_loader(self, X, timestamps):
        X = self._validate_X(X)
        use = np.isfinite(X).any(axis=(1, 2))
        if not use.any():
            raise ValueError("Training requires at least one observation.")
        targets = None
        if self.config.alpha > 0:
            targets = interpolate_batch(X, timestamps, return_valid_mask=True)
            if self.config.alpha == 1:
                use = targets[1].any(axis=(1, 2))
                if not use.any():
                    raise ValueError("alpha=1 requires at least one missing value between observations.")
        dataset = CurEDataset(X, timestamps, targets)
        return self._loader(Subset(dataset, np.flatnonzero(use).tolist()), shuffle=True)

    def _to_device(self, batch):
        return {key: value.to(self.device) for key, value in batch.items()}

    def _training_loss(self, inputs):
        alpha = self.config.alpha
        results = self.model(inputs, training=alpha < 1)
        if alpha == 0:
            return results["loss"]
        guidance = masked_mae(results["imputed_data"], inputs["target"], inputs["selected"])
        if alpha == 1:
            return guidance
        return (1 - alpha) * results["loss"] + alpha * guidance

    @torch.no_grad()
    def _validation_loss(self, loader):
        self.model.eval()
        error_sum = 0.0
        count = 0
        for batch in loader:
            inputs = self._to_device(batch)
            prediction = self.model(inputs, training=False)["imputed_data"]
            selected = inputs["selected"]
            errors = prediction[selected] - inputs["target"][selected]
            error_sum += errors.double().square().sum().item()
            count += errors.numel()
        return error_sum / count

    def fit(
        self,
        train_X: np.ndarray,
        train_timestamps: np.ndarray | None = None,
        val_X: np.ndarray | None = None,
        val_timestamps: np.ndarray | None = None,
        val_X_ori: np.ndarray | None = None,
        val_indicating_mask: np.ndarray | None = None,
        verbose: bool = False,
    ) -> "CurEImputer":
        if self.version == "0.1.0":
            raise RuntimeError("For 0.2.0 training, create a new CurEImputer. Loaded 0.1 models support prediction.")
        train_loader = self._training_loader(train_X, train_timestamps)
        val_loader = None
        if any(v is not None for v in (val_X, val_timestamps, val_X_ori, val_indicating_mask)):
            if val_X is None or val_X_ori is None or val_indicating_mask is None:
                raise ValueError("Validation requires val_X, val_X_ori and val_indicating_mask.")
            val_X = self._validate_X(val_X)
            targets = validation_targets(val_X, val_X_ori, val_indicating_mask)
            val_loader = self._loader(CurEDataset(val_X, val_timestamps, targets))

        if self.best_state_dict is not None:
            self._initialize(self.config, self.version)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        remaining_patience = self.config.patience
        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            total = 0.0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = self._training_loss(self._to_device(batch))
                value = loss.item()
                if not np.isfinite(value):
                    raise FloatingPointError("Non-finite training loss. Check the scale of the inputs.")
                loss.backward()
                optimizer.step()
                total += value * len(batch["X"])

            train_loss = total / len(train_loader.dataset)
            monitor_loss = train_loss
            if val_loader is not None:
                monitor_loss = self._validation_loss(val_loader)
                if not np.isfinite(monitor_loss):
                    raise FloatingPointError("Non-finite validation loss.")
            if verbose:
                suffix = "" if val_loader is None else f" | val_loss={monitor_loss:.6f}"
                print(f"Epoch {epoch:03d} | train_loss={train_loss:.6f}{suffix}")

            if monitor_loss < self.best_loss:
                self.best_loss = monitor_loss
                self.best_state_dict = {
                    key: value.detach().to("cpu", copy=True)
                    for key, value in self.model.state_dict().items()
                }
                remaining_patience = self.config.patience
            else:
                remaining_patience -= 1
                if remaining_patience == 0:
                    break

        self.model.load_state_dict(self.best_state_dict)
        self.model.eval()
        return self

    @torch.no_grad()
    def predict(self, X: np.ndarray, timestamps: np.ndarray | None = None) -> np.ndarray:
        if self.best_state_dict is None:
            raise RuntimeError("Call fit or load before predict.")
        values = self._validate_X(X)
        dataset = CurEDataset(values, timestamps, legacy=self.version == "0.1.0")
        self.model.eval()
        outputs = []
        for batch in self._loader(dataset):
            results = self.model(self._to_device(batch), training=False)
            outputs.append(results["imputed_data"].cpu().numpy())
        imputed = np.concatenate(outputs, axis=0)
        if not np.isfinite(imputed).all():
            raise FloatingPointError("Non-finite imputation. Check the scale of the inputs.")
        original = np.asarray(X)
        if original.dtype.kind == "f" and original.itemsize > values.itemsize:
            return np.where(np.isnan(values), imputed, original)
        return imputed

    def fit_predict(
        self,
        train_X: np.ndarray,
        test_X: np.ndarray,
        train_timestamps: np.ndarray | None = None,
        test_timestamps: np.ndarray | None = None,
        val_X: np.ndarray | None = None,
        val_timestamps: np.ndarray | None = None,
        val_X_ori: np.ndarray | None = None,
        val_indicating_mask: np.ndarray | None = None,
        verbose: bool = False,
    ) -> np.ndarray:
        self.fit(
            train_X=train_X,
            train_timestamps=train_timestamps,
            val_X=val_X,
            val_timestamps=val_timestamps,
            val_X_ori=val_X_ori,
            val_indicating_mask=val_indicating_mask,
            verbose=verbose,
        )
        return self.predict(test_X, timestamps=test_timestamps)

    def save(self, path: str) -> None:
        if self.best_state_dict is None:
            raise RuntimeError("Call fit or load before save.")
        torch.save(
            {
                "version": self.version,
                "config": asdict(self.config),
                "state_dict": self.model.state_dict(),
                "best_loss": self.best_loss,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, map_location: str | None = None) -> "CurEImputer":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        version = payload.get("version", "0.1.0")
        if version not in ("0.1.0", "0.2.0"):
            raise ValueError(f"Unsupported CUR-Estimator checkpoint version {version}.")
        config = CurEConfig(**payload["config"])
        if map_location is not None:
            config.device = str(map_location)
        elif config.device is not None:
            device = torch.device(config.device)
            if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
                config.device = "cpu"
        model = cls.__new__(cls)
        model._initialize(config, version)
        model.best_state_dict = payload["state_dict"]
        model.model.load_state_dict(model.best_state_dict)
        model.model.eval()
        model.best_loss = payload.get("best_loss", float("inf"))
        return model
