import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from cur_e import CurEImputer, make_holdout_validation
from cur_e.data import CurEDataset
from cur_e.interpolation import interpolate_batch
from cur_e.legacy import LegacyITINCore
from cur_e.modules import CrossFeatureIntervalDecay, FeatureRegression, ITINBlock, reconstruction_loss


def example():
    X = np.random.default_rng(8).normal(size=(5, 6, 3)).astype(np.float32)
    X[:, 1:3, 1] = np.nan
    X[0, 4] = np.nan
    X[1, :, 2] = np.nan
    X[2, 0, 0] = np.nan
    return X


def imputer(**kwargs):
    config = dict(n_steps=6, n_features=3, epochs=2, batch_size=2, rnn_hidden_size=7,
                  seed=17, device="cpu")
    return CurEImputer(**(config | kwargs))


class CoreTests(unittest.TestCase):
    def test_attention_across_features(self):
        layer = CrossFeatureIntervalDecay(3)
        d = torch.tensor([[[0., 1., 10.], [1., 3., 2.]]])
        tokens = layer.interval_embedding(d.log1p().unsqueeze(-1)) + layer.feature_embedding
        q, k, v = [
            projection(tokens).reshape(2, 3, 4, 4).transpose(1, 2)
            for projection in (layer.query_layer, layer.key_layer, layer.value_layer)
        ]
        weights = torch.softmax((q @ k.transpose(-1, -2)) / 2, dim=-1)
        mix = (weights @ v).transpose(1, 2).reshape_as(tokens)
        expected = torch.sigmoid(-layer.decay_head(layer.context_norm(tokens + layer.attention_output(mix))))
        torch.testing.assert_close(layer(d), expected.squeeze(-1))
        torch.testing.assert_close(layer(d)[:, 1], layer(d[:, 1]))

    def test_no_self_regression(self):
        layer = FeatureRegression(3)
        x = torch.randn(2, 3, requires_grad=True)
        for i in range(3):
            grad = torch.autograd.grad(layer(x)[:, i].sum(), x)[0]
            torch.testing.assert_close(grad[:, i], torch.zeros(2))
        layer(x).sum().backward()
        torch.testing.assert_close(layer.weight.grad.diag(), torch.zeros(3))

    def test_gate_and_reconstruction(self):
        block = ITINBlock(1, 2, 3)
        with torch.no_grad():
            block.hist_reg.bias.fill_(2)
            block.feat_reg.weight.zero_()
            block.feat_reg.bias.fill_(6)
            block.combining_weight.weight.zero_()
            block.combining_weight.bias.fill_(np.log(3))
        x = torch.tensor([[[1., 0.]]])
        m = torch.tensor([[[1., 0.]]])
        y, loss = block(x, m, torch.zeros_like(x), True)
        torch.testing.assert_close(y, torch.tensor([[[1., 5.]]]))
        self.assertAlmostEqual(loss.item(), (1 + 5 + 4) / 3, places=6)

    def test_reconstruction_skips_empty_steps(self):
        mask = torch.tensor([[[1., 0.], [0., 0.], [1., 1.]]])
        error = torch.tensor([[[3., 55.], [7., 7.], [3., 9.]]])
        self.assertEqual(reconstruction_loss(error, mask).item(), 1.5)
        self.assertEqual(reconstruction_loss(error, mask * 0).item(), 0.)


class IntervalTests(unittest.TestCase):
    def test_interval_precision_and_reverse(self):
        X = np.array([[[1.], [np.nan], [np.nan], [3.], [4.]]], dtype=np.float32)
        for start in (1.7e9, 1700000000000000000):
            timestamps = np.array([[0, 1, 4, 7, 9]]) + start
            data = CurEDataset(X, timestamps).tensors
            np.testing.assert_array_equal(data["deltas"].flatten(), [0, 1, 4, 7, 2])
            np.testing.assert_array_equal(data["back_deltas"].flatten(), [0, 2, 3, 6, 7])

    def test_absolute_timestamps_preserved_for_validation(self):
        X = example()
        axis = np.arange(6, dtype=np.int64) + 1700000000000000000
        timestamps = np.broadcast_to(axis, X.shape[:2])
        val = make_holdout_validation(X, timestamps=timestamps, random_state=8)
        np.testing.assert_array_equal(val["timestamps"][:, :, 0], timestamps)
        actual = interpolate_batch(X, timestamps)
        np.testing.assert_array_equal(actual, interpolate_batch(X))

    def test_interpolation_boundaries_and_timestamps(self):
        nan = np.nan
        X = np.array([[[nan, nan, nan, nan], [1, 2, nan, nan], [nan, nan, 5, nan],
                       [5, 10, nan, nan], [nan, 10, nan, nan], [nan, nan, nan, nan]]])
        t = np.array([[0, 1, 2, 5, 6, 8]], dtype=np.float64)
        y, valid = interpolate_batch(X, t, return_valid_mask=True)
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_array_equal(np.argwhere(valid), [[0, 2, 0], [0, 2, 1]])
        self.assertEqual(y[0, 2, 0], 2)
        self.assertAlmostEqual(y[0, 2, 1], 5.275, places=6)
        t = np.repeat(t[:, :, None], 4, axis=2)
        t[0, 2, 0] = 3
        self.assertEqual(interpolate_batch(X, t)[0, 2, 0], 3)

    def test_invalid_timestamps(self):
        X = example()
        for axis in ([0, 1, 2, 3, 4, 4], [0, 1, 2, 4, 3, 5], [0, 1, 2, 3, 4, np.inf]):
            t = np.tile(axis, (len(X), 1))
            with self.assertRaisesRegex(ValueError, "timestamps"):
                imputer().fit(X, t)
        with self.assertRaisesRegex(ValueError, "timestamps"):
            interpolate_batch(X, np.ones((5, 6, 2)))

    def test_validation_masks(self):
        X = example()
        val = make_holdout_validation(X, random_state=2)
        sel = val["indicating_mask"].astype(bool)
        self.assertTrue(np.isfinite(X[sel]).all())
        self.assertTrue(np.isnan(val["X"][sel]).all())
        np.testing.assert_array_equal(X, val["X_ori"])
        for target, mask in [(val["X"], sel), (X, sel * 0), (X, sel * 2), (X[:1], sel)]:
            with self.assertRaises(ValueError):
                imputer().fit(X, val_X=val["X"], val_X_ori=target, val_indicating_mask=mask)
        with self.assertRaisesRegex(ValueError, "hidden"):
            imputer().fit(X, val_X=X, val_X_ori=X, val_indicating_mask=sel)


class TrainingTests(unittest.TestCase):
    def test_objective_and_gradients(self):
        X = example()
        targets = interpolate_batch(X, return_valid_mask=True)
        batch = CurEDataset(X, targets=targets).tensors
        for alpha in (0., 0.6, 1.):
            m = imputer(alpha=alpha)
            out = m.model(batch)
            diff = out["imputed_data"] - batch["target"]
            expected = (1 - alpha) * out["loss"] + alpha * diff[batch["selected"]].abs().mean()
            loss = m._training_loss(batch)
            torch.testing.assert_close(loss, expected)
            loss.backward()
            for param in m.model.parameters():
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_precompute_once_and_refit(self):
        X = example()
        m = imputer()
        with patch("cur_e.model.interpolate_batch", wraps=interpolate_batch) as interpolation:
            first = m.fit_predict(X, X)
            self.assertEqual(interpolation.call_count, 1)
            imputer(alpha=0.).fit(X)
            self.assertEqual(interpolation.call_count, 1)
        loss = m.best_loss
        m.best_loss = -1
        np.testing.assert_array_equal(m.fit_predict(X, X), first)
        self.assertEqual(m.best_loss, loss)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first[np.isfinite(X)], X[np.isfinite(X)])

    def test_global_validation_mse_and_early_stopping(self):
        X = example()
        val = X.copy()
        selected = np.zeros_like(X, dtype=bool)
        selected[0, 0, 0] = True
        selected[-1, :, 0] = True
        val[selected] = np.nan
        m = imputer(epochs=1)
        m.fit(X, val_X=val, val_X_ori=X, val_indicating_mask=selected)
        errors = m.predict(val)[selected] - X[selected]
        self.assertAlmostEqual(m.best_loss, np.square(errors.astype(float)).mean(), places=7)
        first = m.predict(X)
        m = imputer(epochs=6, patience=2)
        with patch.object(m, "_validation_loss", side_effect=[0.1, 0.2, 0.3]) as metric:
            m.fit(X, val_X=val, val_X_ori=X, val_indicating_mask=selected)
            self.assertEqual(metric.call_count, 3)
        self.assertEqual(m.best_loss, 0.1)
        np.testing.assert_array_equal(m.predict(X), first)

    def test_sparse_and_empty_windows(self):
        X = np.full((3, 5, 1), np.nan)
        X[1, 1, 0] = 1 / 3
        X[2, 1:4:2, 0] = [0, 3]
        for alpha in (0., 0.6, 1.):
            m = imputer(n_steps=5, n_features=1, alpha=alpha, batch_size=1)
            y = m.fit_predict(X, X)
            self.assertTrue(np.isfinite(y).all())
            np.testing.assert_array_equal(y[np.isfinite(X)], X[np.isfinite(X)])
        with self.assertRaisesRegex(ValueError, "alpha=1"):
            m.fit(X[:2])
        with self.assertRaisesRegex(ValueError, "observation"):
            m.fit(X[:1])

    def test_input_validation(self):
        for alpha in (-0.1, 1.2, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "alpha"):
                imputer(alpha=alpha)
        m = imputer()
        for X in (example()[:, :4], example()[:, :, :1], example()[:0], np.full((1, 6, 3), np.inf)):
            with self.assertRaises(ValueError):
                m.fit(X)
        with self.assertRaisesRegex(RuntimeError, "fit"):
            m.predict(example())


class CheckpointTests(unittest.TestCase):
    def test_save_load(self):
        X = example()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            m = imputer().fit(X)
            m.save(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["config"]["device"] = "cuda:99"
            torch.save(payload, path)
            for device in (None, "cpu"):
                loaded = CurEImputer.load(path, map_location=device)
                self.assertEqual(loaded.device.type, "cpu")
                self.assertEqual(loaded.version, "0.2.0")
                self.assertEqual(loaded.best_loss, m.best_loss)
                np.testing.assert_array_equal(m.predict(X), loaded.predict(X))
            payload["version"] = "9.0"
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "version"):
                CurEImputer.load(path)

    def test_legacy_prediction_and_resave(self):
        model = LegacyITINCore(2, 3)
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.linspace(-0.3, 0.4, p.numel()).reshape_as(p))
        config = dict(n_steps=4, n_features=2, rnn_hidden_size=3, device="cpu", alpha=1.2)
        X = np.array([[[1, 2], [np.nan, 3], [5, np.nan], [np.nan, 1]]], dtype=np.float32)
        t = np.array([[0., 0.5, 1., 3.]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            torch.save({"config": config, "state_dict": model.state_dict()}, path)
            for _ in range(2):
                loaded = CurEImputer.load(path)
                self.assertEqual(loaded.version, "0.1.0")
                np.testing.assert_allclose(
                    loaded.predict(X, t)[np.isnan(X)], [-0.40696478, 0.8645518, -0.30985832], atol=1e-7
                )
                loaded.save(path)
            with self.assertRaisesRegex(RuntimeError, "0.2.0"):
                loaded.fit(X)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu_to_cpu(self):
        X = example()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            m = imputer(device="cuda", epochs=1).fit(X)
            m.save(path)
            loaded = CurEImputer.load(path, map_location="cpu")
            self.assertEqual(loaded.device.type, "cpu")
            np.testing.assert_allclose(m.predict(X), loaded.predict(X), atol=1e-6)
