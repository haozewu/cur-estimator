from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossFeatureIntervalDecay(nn.Module):
    def __init__(self, n_features: int, d_model: int = 16, attention_heads: int = 4) -> None:
        super().__init__()
        if d_model < 1 or attention_heads < 1 or d_model % attention_heads:
            raise ValueError("d_model must be a positive multiple of attention_heads.")
        self.attention_heads = attention_heads
        self.head_dim = d_model // attention_heads
        self.interval_embedding = nn.Sequential(
            nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.feature_embedding = nn.Parameter(torch.empty(n_features, d_model))
        self.query_layer = nn.Linear(d_model, d_model, bias=False)
        self.key_layer = nn.Linear(d_model, d_model, bias=False)
        self.value_layer = nn.Linear(d_model, d_model, bias=False)
        self.attention_output = nn.Linear(d_model, d_model, bias=False)
        self.context_norm = nn.LayerNorm(d_model)
        self.decay_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.feature_embedding, std=0.02)

    def forward(self, deltas: torch.Tensor) -> torch.Tensor:
        features = self.feature_embedding.size(0)
        intervals = deltas.reshape(-1, features, 1).log1p()
        tokens = self.interval_embedding(intervals) + self.feature_embedding

        def project(layer: nn.Linear) -> torch.Tensor:
            return layer(tokens).view(-1, features, self.attention_heads, self.head_dim).transpose(1, 2)

        context = F.scaled_dot_product_attention(
            project(self.query_layer), project(self.key_layer), project(self.value_layer)
        )
        context = context.transpose(1, 2).reshape_as(tokens)
        context = self.context_norm(tokens + self.attention_output(context))
        logits = self.decay_head(context).reshape_as(deltas)
        return torch.exp(-F.softplus(logits.clamp(-30, 30)))


class FeatureRegression(nn.Linear):
    def __init__(self, n_features: int) -> None:
        super().__init__(n_features, n_features)
        self.register_buffer("off_diagonal", 1 - torch.eye(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.off_diagonal, self.bias)


def reconstruction_loss(errors: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    counts = masks.sum(dim=(0, 2))
    per_step = (errors * masks).sum(dim=(0, 2)) / counts.clamp_min(1)
    return per_step.sum() / (3 * (counts > 0).sum().clamp_min(1))


class ITINBlock(nn.Module):
    def __init__(self, n_steps: int, n_features: int, rnn_hidden_size: int) -> None:
        super().__init__()
        self.n_steps = n_steps
        self.rnn_cell = nn.GRUCell(n_features * 2, rnn_hidden_size)
        self.temp_decay_x = CrossFeatureIntervalDecay(n_features)
        self.hist_reg = nn.Linear(rnn_hidden_size, n_features)
        self.feat_reg = FeatureRegression(n_features)
        self.combining_weight = nn.Linear(n_features * 2, n_features)

    def forward(self, values, masks, deltas, training):
        gamma = self.temp_decay_x(deltas)
        beta = torch.sigmoid(self.combining_weight(torch.cat((gamma, masks), dim=-1)))
        hidden = values.new_zeros(values.size(0), self.rnn_cell.hidden_size)
        filled, errors = [], []
        for t in range(self.n_steps):
            x, m = values[:, t], masks[:, t]
            observed = m.bool()
            history = self.hist_reg(hidden)
            features = self.feat_reg(torch.where(observed, x, history))
            estimate = beta[:, t] * features + (1 - beta[:, t]) * history
            if training:
                errors.append((history - x).abs() + (features - x).abs() + (estimate - x).abs())
            current = torch.where(observed, x, estimate)
            filled.append(current)
            hidden = self.rnn_cell(torch.cat((current, m), dim=-1), hidden)

        loss = reconstruction_loss(torch.stack(errors, dim=1), masks) if training else None
        return torch.stack(filled, dim=1), loss


class ITINCore(nn.Module):
    def __init__(self, n_steps: int, n_features: int, rnn_hidden_size: int) -> None:
        super().__init__()
        self.itin_f = ITINBlock(n_steps, n_features, rnn_hidden_size)
        self.itin_b = ITINBlock(n_steps, n_features, rnn_hidden_size)

    def forward(self, inputs: dict, training: bool = True) -> dict:
        x, m = inputs["X"], inputs["mask"]
        forward, loss_f = self.itin_f(x, m, inputs["deltas"], training)
        backward, loss_b = self.itin_b(x.flip(1), m.flip(1), inputs["back_deltas"], training)
        backward = backward.flip(1)
        results = {"imputed_data": torch.where(m.bool(), x, (forward + backward) / 2)}
        if training:
            consistency = (forward - backward).abs().mean() * 0.1
            results["consistency_loss"] = consistency
            results["loss"] = loss_f + loss_b + consistency
        return results
