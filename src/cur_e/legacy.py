from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _TemporalDecay(nn.Module):
    def __init__(self, features: int, outputs: int, attention: bool = False) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.empty(outputs, features))
        self.b = nn.Parameter(torch.empty(outputs))
        self.attention = attention
        if attention:
            self.register_buffer("m", torch.eye(features))
            self.query = nn.Linear(1, features)
            self.key = nn.Linear(1, features)
            self.value = nn.Linear(1, features)
            self.attn_out = nn.Linear(features, 1)
            self.attn_projection = nn.Linear(features, features)

    def forward(self, d):
        if not self.attention:
            return torch.exp(-F.relu(F.linear(d, self.W, self.b)))
        tokens = d.unsqueeze(-1)
        scores = self.query(tokens) @ self.key(tokens).transpose(-1, -2)
        weights = torch.softmax(scores / math.sqrt(d.size(-1)), dim=-1)
        attended = self.attn_out(weights @ self.value(tokens)).squeeze(-1)
        gamma = F.relu(F.linear(d, self.W * self.m, self.b))
        return torch.exp(-(gamma + F.relu(self.attn_projection(attended))))


class _LegacyBlock(nn.Module):
    def __init__(self, features: int, hidden: int) -> None:
        super().__init__()
        self.rnn_cell = nn.GRUCell(features * 2, hidden)
        self.temp_decay_h = _TemporalDecay(features, hidden)
        self.temp_decay_x = _TemporalDecay(features, features, attention=True)
        self.hist_reg = nn.Linear(hidden, features)
        self.input_reg = nn.Linear(features, features)
        self.combining_weight = nn.Linear(features * 2, features)

    def forward(self, values, masks, deltas):
        hidden = values.new_zeros(values.size(0), self.rnn_cell.hidden_size)
        outputs = []
        for t in range(values.size(1)):
            x, m, d = values[:, t], masks[:, t], deltas[:, t]
            hidden = hidden * self.temp_decay_h(d)
            history = self.hist_reg(hidden)
            features = self.input_reg(m * x + (1 - m) * history)
            beta = torch.sigmoid(self.combining_weight(torch.cat((self.temp_decay_x(d), m), 1)))
            current = m * x + (1 - m) * (beta * history + (1 - beta) * features)
            outputs.append(current)
            hidden = self.rnn_cell(torch.cat((current, m), 1), hidden)
        return torch.stack(outputs, dim=1)


class LegacyITINCore(nn.Module):
    def __init__(self, n_features: int, rnn_hidden_size: int) -> None:
        super().__init__()
        self.itin_f = _LegacyBlock(n_features, rnn_hidden_size)
        self.itin_b = _LegacyBlock(n_features, rnn_hidden_size)

    def forward(self, inputs: dict, training: bool = False) -> dict:
        x, m = inputs["X"], inputs["mask"]
        forward = self.itin_f(x, m, inputs["deltas"])
        backward = self.itin_b(x.flip(1), m.flip(1), inputs["back_deltas"])
        return {"imputed_data": (forward + backward.flip(1)) / 2}
