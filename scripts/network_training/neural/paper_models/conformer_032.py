"""Pure Torch implementation of the fixed ACA Conformer 0.3.2 configuration.

Reference: https://pypi.org/project/conformer/0.3.2/
Source distribution SHA-256:
32ef34fa461ff32e1c33061025c0f583884f19d2f0aba200234f4e771f777eda

Version 0.3.2 does not forward the three dropout arguments from Conformer
to ConformerBlock. The historical ACA call requests .1/.05/.05, but each
effective rate is zero. This implementation preserves that release behavior.

MIT License

Copyright (c) 2020 Phil Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


_WIDTH = 512
_HEADS = 8
_HEAD_WIDTH = 64
_POSITION_LIMIT = 512


class _Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.sigmoid()


class _RelativeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.to_kv = nn.Linear(_WIDTH, 2 * _WIDTH, bias=False)
        self.to_out = nn.Linear(_WIDTH, _WIDTH)
        self.rel_pos_emb = nn.Embedding(2 * _POSITION_LIMIT + 1, _HEAD_WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = x.shape
        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)
        q, k, v = (t.reshape(batch, steps, _HEADS, _HEAD_WIDTH).transpose(1, 2) for t in (q, k, v))
        scale = _HEAD_WIDTH ** -0.5
        content = torch.einsum("bhid,bhjd->bhij", q, k) * scale
        positions = torch.arange(steps, device=x.device)
        offsets = positions[:, None] - positions[None, :]
        embedding_indices = offsets.clamp(-_POSITION_LIMIT, _POSITION_LIMIT) + _POSITION_LIMIT
        relative = self.rel_pos_emb(embedding_indices).to(q)
        position_scores = torch.einsum("bhid,ijd->bhij", q, relative) * scale
        probabilities = (content + position_scores).softmax(dim=-1)
        values = torch.einsum("bhij,bhjd->bhid", probabilities, v)
        return self.to_out(values.transpose(1, 2).reshape(batch, steps, _WIDTH))


class _TemporalConvolution(nn.Module):
    def __init__(self):
        super().__init__()
        hidden = 2 * _WIDTH
        self.norm = nn.LayerNorm(_WIDTH)
        self.expand = nn.Conv1d(_WIDTH, 2 * hidden, 1)
        self.depthwise = nn.Conv1d(hidden, hidden, 24, groups=hidden)
        self.batch_norm = nn.BatchNorm1d(hidden)
        self.project = nn.Conv1d(hidden, _WIDTH, 1)
        self.swish = _Swish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features, gate = self.expand(self.norm(x).transpose(1, 2)).chunk(2, dim=1)
        gated = features * gate.sigmoid()
        # The pinned release's noncausal same-padding for an even kernel.
        convolved = self.depthwise(F.pad(gated, (12, 11)))
        return self.project(self.swish(self.batch_norm(convolved))).transpose(1, 2)


def _feedforward() -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(_WIDTH), nn.Linear(_WIDTH, 4 * _WIDTH), _Swish(), nn.Linear(4 * _WIDTH, _WIDTH)
    )


class _ConformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ff1 = _feedforward()
        self.attention = _RelativeAttention()
        self.convolution = _TemporalConvolution()
        self.ff2 = _feedforward()
        self.attention_norm = nn.LayerNorm(_WIDTH)
        self.post_norm = nn.LayerNorm(_WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ff1(x) * 0.5 + x
        x = self.attention(self.attention_norm(x)) + x
        x = self.convolution(x) + x
        x = self.ff2(x) * 0.5 + x
        return self.post_norm(x)


class Conformer032(nn.Module):
    """The two-layer, eight-head, fixed-width ACA use of Conformer 0.3.2."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(_ConformerBlock(), _ConformerBlock())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
