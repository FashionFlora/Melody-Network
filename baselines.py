from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is None:
        return x.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
    return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def last_valid_token(x: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is None:
        return x[:, -1]
    has_any = attention_mask.bool().any(dim=1)
    last_idx = attention_mask.long().sum(dim=1).clamp_min(1) - 1
    last_idx = torch.where(has_any, last_idx, torch.zeros_like(last_idx))
    return x[torch.arange(x.size(0), device=x.device), last_idx]


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        max_len: int,
        dropout: float,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        if pooling not in {"mean", "last"}:
            raise ValueError("pooling must be 'mean' or 'last'")
        self.pooling = pooling
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> Dict[str, Any]:
        bsz, time = input_ids.shape
        pos = torch.arange(time, device=input_ids.device).unsqueeze(0).expand(bsz, time)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        key_padding_mask = None if attention_mask is None else attention_mask == 0
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)
        pooled = last_valid_token(x, attention_mask) if self.pooling == "last" else masked_mean(x, attention_mask)
        logits = self.head(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}


class RecurrentClassifier(nn.Module):
    def __init__(
        self,
        kind: str,
        vocab_size: int,
        num_classes: int,
        d_model: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        recurrent_cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = recurrent_cls(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> Dict[str, Any]:
        x = self.token_emb(input_ids)
        x, _ = self.rnn(x)
        x = self.norm(x)
        pooled = masked_mean(x, attention_mask)
        logits = self.head(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}
