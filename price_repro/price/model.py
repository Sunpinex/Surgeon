"""The two-stage PRICE estimator. Parameter names match the released checkpoint."""
from dataclasses import dataclass
from math import sqrt
from typing import Mapping

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    bins: int = 40
    n_embd: int = 256
    n_layers: int = 6
    n_heads: int = 8
    query_hidden_dim: int = 512
    final_hidden_dim: int = 1024
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if min(self.bins, self.n_embd, self.n_layers, self.n_heads,
               self.query_hidden_dim, self.final_hidden_dim) <= 0:
            raise ValueError('Model dimensions and layer counts must be positive')
        if self.n_embd % self.n_heads:
            raise ValueError('n_embd must be divisible by n_heads')
        if not 0 <= self.dropout < 1:
            raise ValueError('dropout must be in [0, 1)')

    @classmethod
    def tiny(cls, bins: int = 40) -> 'ModelConfig':
        return cls(bins=bins, n_embd=32, n_layers=1, n_heads=4,
                   query_hidden_dim=32, final_hidden_dim=32, dropout=0.0)


class _AttentionHead(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        width = cfg.n_embd // cfg.n_heads
        self.Key = nn.Linear(cfg.n_embd, width)
        self.Query = nn.Linear(cfg.n_embd, width)
        self.Value = nn.Linear(cfg.n_embd, width)
        self.scale = sqrt(width)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        logits = self.Query(tokens) @ self.Key(tokens).transpose(1, 2) / self.scale
        logits = logits.masked_fill(~valid[:, None, :], float('-inf'))
        return self.dropout(logits.softmax(-1)) @ self.Value(tokens)


class _Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = nn.ModuleList(_AttentionHead(cfg) for _ in range(cfg.n_heads))
        self.projection = nn.Linear(cfg.n_embd, cfg.n_embd)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        return self.projection(torch.cat([head(tokens, valid) for head in self.heads], dim=-1))


class _FeedForward(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 4 * width), nn.ELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, tokens: Tensor) -> Tensor:
        return self.net(tokens)


class _Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attention = _Attention(cfg)
        self.norm1 = nn.LayerNorm(cfg.n_embd)
        self.norm2 = nn.LayerNorm(cfg.n_embd)
        self.feed_forward = _FeedForward(cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        # The authors add each residual to the normalized input of its sublayer.
        x = self.norm1(tokens)
        x = self.norm2(self.dropout(x + self.attention(x, valid)))
        return x + self.dropout(self.feed_forward(x))


class _Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        width = cfg.n_embd
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, 4 * width)
        self.output = nn.Linear(4 * width, width)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        for block in self.blocks:
            tokens = block(tokens, valid)
        hidden = nn.functional.elu(self.linear(self.norm(tokens)))
        return self.output(self.dropout(hidden))


class _ScaleEmbedding(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.join_hist_embeddings = nn.Linear(cfg.bins + 1, cfg.n_embd)
        self.fanout_embeddings = nn.Linear(cfg.bins + 1, cfg.n_embd)
        self.virtual_token_embedding = nn.Embedding(2, cfg.n_embd)

    def forward(self, hist: Tensor, fanout: Tensor) -> Tensor:
        # Both token families carry the sum before the individual bins.
        hist = torch.cat((hist.sum(-1, keepdim=True), hist), dim=-1)
        fanout = torch.cat((fanout.sum(-1, keepdim=True), fanout), dim=-1)
        query = self.virtual_token_embedding.weight[1].expand(hist.shape[0], 1, -1)
        return torch.cat((query, self.join_hist_embeddings(hist),
                          self.fanout_embeddings(fanout)), dim=1)


class _FilterEmbedding(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.table_embeddings = nn.Linear(4, cfg.n_embd)
        self.filter_embeddings = nn.Linear(cfg.bins + 3, cfg.n_embd)

    def forward(self, scale_output: Tensor, tables: Tensor, filters: Tensor) -> Tensor:
        return torch.cat((scale_output, self.table_embeddings(tables),
                          self.filter_embeddings(filters)), dim=1)


class PRICE(nn.Module):
    """Predict ``1 + log1p(cardinality)`` from a padded batch of query features.

    ``join_hist`` and ``fanout`` have ``bins`` values per token, ``tables`` has
    four and ``filters`` has ``bins + 3``. The boolean mask starts with a valid
    virtual token, followed by the four groups in that order. The model takes
    PostgreSQL's **raw row estimates**; callers must supply these at inference.
    Token counts and padding widths can vary by batch and database.
    """

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        self.scale_embedding = _ScaleEmbedding(config)
        self.filter_embedding = _FilterEmbedding(config)
        self.scale_encoder = _Encoder(config)
        self.filter_encoder = _Encoder(config)
        self.len_net = nn.Linear(4, 16)
        self.linear = nn.Linear(config.n_embd + 16, config.query_hidden_dim)
        self.output = nn.Linear(config.query_hidden_dim, 1)
        self.final_linear1 = nn.Linear(3, config.final_hidden_dim)
        self.final_linear2 = nn.Linear(config.final_hidden_dim, 1)
        self.dropout = nn.Dropout(config.dropout)

    def load_official_state_dict(self, state: Mapping[str, Tensor]):
        """Load the authors' bare or DataParallel state dict with strict matching."""
        weights = {name.removeprefix('module.'): value for name, value in state.items()}
        return self.load_state_dict(weights, strict=True)

    def forward(self, join_hist: Tensor, fanout: Tensor, tables: Tensor,
                filters: Tensor, mask: Tensor, pg_est: Tensor) -> Tensor:
        batch = join_hist.shape[0]
        lengths = [x.shape[1] for x in (join_hist, fanout, tables, filters)]
        if mask.shape != (batch, 1 + sum(lengths)):
            raise ValueError('Expected a mask for the virtual token and all four token groups')
        if pg_est.numel() != batch:
            raise ValueError('Expected one raw PostgreSQL estimate per query')
        valid = mask.bool()
        scaling = self.scale_embedding(join_hist, fanout)
        scaling = self.scale_encoder(scaling, valid[:, :scaling.shape[1]])
        filtering = self.filter_embedding(scaling, tables, filters)
        summary = self.filter_encoder(filtering, valid)[:, 0]

        groups = valid[:, 1:].split(lengths, dim=1)
        counts = torch.stack([g.sum(1) for g in groups], dim=1).to(summary.dtype)
        query = torch.cat((summary, self.len_net(counts)), dim=1)
        query = self.output(self.dropout(nn.functional.elu(self.linear(query))))
        # The first table feature is log(table row count); padded tables add zero.
        product = tables[:, :, 0].masked_fill(~groups[2], 0).sum(1, keepdim=True)
        pg_log = torch.log1p(pg_est.reshape(batch, 1).to(query.dtype)) + 1
        fused = torch.cat((query, pg_log, product), dim=1)
        return self.final_linear2(self.dropout(self.final_linear1(fused).relu())).squeeze(-1)
