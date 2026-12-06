"""MSCN with native sample, predicate and join feature sets (no PRICE inputs).

Each set uses its own two-layer encoder and masked mean pooling. The output
head learns a sigmoid-normalized log cardinality. Released MSCN checkpoints
are not used by this adapter; train on the chosen database's support workload.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from cardest_doctor.framework.adapter_base import TorchAdapter


@dataclass(frozen=True)
class MSCNExample:
    samples: object      # table identity and per-sample predicate match bitmap
    predicates: object   # column one-hot, operator one-hot, normalized literal
    joins: object        # equality-predicate identity
    cardinality: float | None = None


@dataclass(frozen=True)
class MSCNConfig:
    sample_dim: int
    predicate_dim: int
    join_dim: int
    hidden: int
    log_max: float
    encoding_id: str = ''
    dropout: float = 0.0


class MSCN(nn.Module):
    def __init__(self, sample_dim, predicate_dim, join_dim, hidden=32, *, log_max, encoding_id='', dropout=0.0):
        super().__init__()
        if min(sample_dim, predicate_dim, join_dim, hidden, log_max) <= 0:
            raise ValueError('Dimensions and log_max must be positive')
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError('dropout must lie in [0, 1)')
        self.config = MSCNConfig(sample_dim, predicate_dim, join_dim, hidden, float(log_max), encoding_id, float(dropout))
        self.widths = (sample_dim, predicate_dim, join_dim)
        self.hidden = hidden
        self.log_max = float(log_max)
        self._dropout = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        def encoder(width):
            return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.sample_encoder = encoder(sample_dim)
        self.predicate_encoder = encoder(predicate_dim)
        self.join_encoder = encoder(join_dim)
        self.hidden_layer = nn.Linear(3*hidden, hidden)
        self.output = nn.Linear(hidden, 1)

    def forward(self, groups, masks):
        pooled = []
        for encoder, x, m in zip((self.sample_encoder,self.predicate_encoder,self.join_encoder), groups, masks):
            valid = m.unsqueeze(-1)
            pooled.append((encoder(x) * valid).sum(1) / valid.sum(1).clamp_min(1))
        summary = self._dropout(self.hidden_layer(torch.cat(pooled, dim=1)).relu())
        return self.output(summary).squeeze(-1).sigmoid() * self.log_max, summary


class MSCNAdapter(TorchAdapter):
    diagnostic_layers = ('sample_encoder', 'predicate_encoder', 'join_encoder', 'hidden_layer','output')
    probe_types = ()

    @property
    def residual_dim(self):
        return self.model.hidden

    @staticmethod
    def repair_batch_key(row):
        return tuple(len(x) for x in (row.samples, row.predicates, row.joins))

    @staticmethod
    def describe_example(row):
        return {'joins': len(row.joins), 'filters': len(row.predicates), 'tables': len(row.samples)}

    def describe_model(self):
        return {'name':'MSCN', 'paradigm':'query_driven', 'differentiable':True,
                'output_space':'log1p(cardinality)', 'capabilities':list(self.capabilities),
                'probe_types':[], 'diagnostic_layers':list(self.diagnostic_layers),
                'parameter_count':sum(p.numel() for p in self.model.parameters()),
                'key_modules':{'sets':list(self.diagnostic_layers[:3]), 'pool':'masked mean',
                               'head':['hidden_layer','output']},
                'weights':'local parameters; no released MSCN weights are bundled'}

    def _encode_forward(self, rows, *, want_aux, grad_inputs):
        groups, masks, names = [], [], ('samples','predicates','joins')
        for name, width in zip(names,self.model.widths):
            values = [torch.as_tensor(getattr(row,name),dtype=torch.float32).reshape(-1,width) for row in rows]
            lengths = torch.tensor([len(v) for v in values], device=self.device)
            data = pad_sequence(values,batch_first=True).to(self.device)
            groups.append(data.requires_grad_(grad_inputs))
            masks.append(torch.arange(data.size(1),device=self.device)[None] < lengths[:,None])
        z, summary = self.model(groups, masks)
        return z, summary if want_aux else None, dict(zip(names,groups))


def smoke():
    """Fit on synthetic equijoins and exercise the shared diagnosis/repair API."""
    import math
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # Left keys 0..15, right keys repeat twice. Query filters left.key >= k.
    # COUNT(*) = 2*(16-k). Sample bitmaps use a deterministic 8-row sample.
    rows = []
    for k in range(16):
        bitmap = [float(key >= k) for key in range(0,16,2)]
        rows.append(MSCNExample([[1,0,*bitmap],[0,1,*([1]*8)]], [[1,1,k/15]], [[1]], 2*(16-k)))
    train = rows[::2]
    test = rows[1::2]
    model = MSCN(10,3,1,hidden=16,log_max=math.log1p(max(r.cardinality for r in train)))
    adapter = MSCNAdapter(model)
    optimizer = torch.optim.Adam(model.parameters(),lr=.015)
    target = torch.tensor([r.cardinality for r in train]).log1p()
    for _ in range(60):
        optimizer.zero_grad()
        (adapter.forward_tensor(train)-target).square().mean().backward()
        optimizer.step()
    prediction = adapter.predict(test)
    summary, _ = adapter.grad_attribution(test)
    adapter.apply_patch({'kind':'row_scale','layer':'output','factors':[.5]})
    patched = adapter.predict(test)
    adapter.rollback()
    if not (prediction == adapter.predict(test)).all() or (prediction == patched).all():
        raise AssertionError('MSCN staging/rollback failed')
    return {'model':'MSCN', 'weights':'locally trained synthetic equijoin fixture, seed 42',
            'fit_queries':len(train),'heldout_queries':len(test),'heldout_log_mse':summary['log_mse'],
            'input_gradient_mean_abs':summary['input_gradient_mean_abs'],'rollback_exact':True}


if __name__ == '__main__':
    print(json.dumps(smoke(), indent=2))
