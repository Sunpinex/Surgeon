"""PRICE semantics, four tensor-level probes and forward-pass diagnostics."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import math

import numpy as np
import torch

from price.data import collate
from cardest_doctor.framework.adapter_base import TorchAdapter


def _table_sels(sels):
    return [math.prod(sels), min(sels, default=1.),
            math.prod(v ** (.5 ** i) for i, v in enumerate(sorted(sels, reverse=True)[:4]))]


def _filter_owners(tables, filters):
    """Recover contiguous groups from their three recorded aggregation features.

    The stored tokens have no column IDs. Only unique partitions can be used
    to synchronize a widened predicate and its corresponding table features.
    """
    sels = filters[:, -1].tolist()
    @lru_cache(maxsize=None)
    def solve(t, start):
        if t == len(tables):
            return [()] if start == len(sels) else []
        answers = []
        for end in range(start, len(sels) + 1):
            if np.allclose(_table_sels(sels[start:end]), tables[t, 1:4], atol=3e-6, rtol=2e-5):
                for rest in solve(t+1, end):
                    answers.append((end,) + rest)
                    if len(answers) == 2:
                        return answers
        return answers
    candidates = solve(0, 0)
    return candidates[0] if len(candidates) == 1 else None


def _widen(row, bins, delta):
    groups = [np.asarray(x, dtype=np.float64).copy() for x in row.features]
    tables, filters = groups[2:]
    if not len(filters):
        return row, False
    ends = _filter_owners(tables, filters)
    if ends is None:
        return row, False
    axis = np.arange(bins, dtype=np.float64)
    start, changed = 0, False
    for t, end in enumerate(ends):
        for token in filters[start:end]:
            lo, hi, sel = token[-3:]
            # A one-bin interval aligned to the summary grid may be a discrete
            # equality token. Without type metadata do not widen it.
            if (hi-lo < 1e-5 or (abs((hi-lo)*bins-1) < 1e-5 and abs(lo*bins-round(lo*bins)) < 1e-4)):
                continue
            low, high = max(0., lo-delta), min(1., hi+delta)
            if low == lo and high == hi:
                continue
            def mass(a, b):
                overlap = np.maximum(0., np.minimum(axis+1, b*bins)-np.maximum(axis, a*bins))
                return token[:bins] @ overlap
            # The histogram may be normalized by non-null count. Recover the
            # absolute scaling from the originally encoded selectivity if known.
            old_mass = mass(lo, hi)
            if old_mass <= 0:
                continue
            token[-3:] = [low, high, min(1., sel * mass(low, high) / old_mass)]
            changed = True
        tables[t, 1:] = _table_sels(filters[start:end, -1].tolist())
        start = end
    return (replace(row, features=groups, filtered_cartesian_bound=None), True) if changed else (row, False)


def _float_bound(bound):
    """Keep decoded predictions below the integer bound at Float64 precision."""
    try:
        value = float(bound)
    except OverflowError:
        return np.inf
    return math.nextafter(value, -math.inf) if value > bound else value


class PRICEAdapter(TorchAdapter):
    capabilities = TorchAdapter.capabilities + ('counterfactual_probe', 'cartesian', 'filtered_cartesian')
    diagnostic_layers = ('scale_embedding.join_hist_embeddings', 'scale_embedding.fanout_embeddings',
                         'filter_embedding.table_embeddings', 'filter_embedding.filter_embeddings',
                         'scale_encoder', 'filter_encoder', 'linear', 'final_linear1', 'final_linear2')
    probe_types = ('monotonicity', 'pg_sensitivity', 'join_extrapolation', 'upper_bound')

    @staticmethod
    def describe_example(row):
        return {'joins': len(row.features[1]) // 2, 'filters': len(row.features[3]),
                'tables': len(row.features[2])}

    @staticmethod
    def repair_batch_key(row):
        return tuple(len(group) for group in row.features)

    @property
    def residual_dim(self):
        return self.model.config.n_embd + 6

    def describe_model(self):
        c = self.model.config
        params = list(self.model.parameters())
        return {'name': 'PRICE', 'paradigm': 'hybrid_pretrained', 'differentiable': True,
                'output_space': 'log1p(cardinality)', 'size_mib': sum(p.numel()*p.element_size() for p in params)/2**20,
                'capabilities': list(self.capabilities), 'probe_types': list(self.probe_types),
                'parameter_count': sum(p.numel() for p in params),
                'key_modules': {'emb_join': f'scale_embedding.join_hist_embeddings ({c.bins}+1 -> {c.n_embd})',
                  'emb_table': f'filter_embedding.table_embeddings (4 -> {c.n_embd})',
                  'emb_filter': f'filter_embedding.filter_embeddings ({c.bins}+3 -> {c.n_embd})',
                  'joining_stage': f'scale_encoder ({c.n_layers} layers, {c.n_heads} heads)',
                  'filtering_stage': f'filter_encoder ({c.n_layers} layers, {c.n_heads} heads)',
                  'final_mlp': f'final_linear1 (query, PG, log Cartesian -> {c.final_hidden_dim}), final_linear2'},
                'diagnostic_layers': list(self.diagnostic_layers)}

    def _encode_forward(self, rows, *, want_aux, grad_inputs):
        inputs = [t.to(self.device) for t in collate(rows, self.model.config.bins)]
        hist, fan, tables, filters, mask, pg = inputs
        named = {'join_hist': hist, 'fanout': fan, 'table': tables, 'filter': filters, 'pg_est': pg}
        if grad_inputs:
            for value in named.values():
                value.requires_grad_(True)
        summary = []
        def capture(_m, _x, output):
            summary.append(output[:, 0])
        hook = self.model.filter_encoder.register_forward_hook(capture) if want_aux else None
        try:
            score = self.model(*inputs) - 1
        finally:
            if hook is not None:
                hook.remove()
        aux = None
        if want_aux:
            widths = [g.shape[1] for g in inputs[:4]]
            counts = torch.stack([g.sum(1) for g in mask[:, 1:].split(widths, dim=1)], dim=1).to(score)
            skew = hist.flatten(1).amax(1) if hist.size(1) else torch.zeros_like(pg)
            aux = torch.cat((summary[0], counts, pg.log1p()[:, None], skew[:, None]), dim=1)
        return score, aux, named

    def raw_log_bounds(self, query_batch):
        upper = []
        for row in query_batch:
            # The row counts were stored as fp32 natural logs. Move to the
            # next representable log before recovering an integer upper bound.
            logs = np.asarray(row.features[2], dtype=np.float32)[:, 0]
            max_logs = np.nextafter(logs, np.float32(np.inf)).astype(np.float64)
            rows = np.maximum(1., np.floor(np.exp(max_logs)))
            upper.append(np.logaddexp(0., np.log(rows).sum()))
        return torch.as_tensor(upper, dtype=torch.float64, device=self.device)

    def filtered_raw_log_bounds(self, query_batch):
        upper = []
        for row in query_batch:
            bound = getattr(row, 'filtered_cartesian_bound', None)
            if bound is None:
                raise ValueError('Filtered Cartesian guard requires a certified bound for each input')
            upper.append(math.nextafter(math.log(bound + 1), math.inf) if bound else 0.)
        return torch.as_tensor(upper, dtype=torch.float64, device=self.device)

    def predict(self, query_batch, return_raw_log=True):
        values = super().predict(query_batch, return_raw_log=return_raw_log)
        if not return_raw_log and 'filtered_cartesian' in self.post_guards:
            return np.minimum(values, [_float_bound(row.filtered_cartesian_bound) for row in query_batch])
        return values

    def perturb_features(self, query_batch, spec):
        kind = spec['probe_type']
        delta = float(spec.get('delta', .15))
        if not np.isfinite(delta) or abs(delta) > 5:
            raise ValueError('Probe magnitude must be finite and at most 5')
        bins = self.model.config.bins
        out = []
        for row in query_batch:
            if kind == 'pg_sensitivity':
                pg = max(0., math.expm1(math.log1p(row.pg_estimate)+delta))
                out.append(replace(row, pg_estimate=pg))
            elif kind == 'monotonicity':
                if not 0 < delta <= 1:
                    raise ValueError('Range expansion must be in (0,1]')
                out.append(_widen(row, bins, delta)[0])
            elif kind == 'join_extrapolation':
                groups = [np.asarray(x, dtype=np.float32).reshape(-1, d) for x, d in
                          zip(row.features, (bins, bins, 4, bins+3))]
                # A fresh pair of unique keys has the same normalized histogram
                # on both sides; a 1:1 relation gives one match in each direction.
                groups[0] = np.vstack((groups[0], np.full((2,bins), 1/bins)))
                groups[1] = np.vstack((groups[1], np.ones((2,bins))))
                groups[2] = np.vstack((groups[2], [groups[2][0,0],1.,1.,1.]))
                out.append(replace(row, features=groups, filtered_cartesian_bound=None))
            else:
                raise ValueError(f'No tensor perturbation defined for {kind}')
        return out

    def counterfactual_probe(self, query_batch, probe_type, delta=.15):
        if not query_batch or probe_type not in self.probe_types or not 0 < delta <= 1:
            raise ValueError('Expected examples, a supported probe and delta in (0,1]')
        z = self.predict(query_batch)
        summary = {'probe': probe_type, 'n': len(z), 'output_space': 'log1p(cardinality)'}
        def perturb(step):
            return self.perturb_features(query_batch, {'probe_type':probe_type, 'delta':step})
        if probe_type == 'upper_bound':
            certified = np.array([getattr(row, 'filtered_cartesian_bound', None) is not None for row in query_batch])
            filtered = [row for row, has_bound in zip(query_batch, certified) if has_bound]
            bounds = np.empty(len(query_batch))
            bounds[certified] = self.filtered_raw_log_bounds(filtered).cpu().numpy()
            bounds[~certified] = self.raw_log_bounds(
                [row for row, has_bound in zip(query_batch, certified) if not has_bound]).cpu().numpy()
            return {**summary, 'above_count': int((z>bounds+1e-6).sum()),
                    'below_zero_count': int((z < 0).sum()),
                    'max_log_excess': float(np.maximum(z-bounds,0).max()),
                    'filtered_bound_count': len(filtered), 'full_table_bound_count': len(z) - len(filtered),
                    'bound':'Cartesian row-count product'}
        rows = perturb(delta)
        plus = self.predict(rows)
        if probe_type == 'pg_sensitivity':
            minus_rows = perturb(-delta)
            minus = self.predict(minus_rows)
            log_span = np.array([math.log1p(p.pg_estimate)-math.log1p(m.pg_estimate)
                                 for p,m in zip(rows, minus_rows)])
            derivative = (plus-minus)/log_span
            skew = np.array([np.max(np.asarray(r.features[0]), initial=0.) for r in rows])
            ranks = np.argsort(skew, kind='stable')
            low, high = np.array_split(ranks, 2)
            return {**summary, 'median_abs_elasticity': float(np.median(np.abs(derivative))),
                    'low_skew_n': len(low), 'high_skew_n': len(high),
                    'low_skew_median': float(np.median(derivative[low])),
                    'high_skew_median': float(np.median(derivative[high])) if len(high) else None}
        if probe_type == 'monotonicity':
            eligible = np.array([a is not b for a,b in zip(query_batch,rows)])
            dz = (plus-z)[eligible]
            return {**summary, 'eligible': len(dz), 'skipped': int((~eligible).sum()),
                    'violations': int((dz < -1e-5).sum()),
                    'median_log_shift': float(np.median(dz)) if len(dz) else None}
        dz = plus-z
        return {**summary, 'median_abs_log_shift': float(np.median(np.abs(dz))),
                'max_abs_log_shift': float(np.max(np.abs(dz))), 'synthetic_join':'one-to-one'}
