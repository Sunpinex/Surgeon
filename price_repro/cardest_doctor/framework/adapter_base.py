"""Model-independent diagnosis and transactional patching interfaces."""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy

import numpy as np
import torch
from torch import nn


class CardEstAdapter(ABC):
    """The core receives in-memory rows; adapters have no access to split files."""

    @abstractmethod
    def describe_model(self): ...

    @abstractmethod
    def predict(self, query_batch, return_raw_log=True): ...

    @abstractmethod
    def apply_patch(self, patch_spec, store=None): ...

    @abstractmethod
    def commit(self, tag): ...

    @abstractmethod
    def rollback(self): ...

    def hook_activations(self, query_batch, layer_names):
        raise NotImplementedError

    def grad_attribution(self, query_batch, targets=None):
        raise NotImplementedError

    def get_named_linear_modules(self):
        raise NotImplementedError

    def perturb_features(self, query_batch, spec):
        raise NotImplementedError


class TorchAdapter(CardEstAdapter):
    """Shared interface for native torch models predicting log1p(row count).

    Subclasses encode their native input and return the unpatched log score,
    optional residual-head features and named differentiable inputs. The model
    executes live weight edits and layer guards during that same forward pass.
    """
    capabilities = ('grad_attribution', 'hook_activations', 'weight_delta', 'row_scale',
                    'lora', 'residual', 'activation_clamp')
    diagnostic_layers = ()

    def __init__(self, model, device='cpu', batch_size=64):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.residual_head = None
        self.post_guards = []
        self._hooks = []
        self._original_weights = {}
        self._patches = []
        self._committed = []
        self._committed_weights = {}
        self.committed_tag = 'baseline'

    @abstractmethod
    def _encode_forward(self, rows, *, want_aux, grad_inputs): ...

    def get_named_linear_modules(self):
        return {k: v for k, v in self.model.named_modules() if isinstance(v, nn.Linear)}

    def residual_features(self, query_batch):
        return self._encode_forward(query_batch, want_aux=True, grad_inputs=False)[1]

    def raw_log_bounds(self, query_batch):
        raise NotImplementedError

    def filtered_raw_log_bounds(self, query_batch):
        raise NotImplementedError

    def _forward(self, rows, *, grad_inputs=False):
        from .repairs.ops import apply_residual
        z, features, inputs = self._encode_forward(rows, want_aux=self.residual_head is not None,
                                                   grad_inputs=grad_inputs)
        if self.residual_head is not None:
            z = z + apply_residual(features, self.residual_head)
        if 'cartesian' in self.post_guards:
            z = torch.minimum(z.clamp_min(0), self.raw_log_bounds(rows).to(z))
        if 'filtered_cartesian' in self.post_guards:
            exact = self.filtered_raw_log_bounds(rows)
            bound = exact.to(z)
            # Do not clip below the real bound merely because the model uses
            # lower precision than the independently computed log bounds.
            bound = torch.where(bound < exact, torch.nextafter(bound, torch.full_like(bound, torch.inf)), bound)
            z = torch.minimum(z.clamp_min(0), bound)
        return z, inputs

    def forward_tensor(self, query_batch):
        return self._forward(query_batch)[0]

    @torch.no_grad()
    def predict(self, query_batch, return_raw_log=True):
        scores = [self.forward_tensor(query_batch[i:i+self.batch_size]).detach().cpu().double()
                  for i in range(0, len(query_batch), self.batch_size)]
        z = torch.cat(scores).numpy() if scores else np.empty(0, dtype=np.float64)
        if not np.isfinite(z).all():
            raise FloatingPointError('Nonfinite prediction')
        if return_raw_log:
            return z
        with np.errstate(over='raise'):
            return np.maximum(np.expm1(z), 0)

    def _capture(self, rows, names, *, grad_inputs):
        modules = dict(self.model.named_modules())
        if not names or any(name not in modules or name == '' for name in names):
            raise ValueError('Expected one or more registered model layers')
        captured, hooks = {}, []
        try:
            for name in dict.fromkeys(names):
                def save(_module, _args, output, key=name):
                    if not isinstance(output, torch.Tensor):
                        raise ValueError(f'Layer {key} has a non-tensor output')
                    captured[key] = output
                hooks.append(modules[name].register_forward_hook(save))
            z, inputs = self._forward(rows, grad_inputs=grad_inputs)
            return z, inputs, captured
        finally:
            for hook in hooks:
                hook.remove()

    @torch.no_grad()
    def hook_activations(self, query_batch, layer_names):
        _, _, outputs = self._capture(query_batch, layer_names, grad_inputs=False)
        return {name: values.detach().cpu().clone() for name, values in outputs.items()}

    def grad_attribution(self, query_batch, targets=None):
        """MSE wrt log1p labels. Optional targets are raw cardinalities."""
        with torch.enable_grad():
            preds, inputs, activations = self._capture(query_batch, self.diagnostic_layers,
                                                       grad_inputs=True)
            if targets is None:
                targets = [row.cardinality for row in query_batch]
            targets = torch.as_tensor(targets, dtype=preds.dtype, device=preds.device).reshape(-1)
            if targets.shape != preds.shape or not torch.isfinite(targets).all() or (targets < 0).any():
                raise ValueError('Expected one finite nonnegative cardinality per row')
            loss = (preds - targets.log1p()).square().mean()
            values = [*inputs.values(), *activations.values()]
            gradients = torch.autograd.grad(loss, values, allow_unused=True)
        tensors, features, layers = {}, {}, {}
        for (name, x), grad in zip(inputs.items(), gradients):
            v = (grad if grad is not None else torch.zeros_like(x)).detach().cpu()
            tensors[f'input_grad.{name}'] = v
            features[name] = float(v.abs().mean()) if v.numel() else 0.
        for (name, x), grad in zip(activations.items(), gradients[len(inputs):]):
            v = (x * grad if grad is not None else torch.zeros_like(x)).detach().cpu()
            tensors[f'grad_x_activation.{name}'] = v
            layers[name] = float(v.abs().mean()) if v.numel() else 0.
        return {'n': len(query_batch), 'log_mse': float(loss.detach()),
                'input_gradient_mean_abs': features,
                'layer_grad_x_activation': dict(sorted(layers.items(), key=lambda item: -item[1]))}, tensors

    def _mount(self, spec):
        from .repairs.ops import clamp_activation
        kind = spec['kind']
        linears = self.get_named_linear_modules()
        if kind in ('weight_delta', 'lora', 'row_scale'):
            edits = spec['layers'] if kind == 'lora' else [spec]
            with torch.no_grad():
                for edit in edits:
                    name = edit['layer']
                    weight = linears[name].weight
                    if name not in self._original_weights:
                        self._original_weights[name] = weight.detach().cpu().clone()
                    if kind == 'lora':
                        weight.add_(weight.new_tensor(edit['b']) @ weight.new_tensor(edit['a']))
                    elif kind == 'row_scale':
                        weight.mul_(weight.new_tensor(edit['factors'])[:, None])
                    else:
                        weight.add_(weight.new_tensor(edit['delta']))
                    if not torch.isfinite(weight).all():
                        raise ValueError(f'Patch made weights nonfinite in {name}')
        elif kind == 'activation_clamp':
            layer = linears[spec['layer']]
            fields = ('center', 'threshold', 'directions')
            compiled = {**spec, **{k: layer.weight.new_tensor(spec[k]) for k in fields}}
            self._hooks.append(layer.register_forward_hook(lambda _m, _x, y: clamp_activation(y, compiled)))
        elif kind == 'residual':
            if self.residual_head is not None:
                raise ValueError('A residual head is already active')
            weight = next(self.model.parameters())
            fields = ('mean', 'scale', 'w1', 'b1', 'w2', 'b2')
            self.residual_head = {**spec, **{k: weight.new_tensor(spec[k]) for k in fields}}
        elif kind in ('cartesian', 'filtered_cartesian') and kind in self.capabilities:
            self.post_guards.append(kind)
        else:
            raise ValueError(f'Unsupported patch kind {kind}')

    def _restore(self, specs):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self.post_guards.clear()
        self.residual_head = None
        linears = self.get_named_linear_modules()
        with torch.no_grad():
            for name, weight in self._original_weights.items():
                linears[name].weight.copy_(weight)
        self._patches = []
        for spec in specs:
            self._mount(spec)
            self._patches.append(spec)

    def apply_patch(self, patch_spec, store=None):
        from .repairs.ops import validate_patch
        spec = deepcopy(patch_spec)
        if spec.get('kind') not in self.capabilities:
            raise ValueError(f'Unsupported patch kind {spec.get("kind")}')
        validate_patch(spec, self.get_named_linear_modules(), getattr(self,'residual_dim',None))
        try:
            self._mount(spec)
        except Exception:
            self._restore(list(self._patches))
            raise
        self._patches.append(spec)

    def commit(self, tag):
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError('Commit tag must be nonempty')
        self._committed = list(self._patches)
        modules = self.get_named_linear_modules()
        self._committed_weights = {name: modules[name].weight.detach().cpu().clone()
                                   for name in self._original_weights}
        self.committed_tag = tag

    def rollback(self):
        self._restore(self._committed)
        # Restore the exact committed bits even when a device's low-rank
        # matrix product is nondeterministic across executions.
        modules = self.get_named_linear_modules()
        with torch.no_grad():
            for name, weight in self._committed_weights.items():
                modules[name].weight.copy_(weight)

    def export_patches(self):
        return deepcopy(self._patches)

    @property
    def has_staged_patches(self):
        return self._patches != self._committed
