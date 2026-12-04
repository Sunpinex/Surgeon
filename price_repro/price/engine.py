"""Train, fine-tune and evaluate the two-stage PRICE cardinality estimator."""

from __future__ import annotations

import os
import random
import tempfile
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Example, collate, load_official_features, true_cards
from .model import ModelConfig, PRICE


def seed_everything(seed: int = 42) -> None:
    """Call before model construction to reproduce the random initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batch(batch, model, device):
    return tuple(tensor.to(device) for tensor in collate(batch, model.config.bins))


def train(model: PRICE, examples: Sequence[Example], *, epochs: int | None = None,
          batch_size: int = 128, lr: float | None = None, device="cpu", seed: int = 42,
          finetune: bool = False, weight_decay: float = 5e-5,
          on_epoch: Callable[[int, float], None] | None = None) -> list[float]:
    """Optimize a new or loaded model in-place and return MSE for each epoch.

    For fine-tuning, pass the loaded pretrained model and finetune=True.
    The authors step both schedules once per epoch. Their fine-tuning cycle
    spans 100 epochs. Shorter runs use its prefix; longer runs extend the cycle.
    """
    if epochs is None:
        epochs = 100 if finetune else 150
    if lr is None:
        lr = 1e-5 if finetune else 2.85e-5
    if len(examples) == 0 or epochs < 1 or batch_size < 1:
        raise ValueError("training requires examples, positive epochs and a positive batch size")
    if not isfinite(lr) or lr <= 0 or not isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("invalid learning rate or weight decay")
    true_cards(examples)
    seed_everything(seed)
    model.to(device)
    # Use indices so variable-length features are padded only for the active batch.
    batches = DataLoader(range(len(examples)), batch_size=batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if finetune:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, total_steps=max(100, epochs),
            pct_start=0.3, div_factor=2, anneal_strategy="cos",
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.9)

    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device, dtype=torch.float64)
        for indices in batches:
            rows = [examples[index] for index in indices.tolist()]
            inputs = _batch(rows, model, device)
            labels = torch.tensor(true_cards(rows), dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            output = model(*inputs).reshape(-1)
            loss = torch.nn.functional.mse_loss(output, 1.0 + torch.log1p(labels))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite training loss in epoch {epoch}")
            loss.backward()
            optimizer.step()
            total += loss.detach().double() * len(rows)
        scheduler.step()
        mse = total.item() / len(examples)
        losses.append(mse)
        if on_epoch:
            on_epoch(epoch, mse)
    return losses


@torch.inference_mode()
def _scores(model, examples, batch_size, device):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model.to(device)
    model.eval()
    chunks = []
    for start in range(0, len(examples), batch_size):
        rows = examples[start:start + batch_size]
        scores = model(*_batch(rows, model, device)).reshape(-1)
        chunks.append(scores.cpu().double().numpy())
    result = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite model prediction")
    return result


def predict(model: PRICE, examples: Sequence[Example], *, batch_size: int = 128,
            device="cpu") -> np.ndarray:
    """Return unrounded, nonnegative cardinality estimates in workload order."""
    scores = _scores(model, examples, batch_size, device)
    with np.errstate(over="raise"):
        return np.maximum(np.expm1(scores - 1), 0)


def evaluate(model: PRICE, examples: Sequence[Example], *, batch_size: int = 128,
             device="cpu", qerror_mode: str = "official", return_scores: bool = False
             ) -> dict | tuple[dict, np.ndarray]:
    """Aggregate across all batches using the authors' +1 or conventional floor-1 q-error.

    Official q-error is exp(abs(score - target)) because exp(score-1) equals
    raw predicted card + 1. This preserves the official metric even for a raw
    prediction between -1 and 0. Standard q-error floors both raw counts at 1.
    If requested, return (metrics, raw neural outputs in original workload order).
    """
    if not len(examples):
        raise ValueError("evaluation requires at least one query")
    if qerror_mode not in ("official", "standard"):
        raise ValueError("qerror_mode must be 'official' or 'standard'")
    labels = np.asarray(true_cards(examples), dtype=np.float64)
    scores = _scores(model, examples, batch_size, device)
    targets = np.log1p(labels) + 1
    with np.errstate(over="raise"):
        if qerror_mode == "official":
            errors = np.exp(np.abs(scores - targets))
        else:
            preds = np.maximum(np.expm1(scores - 1), 1)
            actuals = np.maximum(labels, 1)
            errors = np.maximum(preds / actuals, actuals / preds)
    percentiles = [30, 50, 80, 90, 95, 99]
    quantiles = dict(zip((f"p{p}" for p in percentiles),
                         np.percentile(errors, percentiles).tolist()))
    metrics = {"count": len(labels), "mse": float(np.mean((scores - targets) ** 2)),
               **quantiles, "mean": float(errors.mean()), "max": float(errors.max())}
    return (metrics, scores) if return_scores else metrics


def save_checkpoint(model: PRICE, path: str | Path) -> None:
    """Atomically write tensor weights with primitive, versioned model configuration."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stage:
        stage_path = Path(stage.name)
    try:
        torch.save({"format": "price-repro-v1", "config": asdict(model.config),
                    "state_dict": model.state_dict()}, stage_path)
        os.replace(stage_path, target)
    finally:
        stage_path.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, *, device="cpu", config: ModelConfig | None = None) -> PRICE:
    """Read a native checkpoint or a plain official (DataParallel) state dictionary."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("expected a PRICE checkpoint dictionary")
    if "format" in payload:
        if payload["format"] != "price-repro-v1":
            raise ValueError(f"unsupported checkpoint format: {payload['format']}")
        stored_config = ModelConfig(**payload["config"])
        if config is not None and stored_config != config:
            raise ValueError("supplied model config differs from checkpoint config")
        config = stored_config
        weights = payload["state_dict"]
    else:
        weights = payload
    model = PRICE(config if config is not None else ModelConfig())
    model.load_official_state_dict(weights)
    return model.to(device).eval()
