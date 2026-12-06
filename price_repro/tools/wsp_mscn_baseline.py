"""Train an isolated MSCN baseline, then freeze it for pure-forward surgery."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import inspect
import math
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from cardest_doctor.adapters.mscn_adapter import MSCN
from cardest_doctor.integration.audit_inputs import _semantic_key
from price.sql import parse_sql
from wsp_card.adapters.mscn_adapter import MSCNAdapter


@dataclass(frozen=True)
class BaselineConfig:
    hidden: int = 64
    learning_rate: float = 0.001
    epochs: int = 60
    batch_size: int = 48
    seed: int = 20261205
    weight_decay: float = 0.0
    dropout: float = 0.0
    early_stopping_patience: int = 0
    use_cosine_lr: bool = False
    grad_clip: float = 0.0
    smooth_l1_beta: float = 0.0

    def __post_init__(self):
        for name in ("hidden", "epochs", "batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, Real)
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError("learning rate must be finite and positive")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise ValueError("weight_decay must be finite and nonnegative")
        if not (math.isfinite(self.dropout) and 0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must lie in [0, 1)")
        if type(self.early_stopping_patience) is not int or self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be a nonnegative integer")
        if not (math.isfinite(self.grad_clip) and self.grad_clip >= 0.0):
            raise ValueError("grad_clip must be finite and nonnegative")
        if not (math.isfinite(self.smooth_l1_beta) and self.smooth_l1_beta >= 0.0):
            raise ValueError("smooth_l1_beta must be finite and nonnegative")


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _normalize(records, encoder, role):
    output, seen_uid, seen_semantic = [], set(), set()
    for supplied in records:
        if not isinstance(supplied, dict):
            raise ValueError("baseline records must be dictionaries")
        values = {key: supplied.get(key) for key in ("uid", "database", "sql", "sources")}
        if any(not isinstance(values[name], str) or not values[name] for name in ("uid", "database", "sql")):
            raise ValueError("record identity, database and SQL are required")
        sources = values["sources"]
        if (not isinstance(sources, (list, tuple, set, frozenset)) or not sources
                or any(not isinstance(source, str) or not source for source in sources)):
            raise ValueError("each record needs nonempty parent source identities")
        values["sources"] = sorted(set(sources))
        if role == "baseline_train" and supplied.get("role", role) != role:
            raise ValueError("training may only consume baseline_train labels")
        if role == "baseline_validation" and supplied.get("role", role) not in (role, "baseline_val"):
            raise ValueError("validation may only consume baseline validation labels")
        if role != "protected":
            cardinality = supplied.get("cardinality")
            if (isinstance(cardinality, bool) or not isinstance(cardinality, Real)
                    or not math.isfinite(cardinality) or cardinality < 0):
                raise ValueError("baseline labels must be finite nonnegative cardinalities")
            values["cardinality"] = float(cardinality)
        schema = getattr(encoder, "schemas", {}).get(values["database"])
        query = parse_sql(values["sql"], schema)
        values["semantic"] = _hash([values["database"], _semantic_key(query)])
        values["query"] = query
        identity = values["database"], values["uid"]
        if role != "protected" and (identity in seen_uid or values["semantic"] in seen_semantic):
            raise ValueError("duplicate baseline identity or normalized SQL")
        seen_uid.add(identity)
        seen_semantic.add(values["semantic"])
        output.append(values)
    return sorted(output, key=lambda row: (row["database"], row["uid"], row["semantic"]))


def _identities(rows):
    return {(row["database"], row["uid"]) for row in rows}


def _sources(rows):
    return {(row["database"], source) for row in rows for source in row["sources"]}


def _vocabulary(rows):
    result = {name: set() for name in ("tables", "predicate_columns", "operators", "joins")}
    for row in rows:
        database, query = row["database"], row["query"]
        result["tables"].update((database, table) for table in query.tables)
        result["predicate_columns"].update((database, item.column.table, item.column.name) for item in query.filters)
        result["operators"].update((database, item.op) for item in query.filters)
        result["joins"].update((database, *sorted(((item.left.table, item.left.name),
                                                  (item.right.table, item.right.name)))) for item in query.joins)
    return result


def validate_roles(encoder, train_records, validation_records, protected_records, *, require_coverage=True):
    """Inspect protected identities only, excluding their labels from every step."""
    roles = {"baseline_train": _normalize(train_records, encoder, "baseline_train"),
             "baseline_validation": _normalize(validation_records, encoder, "baseline_validation"),
             "protected": _normalize(protected_records, encoder, "protected")}
    if not roles["baseline_train"] or not roles["baseline_validation"]:
        raise ValueError("independent baseline train and validation roles must be nonempty")
    names = tuple(roles)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            a, b = roles[left], roles[right]
            if _identities(a) & _identities(b):
                raise ValueError("record identities overlap across baseline and protected roles")
            if {row["semantic"] for row in a} & {row["semantic"] for row in b}:
                raise ValueError("normalized SQL overlaps across baseline and protected roles")
            if _sources(a) & _sources(b):
                raise ValueError("parent sources overlap across baseline and protected roles")
    trained = _vocabulary(roles["baseline_train"])
    required = _vocabulary(roles["baseline_validation"] + roles["protected"])
    missing = {name: len(required[name] - trained[name]) for name in trained}
    if require_coverage and any(missing.values()):
        raise ValueError("baseline training vocabulary does not cover evaluation identities")
    summary = {name: dict(rows=len(rows), by_database=dict(sorted(Counter(row["database"] for row in rows).items())),
                         independent_parent_sources=len(_sources(rows)),
                         fingerprint=_hash([{k: value for k, value in row.items() if k != "query"} for row in rows]))
               for name, rows in roles.items()}
    summary["vocabulary"] = dict(trained={name: len(values) for name, values in trained.items()},
                                  required={name: len(values) for name, values in required.items()}, missing=missing)
    return roles, summary


def _batch(examples, widths, device):
    groups, masks = [], []
    for name, width in zip(("samples", "predicates", "joins"), widths, strict=True):
        values = [torch.as_tensor(getattr(row, name), dtype=torch.float32).reshape(-1, width) for row in examples]
        lengths = torch.tensor([len(value) for value in values], device=device)
        data = pad_sequence(values, batch_first=True).to(device)
        if not torch.isfinite(data).all():
            raise ValueError("MSCN encoded features must be finite")
        groups.append(data)
        masks.append(torch.arange(data.shape[1], device=device)[None] < lengths[:, None])
    return groups, masks


@torch.no_grad()
def _predict(model, examples, batch_size):
    model.eval()
    device = model.output.weight.device
    parts = [model(*_batch(examples[start:start + batch_size], model.widths, device))[0].cpu().double().numpy()
             for start in range(0, len(examples), batch_size)]
    raw = np.concatenate(parts) if parts else np.empty(0)
    prediction = np.expm1(raw)
    if not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError("MSCN produced invalid baseline predictions")
    return prediction


def _metrics(rows, predictions):
    result = {}
    for database in sorted({row["database"] for row in rows}):
        positions = [i for i, row in enumerate(rows) if row["database"] == database]
        truth = np.maximum(1., [rows[i]["cardinality"] for i in positions])
        estimate = np.maximum(1., predictions[positions])
        error = np.maximum(truth / estimate, estimate / truth)
        result[database] = {"n": len(positions), **{key: float(np.quantile(error, value))
                           for key, value in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1.))}}
    return result


def _weight_digest(model):
    result = sha256()
    for name, tensor in model.state_dict().items():
        result.update(name.encode())
        value = tensor.detach().cpu().contiguous().numpy()
        result.update(str(value.dtype).encode())
        result.update(str(value.shape).encode())
        result.update(value.tobytes())
    return result.hexdigest()


def train_baseline(encoder, train_records, validation_records, protected_records, output,
                   config=BaselineConfig(), device="cpu", *, input_provenance=None):
    """Optimize only baseline training labels and freeze the final registered epoch."""
    if not isinstance(config, BaselineConfig):
        raise ValueError("config must be BaselineConfig")
    if torch.is_inference_mode_enabled():
        raise ValueError("baseline optimization needs an explicit training context")
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("baseline output must be a new directory")
    roles, role_summary = validate_roles(encoder, train_records, validation_records, protected_records)
    train, validation = roles["baseline_train"], roles["baseline_validation"]
    train_examples = [encoder.encode(row["database"], row["sql"]) for row in train]
    validation_examples = [encoder.encode(row["database"], row["sql"]) for row in validation]
    log_max = math.log1p(max(row["cardinality"] for row in train))
    if log_max <= 0:
        raise ValueError("training labels need a positive cardinality upper bound")
    state = encoder.to_state()
    # Confirm that the state is portable before recording an immutable run.
    _hash(state)
    if input_provenance is not None:
        _hash(input_provenance)
    source_sha256 = encoder.source_sha256
    if not isinstance(source_sha256, str) or not source_sha256:
        raise ValueError("encoder source fingerprint is required")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("requested CUDA device is unavailable")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("baseline training supports CPU or CUDA")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            # Initialization and permutations use CPU generators; CUDA RNGs stay untouched.
            torch.random.default_generator.manual_seed(config.seed)
            model = MSCN(*encoder.widths, hidden=config.hidden, log_max=log_max,
                         encoding_id=encoder.encoding_id, dropout=config.dropout).to(device=device, dtype=torch.float32)
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
            scheduler = (
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.learning_rate * 0.05)
                if config.use_cosine_lr else None
            )
            use_es = config.early_stopping_patience > 0
            selection_desc = (
                f"validation early stopping (patience={config.early_stopping_patience}); best validation log-MAE checkpoint"
                if use_es
                else "fixed final epoch; validation labels are never used for optimization or model selection"
            )
            source_files = {Path(__file__).resolve(), Path(inspect.getfile(MSCN)).resolve(),
                            Path(inspect.getfile(MSCNAdapter)).resolve(), Path(inspect.getfile(type(encoder))).resolve()}
            registration = dict(schema=1, purpose="independent_baseline_training", config=asdict(config),
                selection=selection_desc,
                training_target="log1p(cardinality)", q_error="max(estimate,1)/max(truth,1), symmetric maximum",
                model_config=asdict(model.config), optimizer_defaults=optimizer.defaults,
                encoding_id=encoder.encoding_id, encoder_state_fingerprint=_hash(state), source_sha256=source_sha256,
                roles=role_summary, initial_weight_sha256=_weight_digest(model),
                torch_version=str(torch.__version__), numpy_version=np.__version__, device=str(device),
                input_provenance=input_provenance,
                source_files={str(path): digest(path) for path in sorted(source_files)})
            _write(output / "encoder-state.json", state)
            _write(output / "registration.json", registration)
            generator = torch.Generator().manual_seed(config.seed)
            target = torch.tensor([math.log1p(row["cardinality"]) for row in train], dtype=torch.float32, device=device)
            val_target_log = np.array([math.log(max(1.0, row["cardinality"])) for row in validation], dtype=np.float64)
            best_val_loss = float("inf")
            best_state = None
            selected_epoch = config.epochs
            no_improve = 0
            epochs_ran = 0
            with (output / "training.jsonl").open("x") as log:
                with torch.enable_grad():
                    model.train().requires_grad_(True)
                    for epoch in range(config.epochs):
                        epochs_ran = epoch + 1
                        model.train()
                        total, count = 0., 0
                        for indices in torch.randperm(len(train), generator=generator).split(config.batch_size):
                            chosen = indices.tolist()
                            optimizer.zero_grad(set_to_none=True)
                            predicted = model(*_batch([train_examples[i] for i in chosen], model.widths, device))[0]
                            y_batch = target[indices.to(device)]
                            if config.smooth_l1_beta > 0.0:
                                loss = torch.nn.functional.smooth_l1_loss(predicted, y_batch, beta=config.smooth_l1_beta)
                            else:
                                loss = torch.nn.functional.l1_loss(predicted, y_batch)
                            if not torch.isfinite(loss):
                                raise ValueError("MSCN training loss is nonfinite")
                            loss.backward()
                            if config.grad_clip > 0.0:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                            optimizer.step()
                            total += float(loss.detach()) * len(chosen)
                            count += len(chosen)
                        if scheduler is not None:
                            scheduler.step()
                        entry = {"epoch": epoch + 1, "train_mean_absolute_log1p_error": total / count}
                        if use_es:
                            val_pred = _predict(model, validation_examples, config.batch_size)
                            val_log_pred = np.log(np.maximum(1.0, val_pred))
                            val_mae = float(np.mean(np.abs(val_log_pred - val_target_log)))
                            entry["val_mean_absolute_log_error"] = val_mae
                            if val_mae + 1e-6 < best_val_loss:
                                best_val_loss = val_mae
                                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                                selected_epoch = epoch + 1
                                no_improve = 0
                            else:
                                no_improve += 1
                        log.write(json.dumps(entry) + "\n")
                        log.flush()
                        if use_es and no_improve >= config.early_stopping_patience:
                            break
            if use_es and best_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
            optimizer.zero_grad(set_to_none=True)
            model.eval().requires_grad_(False)
            frozen_digest = _weight_digest(model)
            train_prediction = _predict(model, train_examples, config.batch_size)
            validation_prediction = _predict(model, validation_examples, config.batch_size)
            payload = dict(format="mscn-doctor-v1", source_sha256=source_sha256,
                           config=asdict(model.config), state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            checkpoint = output / "baseline.pt"
            with checkpoint.open("xb") as stream:
                torch.save(payload, stream)
            adapter = MSCNAdapter(model)
            adapted = np.concatenate([adapter.predict_cardinalities(validation_examples[start:start + config.batch_size])
                                      for start in range(0, len(validation_examples), config.batch_size)])
            loaded = MSCNAdapter.from_checkpoint(checkpoint, encoding_id=encoder.encoding_id,
                                                  source_sha256=source_sha256, device=str(device))
            reloaded = np.concatenate([loaded.predict_cardinalities(validation_examples[start:start + config.batch_size])
                                       for start in range(0, len(validation_examples), config.batch_size)])
            native_delta = float(np.max(np.abs(adapted - validation_prediction)))
            reload_delta = float(np.max(np.abs(reloaded - validation_prediction)))
            if native_delta != 0 or reload_delta != 0:
                raise ValueError("frozen MSCN adapter or reload prediction differs")
            before = {name: value.detach().clone() for name, value in loaded.model.state_dict().items()}
            delta = torch.zeros_like(loaded.model.output.weight)
            delta.flatten()[0] = .01
            loaded.apply_delta("output", delta)
            loaded.rollback()
            exact_rollback = all(torch.equal(before[name], value) for name, value in loaded.model.state_dict().items())
            if not exact_rollback or _weight_digest(model) != frozen_digest:
                raise ValueError("frozen MSCN rollback or validation changed weights")
            report = dict(status="trained_and_frozen", registration_sha256=digest(output / "registration.json"),
                checkpoint_sha256=digest(checkpoint), encoding_id=encoder.encoding_id, source_sha256=source_sha256,
                train=role_summary["baseline_train"], validation=role_summary["baseline_validation"],
                train_q_error=_metrics(train, train_prediction), validation_q_error=_metrics(validation, validation_prediction),
                training_epochs=epochs_ran, selected_epoch=selected_epoch,
                selection="validation_early_stopping" if use_es else "fixed_final_epoch",
                log_max=log_max, training_cardinality_upper_bound=max(row["cardinality"] for row in train),
                validation_above_training_bound=sum(row["cardinality"] > max(item["cardinality"] for item in train)
                                                    for row in validation),
                frozen_weight_sha256=frozen_digest, requires_grad_enabled=any(p.requires_grad for p in model.parameters()),
                native_adapter_max_abs_diff=native_delta, checkpoint_reload_max_abs_diff=reload_delta,
                rollback_exact=exact_rollback, protected_labels_consumed=False,
                validation_labels_used_for_optimization=False,
                validation_labels_used_for_early_stopping=use_es,
                performance_scope="baseline prediction; surgery and PG plan audit remain separate")
            _write(output / "report.json", report)
            _write(output / "integrity.json", {path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()})
            return report
    except Exception as error:
        _write(output / "failed.json", dict(status="failed", error_type=type(error).__name__))
        raise


def _checked_file(spec, base):
    if not isinstance(spec, dict) or set(spec) != {"path", "sha256"}:
        raise ValueError("manifest files require a path and SHA-256")
    path = Path(spec["path"])
    path = (path if path.is_absolute() else base / path).resolve(strict=True)
    if digest(path) != spec["sha256"]:
        raise ValueError("manifest input fingerprint differs")
    return path


def train_from_manifest(manifest_path, output, *, device="cpu"):
    from wsp_card.adapters.mscn_features import JointMSCNFeatures
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != 1 or manifest.get("purpose") != "independent_mscn_baseline":
        raise ValueError("manifest must identify independent MSCN baseline training")
    files = {name: _checked_file(manifest[name], manifest_path.parent)
             for name in ("encoder_state", "train", "validation", "protected")}
    encoder = JointMSCNFeatures.from_state(json.loads(files["encoder_state"].read_text()))
    records = {name: json.loads(files[name].read_text()) for name in ("train", "validation", "protected")}
    provenance = dict(manifest_path=str(manifest_path), manifest_sha256=digest(manifest_path),
                      files={name: dict(path=str(path), sha256=digest(path)) for name, path in files.items()})
    return train_baseline(encoder, records["train"], records["validation"], records["protected"],
                          output, BaselineConfig(**manifest.get("config", {})), device=device,
                          input_provenance=provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    train_from_manifest(args.manifest, args.output, device=args.device)


if __name__ == "__main__":
    main()
