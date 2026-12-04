"""Run the local Day 2 controls, static weight edit and AdamW comparison."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cardest_doctor.adapters.price_adapter import PRICEAdapter as AdamWAdapter
from cardest_doctor.experiment import ExperimentConfig, _adamw
from cardest_doctor.framework.pg_audit import AuditError, _atomic_json, _physical, native_replay_method
from cardest_doctor.framework.pilot_client import PilotClient
from price.engine import load_checkpoint
from tools.wsp_pg_batch import _connection, _run
from wsp_card.adapters.price_adapter import PRICEAdapter
from wsp_card.core.honest_boundary import diagnose_cluster
from wsp_card.core.nullspace_ops import kv_delta, soft_nullspace, uncentered_covariance
from wsp_card.core.pg_judge import audit_workload
from wsp_card.runs.gate1_data import Gate1DataError, load_fit_data, load_judge_data


_HEAD = "final_linear2"


def _batches(rows: Sequence, batch_size: int):
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]


def _hash(path: Path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def _captures(adapter, examples, layers, batch_size):
    logits: dict[str, list[torch.Tensor]] = {layer: [] for layer in layers}
    logs, keys = [], []
    for batch in _batches(examples, batch_size):
        predicted, captured = adapter.forward_with_hooks(batch, layers)
        logs.append(predicted)
        for layer, capture in captured.items():
            output = capture["output"]
            if output.ndim == 3:
                output = output[:, 0]
            logits[layer].append(output.cpu())
            if layer == _HEAD:
                keys.append(capture["input"].cpu())
    return (np.concatenate(logs), {name: torch.cat(parts) for name, parts in logits.items()},
            torch.cat(keys) if keys else None)


def _predict(adapter, examples, batch_size):
    return np.concatenate([adapter.predict_cardinalities(rows) for rows in _batches(examples, batch_size)])


def _diagnose(adapter, support, controls, batch_size):
    rows = list(support.values())
    records = [row.record for row in rows]
    uids = [record.uid for record in records]
    index = {uid: i for i, uid in enumerate(uids)}
    examples = [row.example for row in rows]
    wide_layers = tuple(name for name in adapter.get_surgical_targets() if name != _HEAD)
    bottlenecks = tuple(adapter.get_patchable_bottlenecks())
    logs, outputs, head_keys = _captures(adapter, examples, (*wide_layers, *bottlenecks, _HEAD), batch_size)
    baseline = np.log(np.maximum(1.0, [row.baseline for row in rows]))
    if not np.allclose(logs, baseline, rtol=0, atol=3e-4):
        raise ValueError("live PRICE support logs differ from signed Day 1 evidence")
    by_uid = dict(zip(uids, logs, strict=True))
    activations = {name: dict(zip(uids, outputs[name], strict=True)) for name in wide_layers}
    layouts = {row.record.uid: row.layout for row in rows}

    def restore(name, pairs):
        predictions = []
        for part in _batches(pairs, batch_size):
            bad = [examples[index[pair.bad_uid]] for pair in part]
            replacement = torch.stack([outputs[name][index[pair.clean_uid]] for pair in part])
            result, _ = adapter.forward_with_hooks(bad, (), {name: lambda values: replacement.to(values)})
            predictions.extend(result)
        return predictions

    positive = [support[sid].record.uid for sid in controls.positive]
    negative_ids = {sid for pair in controls.negative for sid in (pair.left_id, pair.right_id)}
    negative = sorted(support[sid].record.uid for sid in negative_ids)

    def diagnose(name, members):
        return diagnose_cluster(
            name, members, records, by_uid, activations, bottlenecks=bottlenecks,
            restore_predictions=restore, alignment_layout_by_uid=layouts,
        )

    refused = diagnose("negative", negative)
    tested = diagnose("positive", positive)
    diagnostics = {"negative": refused.as_report(), "positive": tested.as_report()}
    eligible = tested
    if tested.reason_code == "NO_CLEAN_CONTROLS" and tested.pairs:
        paired = sorted({pair.bad_uid for pair in tested.pairs})
        eligible = diagnose("positive_with_complete_controls", paired)
        diagnostics["positive_with_complete_controls"] = eligible.as_report()
    edit = sorted({index[pair.bad_uid] for pair in eligible.pairs}) if eligible.decision == "GO" else []
    return diagnostics, head_keys, outputs[_HEAD], [index[uid] for uid in positive], edit


def _metrics(cards, truth):
    q = np.maximum(cards, 1.0) / np.maximum(truth, 1.0)
    return _quantiles(np.maximum(q, 1.0 / q))


def _quantiles(errors):
    return {"n": len(errors), **{f"p{p}": float(np.percentile(errors, p)) for p in (50, 90, 95, 99)},
            "max": float(np.max(errors))}


def _check_bounds(cards, rows):
    bounds = np.asarray([row.upper_bound for row in rows], dtype=np.float64)
    return int(np.count_nonzero(~np.isfinite(cards) | (cards < 0) | (cards > bounds)))


@torch.no_grad()
def _static_patch(adapter, fit, head_keys, head_outputs, edit, truth, bounds, batch_size):
    golden_examples = fit.golden_examples
    _, _, gold_keys = _captures(adapter, golden_examples, (_HEAD,), batch_size)
    multiplicities = torch.as_tensor(fit.golden_occurrences, dtype=torch.int64)
    anchors = gold_keys.double().repeat_interleave(multiplicities, dim=0).T
    keys = head_keys[edit].double().T
    native_truth = 1.0 + torch.log1p(torch.as_tensor(truth[edit], dtype=torch.float64))
    residual = native_truth.unsqueeze(0) - head_outputs[edit].double().T
    started = perf_counter()
    covariance = uncentered_covariance(anchors)
    spectrum = torch.linalg.eigvalsh(covariance)
    eigenvalues = spectrum[spectrum > spectrum[-1] * len(spectrum) * torch.finfo(spectrum.dtype).eps]
    if not len(eigenvalues):
        raise ValueError("Golden activations have zero covariance at the selected head")
    lam = float(torch.quantile(eigenvalues, 0.25))
    projector = soft_nullspace(covariance, lam)
    projected = projector @ keys
    mu = max(1e-10, float(projected.square().sum() / keys.shape[1]) * 1e-3)
    base = head_outputs[:, 0].double().numpy()
    ceilings = 1.0 + np.log1p(bounds)
    baseline_p99 = _metrics(np.expm1(base - 1.0), truth)["p99"]
    baseline_positive_p99 = _metrics(np.expm1(base[edit] - 1.0), truth[edit])["p99"]
    choices = []
    search = []
    for multiple in (1, 10, 100, 1000):
        ridge = multiple * mu
        raw_delta = kv_delta(keys, residual, projector, ridge)
        shift = (head_keys.double() @ raw_delta.T).squeeze(1).numpy()
        down, up = shift < 0.0, shift > 0.0
        lower_cap = np.min((base[down] - 1.0) / -shift[down], initial=1.0)
        upper_cap = np.min((ceilings[up] - base[up]) / shift[up], initial=1.0)
        cap = float(min(lower_cap, upper_cap))
        if cap <= 0.0:
            continue
        scale = 1.0 if cap == 1.0 else 0.90 * cap
        projected_cards = np.expm1(base + scale * shift - 1.0)
        all_p99 = _metrics(projected_cards, truth)["p99"]
        positive_p99 = _metrics(projected_cards[edit], truth[edit])["p99"]
        trial = {"mu": ridge, "scale": scale, "support_p99": all_p99, "edit_p99": positive_p99}
        search.append(trial)
        if positive_p99 < baseline_positive_p99:
            objective = (all_p99 / baseline_p99) * (positive_p99 / baseline_positive_p99)
            choices.append((objective, raw_delta * scale, trial))
    seconds = perf_counter() - started
    metadata = {"layer": _HEAD, "rank_limit": 1, "lambda": lam, "edit_queries": len(edit),
                "golden_distinct_intermediates": len(golden_examples),
                "golden_intermediate_occurrences": anchors.shape[1],
                "calibration_seconds": seconds, "calibration_device": str(anchors.device),
                "native_score": "1 + log1p(cardinality)", "support_ridge_trials": search}
    if not choices:
        return None, metadata
    _, delta, selected = min(choices, key=lambda trial: trial[0])
    metadata.update(selected)
    return delta, metadata


def fit_gate1(day1, checkpoint, output, *, device, batch_size, adamw_config):
    fit = load_fit_data(day1, checkpoint=checkpoint, operator_controls=True)
    checkpoint_sha = _hash(checkpoint)
    support = {sid: row for sid, row in fit.support.items() if row.table_count > 1}
    rows = list(support.values())
    truth = np.asarray([row.truth for row in rows], dtype=np.float64)
    adapter = PRICEAdapter.from_checkpoint(checkpoint, device=device)
    diagnostics, keys, logits, positive, edit = _diagnose(adapter, support, fit.controls, batch_size)
    report = {"schema": 1, "checkpoint_sha256": checkpoint_sha, "device": str(adapter.device),
              "manifest_sha256": _hash(day1 / "formal" / "manifest.json"), "batch_size": batch_size,
              "support_multi_table_statements": len(rows), "diagnostics": diagnostics,
              "support": {}, "artifacts": {}}
    truth_pos = truth[positive]
    baseline = np.asarray([row.baseline for row in rows])
    report["support"]["price"] = {"all": _metrics(baseline, truth),
                                  "positive": _metrics(baseline[positive], truth_pos)}
    print(json.dumps({name: {"decision": result["decision"], "reason_code": result["reason_code"]}
                      for name, result in diagnostics.items()}), flush=True)
    _atomic_json(output / "diagnostics.json", report)

    if diagnostics["negative"]["decision"] == "REJECT" and edit:
        bounds = np.asarray([row.upper_bound for row in rows], dtype=np.float64)
        delta, patch = _static_patch(adapter, fit, keys, logits, edit, truth, bounds, batch_size)
        if delta is not None:
            weight = adapter.get_surgical_targets()[_HEAD].weight.detach().clone()
            try:
                adapter.apply_delta(_HEAD, delta)
                candidate = _predict(adapter, [row.example for row in rows], batch_size)
            finally:
                adapter.rollback()
            if not torch.equal(adapter.get_surgical_targets()[_HEAD].weight, weight):
                raise RuntimeError("single-layer preview failed to roll back")
            violations = _check_bounds(candidate, rows)
            report["support"]["wsp"] = {"numeric_violations": violations, "all": _metrics(candidate, truth),
                                         "positive": _metrics(candidate[positive], truth_pos)}
            if not violations:
                patch_file = output / "wsp-head-patch.pt"
                torch.save({"layer": _HEAD, "delta": delta.float().cpu()}, patch_file)
                patch.update(bytes=patch_file.stat().st_size, static_inference=True)
                report["artifacts"]["wsp"] = _hash(patch_file)
        report["patch"] = patch
        print(json.dumps({"phase": "wsp_preview", "saved_for_judging": "wsp" in report["artifacts"],
                          "support": report["support"].get("wsp"), "fit": patch}), flush=True)

    # Only this independently cloned comparator enters the existing AdamW trainer.
    adamw_path = output / "adamw.pt"
    examples = [replace(row.example, cardinality=row.truth) for row in rows]
    comparator, training = _adamw(AdamWAdapter(adapter.model, device=device), examples, adamw_config, adamw_path)
    adamw = PRICEAdapter(comparator.model)
    cards = _predict(adamw, [row.example for row in rows], batch_size)
    report["support"]["adamw"] = {"numeric_violations": _check_bounds(cards, rows), "all": _metrics(cards, truth),
                                   "positive": _metrics(cards[positive], truth_pos)}
    report["adamw"] = {"config": asdict(adamw_config), **training}
    report["artifacts"]["adamw"] = _hash(adamw_path)
    if _hash(checkpoint) != checkpoint_sha:
        raise RuntimeError("official checkpoint changed during the experiment")
    _atomic_json(output / "fit.json", report)
    return report


def _expected_deployment(day1, database):
    if database == "imdb":
        path = day1 / "truth-imdb" / "shared-pg-native-capacity.json"
        return json.loads(path.read_bytes())["native_deployment"]["deployment_manifest_sha256"]
    path = day1 / "formal-verification.json"
    return json.loads(path.read_bytes())["engine_manifest_sha256"]


def _check_judge_deployment(day1, database, manifest, config, engine_preflight):
    expected = _expected_deployment(day1, database)
    live = _hash(manifest)
    if live == expected:
        return None
    if database in {"baseball", "hockey"} and engine_preflight is not None:
        directory = Path(engine_preflight).parent
        receipt = json.loads(Path(engine_preflight).read_bytes())
        parent_dir = day1.parent / "pg13-parallel-replay-r2"
        parent_path = parent_dir / "native-preflight.json"
        signed = json.loads((day1 / "formal-verification.json").read_bytes())
        clone = directory / "snapshot-clone.json"
        engine = json.loads(Path(manifest).read_bytes())
        parent = json.loads(parent_path.read_bytes())
        previous = parent["databases"][database]
        current = receipt.get("databases", {}).get(database, {})
        if (live != "6f55cc8486e7082c0029cde27db8dc62c0b599fb8a0f11077f7339c6cdac6bd4"
                or engine.get("build_attestation", {}).get("parent_manifest_sha256") != expected
                or parent["engine_manifest_sha256"] != expected
                or not _hash(parent_path) == signed["engine_preflight_sha256"] == receipt.get("parent_native_preflight_sha256")
                or receipt.get("engine_manifest_sha256") != live or receipt.get("status") != "ready"
                or receipt.get("native_v7_capability") is not True or receipt.get("v6_catalog_guc_parity") is not True
                or receipt.get("snapshot_clone_sha256") != _hash(clone)
                or Path(json.loads(clone.read_bytes())["source_data"]).resolve() != (day1 / "pg/data").resolve()
                or (receipt.get("pg_host"), receipt.get("pg_port"), receipt.get("pg_user"))
                != (config.db_host, config.db_port, config.db_user)
                or current.get("planner_gucs_sha256_with_v6_transport") != previous["planner_gucs_sha256"]
                or any(current.get(k) != previous[k] for k in ("relation_catalog_sha256", "statistics_catalog_sha256"))
                or _hash(directory / "v6-v7-dev-parity.json") !=
                "97e9b8abfb89c92cf822481d57af1f946752ca13c01856de2cb796e20f7b083e"):
            raise ValueError("Sports V7 engine, snapshot, endpoint or signed parent differs from its parity receipt")
        return _hash(engine_preflight)
    if database != "imdb" or engine_preflight is None:
        raise ValueError("selected engine differs from the attested Day 1 deployment")
    preflight = json.loads(engine_preflight.read_bytes())
    clone = engine_preflight.with_name("snapshot-clone.json")
    if (preflight.get("status") != "ready" or preflight.get("database") != database
            or preflight.get("source_identity_matches") is not True or preflight.get("native_v7_capability") is not True
            or preflight.get("source_engine_manifest_sha256") != expected
            or preflight.get("engine_manifest_sha256") != live
            or preflight.get("snapshot_clone_sha256") != _hash(clone)
            or (preflight.get("pg_host"), preflight.get("pg_port"), preflight.get("pg_user"))
            != (config.db_host, config.db_port, config.db_user)):
        raise ValueError("the IMDB replay upgrade is missing native engine, snapshot or endpoint parity")
    return _hash(engine_preflight)


def _golden_regression_bounds(config, items):
    """Use identical physical selections to decide regression where exact P-error is unavailable."""
    full, same, unknown, regressions = 0, 0, 0, 0
    with closing(PilotClient(config)) as client:
        for item in items:
            try:
                result = audit_workload(client, [item])
            except AuditError as error:
                if str(error) != "all fixed-plan attempts changed the selected physical plan":
                    raise
                plans = []
                for cards in (item.baseline, item.candidate):
                    selected = _physical(client.explain(item.sql, cards)["Plan"])
                    repeated = _physical(client.explain(item.sql, cards)["Plan"])
                    if selected != repeated:
                        raise AuditError("Golden plan selection did not repeat") from None
                    plans.append(selected)
                if plans[0] == plans[1]:
                    same += 1
                else:
                    unknown += 1
            else:
                full += 1
                regressions += result.private_rows[0]["plan_regressed"]
    return {"queries": len(items), "exact_fixed_cost_audits": full,
            "zero_regression_by_identical_selection": same, "unresolved_different_selections": unknown,
            "plan_regression_count_min": regressions, "plan_regression_count_max": regressions + unknown}


def _audit_arm(config, items, workers):
    expected = len(items)
    started = perf_counter()
    public, _, deployment, _ = _run(config, items, workers)
    if public["status"] != "verified" and public.get("failure_stage") == "audit":
        diagnostic, _, _, _ = _run(config, items, 1, diagnose_replays=True)
        public["replay_diagnostics"] = {
            key: diagnostic[key] for key in ("verified_items", "rejected_items", "replay_refusals",
                                             "unattempted_items", "sql_statement_timeouts") if key in diagnostic
        }
        if (items[0].split == "golden" and diagnostic.get("replay_refusals", 0) > 0
                and diagnostic.get("unattempted_items") == 0):
            public["golden_regression_only"] = _golden_regression_bounds(config, items)
    public.update(expected_items=expected, wall_seconds=perf_counter() - started,
                  method=native_replay_method(deployment))
    return public


def _root_errors(items):
    ratios = np.asarray([max(1.0, row.candidate[row.root_key]) / max(1, row.truth[row.root_key])
                         for row in items])
    return np.maximum(ratios, 1.0 / ratios)


@torch.no_grad()
def _apply_surgery_artifact(adapter, artifact):
    patch = torch.load(artifact, map_location="cpu", weights_only=True)
    if not isinstance(patch, dict):
        raise ValueError("expected a surgery artifact dictionary")
    keys = set(patch)
    if keys == {"layer", "delta"}:
        delta = patch["delta"]
    elif keys == {"layer", "left", "right"}:
        left, right = patch["left"], patch["right"]
        if (not all(isinstance(factor, torch.Tensor) and factor.is_floating_point() and factor.ndim == 2
                    and torch.isfinite(factor).all() for factor in (left, right))
                or left.shape[1] != right.shape[0]
                or not 0 < left.shape[1] <= min(left.shape[0], right.shape[1])):
            raise ValueError("invalid low-rank surgery artifact")
        delta = left.double() @ right.double()
    else:
        raise ValueError("unexpected surgery artifact fields")
    adapter.apply_delta(patch["layer"], delta)


def judge_gate1(day1, checkpoint, output, *, database, device, batch_size, workers, engine_preflight=None):
    fit = json.loads((output / "fit.json").read_bytes())
    if fit["checkpoint_sha256"] != _hash(checkpoint) or fit["manifest_sha256"] != _hash(day1 / "formal" / "manifest.json"):
        raise ValueError("judge requires the same signed Day 1 workload and checkpoint as fit")
    manifest = Path(os.environ["DOCTOR_PG_ENGINE_MANIFEST"])
    config = _connection(120_000)
    if config.db != database:
        raise ValueError("PGDATABASE differs from the nominated judge database")
    preflight_sha = _check_judge_deployment(day1, database, manifest, config, engine_preflight)
    role = "val_judge" if database == "baseball" else "golden"
    data = load_judge_data(day1, checkpoint=checkpoint)
    audits = {}
    golden_errors = {}
    baseline_items = data.baseline_items(role, database)
    audits["price"] = {kind: {"q_error": _quantiles(_root_errors(items))}
                       for kind in ("root", "subquery")
                       if (items := [row for row in baseline_items if row.kind == kind])}
    if role == "golden":
        golden_errors["price"] = _root_errors(baseline_items).tolist()
    patch_name = fit.get("patch", {}).get("file", "wsp-head-patch.pt")
    if patch_name not in ("wsp-head-patch.pt", "wsp-local-patch.pt"):
        raise ValueError("unexpected surgery artifact name")
    for arm, filename in (("wsp", patch_name), ("adamw", "adamw.pt")):
        if arm not in fit["artifacts"]:
            audits[arm] = {"status": "blocked_by_fit"}
            continue
        artifact = output / filename
        if _hash(artifact) != fit["artifacts"][arm]:
            raise ValueError("judge candidate differs from the fit receipt")
        if arm == "wsp":
            adapter = PRICEAdapter.from_checkpoint(checkpoint, device=device)
            _apply_surgery_artifact(adapter, artifact)
        else:
            adapter = PRICEAdapter(load_checkpoint(artifact, device=device))
        try:
            try:
                items = data.candidate_items(role, database, adapter.predict_cardinalities, batch_size=batch_size)
            except Gate1DataError as error:
                audits[arm] = {"status": "candidate_rejected", "reason": str(error)}
                continue
            if role == "golden":
                golden_errors[arm] = _root_errors(items).tolist()
            audits[arm] = {}
            for kind in ("root", "subquery"):
                selected = [row for row in items if row.kind == kind]
                if selected:
                    audit = _audit_arm(config, selected, workers)
                    audits[arm][kind] = {"q_error": _quantiles(_root_errors(selected)), "postgres": audit}
                    print(json.dumps({"database": database, "arm": arm, "kind": kind, "status": audit["status"],
                                      "queries": len(selected)}), flush=True)
        finally:
            adapter.rollback()
    for kind, evidence in audits["price"].items():
        compared = [audits[arm].get(kind, {}).get("postgres", {}) for arm in ("wsp", "adamw")]
        observed = next((audit for audit in compared if audit.get("status") == "verified"), None)
        if observed:
            cost = observed["groups"][role][kind]["p_error"]["baseline"]
            evidence.update(p_error=cost, postgres_status="verified_in_paired_audit")
        else:
            evidence["postgres"] = _audit_arm(config, [row for row in baseline_items if row.kind == kind], workers)
    report = {"schema": 1, "role": role, "database": database, "audits": audits,
              "input_manifest_sha256": fit["manifest_sha256"], "engine_manifest_sha256": _hash(manifest),
              "fit_receipt_sha256": _hash(output / "fit.json")}
    if preflight_sha is not None:
        report["engine_preflight_sha256"] = preflight_sha
    if golden_errors:
        _atomic_json(output / f"golden-errors-{database}.json", golden_errors)
        report["golden_error_receipt_sha256"] = _hash(output / f"golden-errors-{database}.json")
    _atomic_json(output / f"judge-{database}.json", report)
    return report


def summarize_gate1(output):
    fit_path = output / "fit.json"
    fit = json.loads(fit_path.read_bytes())
    audit = {}
    for database in ("baseball", "hockey", "imdb"):
        receipt = output / f"judge-{database}.json"
        value = json.loads(receipt.read_bytes())
        if value["fit_receipt_sha256"] != _hash(fit_path) or value["database"] != database:
            raise ValueError("judge receipt and fit differ")
        audit[database] = value

    golden = {}
    by_database = {}
    for database in ("hockey", "imdb"):
        error_path = output / f"golden-errors-{database}.json"
        if _hash(error_path) != audit[database]["golden_error_receipt_sha256"]:
            raise ValueError("Golden Q-error input differs from the judge receipt")
        by_database[database] = json.loads(error_path.read_bytes())
    golden["price"] = {"q_error": _quantiles(by_database["hockey"]["price"] + by_database["imdb"]["price"])}
    for arm in ("wsp", "adamw"):
        roots = [audit[db]["audits"][arm].get("root", {}).get("postgres", {}) for db in ("hockey", "imdb")]
        errors = [by_database[db].get(arm, ()) for db in ("hockey", "imdb")]
        arm_summary = {"by_database": {}}
        covered, minimum, maximum = 0, 0, 0
        for database, root in zip(("hockey", "imdb"), roots, strict=True):
            if root.get("status") == "verified":
                group = root["groups"]["golden"]["root"]
                arm_summary["by_database"][database] = {
                    "status": "verified", "queries": group["queries"], "plan_regressions": group["plan_regressions"],
                    "rate": group["plan_regressions"] / group["queries"],
                }
                covered += group["queries"]
                minimum += group["plan_regressions"]
                maximum += group["plan_regressions"]
            else:
                proof = root.get("golden_regression_only")
                arm_summary["by_database"][database] = {"status": root.get("status", "unavailable"),
                                                        "diagnostics": root.get("replay_diagnostics"),
                                                        "plan_regression_bounds": proof}
                if proof:
                    covered += proof["queries"]
                    minimum += proof["plan_regression_count_min"]
                    maximum += proof["plan_regression_count_max"]
        if all(errors):
            combined = list(errors[0]) + list(errors[1])
            arm_summary["q_error"] = _quantiles(combined)
        if covered:
            arm_summary.update(comparison_queries=covered, plan_regression_count_min=minimum,
                               plan_regression_count_max=maximum)
        if covered == 700 and minimum == maximum:
            if arm_summary.get("q_error", {}).get("n") != covered:
                raise ValueError("Golden errors differ from audited query coverage")
            arm_summary.update(queries=covered, plan_regressions=minimum, rate=minimum / covered)
        golden[arm] = arm_summary
    positive = fit["support"]
    lower_support = ("wsp" in positive and positive["wsp"]["positive"]["p99"] < positive["price"]["positive"]["p99"])
    validation = audit["baseball"]["audits"]
    wsp_val = validation["wsp"].get("subquery", {})
    baseball_pg = wsp_val.get("postgres", {})
    lower_val = (baseball_pg.get("status") == "verified"
                 and wsp_val["q_error"]["p99"] < validation["price"]["subquery"]["q_error"]["p99"])
    validation_complete = all(
        (checked := validation[arm].get(kind, {}).get("postgres", {})).get("status") == "verified"
        and checked["verified_items"] == 600 and checked["sql_statement_timeouts"] == 0
        and checked["discovery_callback_timeouts"] == 0
        for arm in ("wsp", "adamw") for kind in ("root", "subquery")
    )
    checks = {
        "negative_refused": fit["diagnostics"]["negative"]["reason_code"] == "INPUT_FEATURE_BLINDSPOT",
        "positive_received_permission": (
            fit["diagnostics"].get("positive_with_complete_controls", fit["diagnostics"]["positive"])["decision"] == "GO"
        ),
        "positive_support_p99_lower": lower_support,
        "validation_root_and_subquery_audits_complete": validation_complete,
        "validation_subquery_p99_lower": lower_val,
        "golden_regression_under_one_percent_and_below_adamw": (
            golden["wsp"].get("queries") == golden["adamw"].get("queries") == 700
            and golden["wsp"]["rate"] < min(0.01, golden["adamw"]["rate"])
        ),
        "golden_fixed_plan_p_error_complete": all(
            golden[arm]["by_database"][db]["status"] == "verified"
            for arm in ("wsp", "adamw") for db in ("hockey", "imdb")
        ),
        "golden_p50_at_most_one_percent_worse": (
            golden["wsp"].get("q_error", {}).get("n") == 700
            and golden["wsp"]["q_error"]["p50"] <= 1.01 * golden["price"]["q_error"]["p50"]
        ),
        "static_patch_under_500_kb": 0 < fit.get("patch", {}).get("bytes", 0) < 500_000,
    }
    report = {"schema": 1, "status": "passed" if all(checks.values()) else "not_passed", "checks": checks,
              "diagnostics": fit["diagnostics"], "support": positive, "golden": golden,
              "val_judge": validation, "audit_receipts": {db: _hash(output / f"judge-{db}.json") for db in audit}}
    _atomic_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day1", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--judge", choices=("baseball", "hockey", "imdb"))
    parser.add_argument("--engine-preflight", type=Path)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.workers) < 1:
        parser.error("threads, workers and batch size must be positive")
    if args.judge and args.summarize:
        parser.error("choose one judge phase")
    if args.engine_preflight and args.judge != "imdb":
        parser.error("the replay upgrade preflight is only used by the IMDB judge")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    os.umask(0o077)
    if args.summarize:
        result = summarize_gate1(args.output)
        print(json.dumps({"status": result["status"], "checks": result["checks"]}), flush=True)
        if result["status"] != "passed":
            raise SystemExit(1)
    elif args.judge:
        judge_gate1(args.day1, args.checkpoint, args.output, database=args.judge, device=args.device,
                    batch_size=args.batch_size, workers=args.workers, engine_preflight=args.engine_preflight)
    else:
        args.output.mkdir(mode=0o700, parents=True)
        result = fit_gate1(args.day1, args.checkpoint, args.output, device=args.device, batch_size=args.batch_size,
                           adamw_config=ExperimentConfig())
        print(json.dumps({"status": "fit_complete", "diagnostics": result["diagnostics"],
                          "receipt": str(args.output / "fit.json")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
