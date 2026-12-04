"""Prepare, rehearse, and execute the signed Day 6 final evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import os
from tempfile import NamedTemporaryFile

import torch

from wsp_card.adapters import PRICEAdapter
from wsp_card.runs.gate1_data import Gate1DataError, _check, _digest, _manifest, _private, _read_json, load_fit_data
from wsp_card.runs.gate2_3_run_doctor import _route


_METHODS = ("price", "day5", "adamw", "no_soft_nullspace", "fixed_wsp")
_INDEPENDENT_RULES = {
    "domain": "baseball", "relations_per_root": 5, "roots": 600, "distinct_proper_subqueries": 600,
    "sampling_seed": 20261204,
    "golden_hockey": 500, "golden_imdb": 200, "exact_native_coverage_required": True,
    "primary": "standalone_subquery.q_error.candidate.p99 strictly below all four baselines",
    "root_p99": "report root Q and exact native P; require both no worse than PRICE",
    "golden": "zero native regressions and median Q-error ratio <= 1.01",
    "diagnosis": "signed positive GO and negative INPUT_FEATURE_BLINDSPOT using local shared-shift diagnosis",
    "lambda_multipliers": [0.1, 0.3, 1.0, 3.0, 10.0],
    "ablation": "identity in place of all soft projections in both fitted layers",
}


def _write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _artifact(path, *, kind, name=None):
    if kind != "original":
        _private(path)
    return {"file": name or str(path), "sha256": _digest(path), "bytes": path.stat().st_size, "kind": kind}


def _relative_file(directory, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("signed receipt contains a file outside its published directory")
    return directory / path


def _published_inputs(args):
    formal, manifest, manifest_sha256, _ = _manifest(args.day1, args.checkpoint, None)
    independent = getattr(args, "new_holdout", None) is not None
    inputs = ["support.sqlite", "val_judge.sqlite", "golden.sqlite"]
    if not independent:
        inputs.append("frozen_test.sqlite.cms")
    for name in inputs:
        artifact = formal / name
        _private(artifact)
        _check(artifact, manifest["selected_artifact_sha256"][name])

    report = _read_json(args.day5)
    sessions = report.get("sessions", {})
    if (report.get("status") != "passed" or report.get("scope") != "day5_deepseek"
            or report.get("live_native_verified") is not True
            or report.get("official_checkpoint_unchanged") is not True
            or report.get("manifest_sha256") != manifest_sha256
            or report.get("checkpoint_sha256") != manifest["checkpoint_sha256"]
            or set(sessions) != {"negative", "positive"}):
        raise ValueError("Day 5 report does not attest both roles on the signed model and cohort")
    for entry in sessions.values():
        checks = entry["assessment"]["checks"]
        if (entry["assessment"]["status"] != "passed" or not checks
                or any(flag is not True for flag in checks.values())
                or entry.get("clean_weights_restored") is not True):
            raise ValueError("Day 5 evidence contains an incomplete role or rollback")
        _check(_relative_file(args.day5.parent, entry["trace"]), entry["trace_sha256"])
    positive = sessions["positive"]
    patch = _relative_file(args.day5.parent, positive["patch"])
    trace = _relative_file(args.day5.parent, positive["trace"])
    finish = json.loads(trace.read_bytes().splitlines()[-1])
    _check(patch, finish["patch_sha256"])
    if finish.get("status") != "committed" or not 0 < patch.stat().st_size == finish["patch_bytes"] < 500_000:
        raise ValueError("Day 5 static patch differs from the commit receipt")

    fit = _read_json(args.adamw_approval / "fit.json")
    acceptance = _read_json(args.adamw_approval / "report.json")
    if (acceptance.get("status") != "passed" or fit.get("manifest_sha256") != manifest_sha256
            or fit.get("checkpoint_sha256") != manifest["checkpoint_sha256"]):
        raise ValueError("AdamW provenance differs from the signed model and cohort")
    adamw = args.adamw_approval / "adamw.pt"
    _check(adamw, fit["artifacts"]["adamw"])
    bindings = {
        "manifest_sha256": manifest_sha256,
        "ciphertext_sha256": manifest["selected_artifact_sha256"]["frozen_test.sqlite.cms"],
        "day5_report_sha256": _digest(args.day5),
        "roles": {role: values["roots"] for role, values in manifest["role_counts"].items()},
        "arms": {
            "price": _artifact(args.checkpoint, kind="original"),
            "day5": _artifact(patch, kind="factors"),
            "adamw": _artifact(adamw, kind="state"),
        },
    }
    if independent:
        del bindings["ciphertext_sha256"]
        if not report.get("protocol", {}).get("two_rounds") or not report["protocol"].get("balanced"):
            raise ValueError("independent holdout requires the upgraded approved trial")
        engines = {name: _digest(path / "replay-engine.json")
                   for name, path in (("sports", args.sports_runtime), ("imdb", args.imdb_runtime))}
        if (len(set(engines.values())) != 1 or engines != report["protocol"].get("routes")
                or engines["sports"] != "6f55cc8486e7082c0029cde27db8dc62c0b599fb8a0f11077f7339c6cdac6bd4"):
            raise ValueError("independent blind trial requires the unified, attested V7 judges")
        bindings.update(acceptance=_INDEPENDENT_RULES, engine_sha256=engines["sports"])
    return bindings


def _inputs(args):
    bound = {name: str(getattr(args, name)) for name in (
        "day1", "checkpoint", "day5", "adamw_approval", "sports_runtime", "imdb_runtime",
    )}
    if getattr(args, "new_holdout", None) is not None:
        bound["new_holdout"] = str(args.new_holdout)
    return bound


def _write_delta(directory, name, layer, delta):
    path = directory / name
    with path.open("xb") as stream:
        torch.save({"layer": layer, "delta": delta.detach().cpu()}, stream)
    return _artifact(path, kind="delta", name=name)


def _sources(independent=False):
    here = Path(__file__).resolve().parent
    modules = [*sorted(here.glob("gate3*.py")), here / "gate1_data.py",
               here.parent / "core/pg_judge.py", here.parent / "agent/judge_session.py"]
    if independent:
        package = here.parent
        modules = list(package.rglob("*.py")) + list((package.parent / "price").rglob("*.py"))
        modules.extend((package.parent / "tools").glob("wsp*.py"))
        modules.extend((package.parent / "cardest_doctor").rglob("*.py"))
        return {str(m.relative_to(package.parent)): _digest(m) for m in sorted(modules)}
    return {module.name: _digest(module) for module in modules}


@torch.no_grad()
def prepare(args):
    """Freeze all comparison artifacts while the test role is still encrypted."""
    from wsp_card.runs.gate3_baselines import prepare_fixed_wsp
    from wsp_card.runs.gate3_day5_replay import replay_day5

    plan = _published_inputs(args)
    args.output.mkdir(mode=0o700, parents=True)
    adapter = PRICEAdapter.from_checkpoint(args.checkpoint, device=args.device)
    fit = load_fit_data(args.day1, checkpoint=args.checkpoint)
    fixed_dir = args.output / "fixed"
    fixed = prepare_fixed_wsp(fit, adapter, fixed_dir, batch_size=args.batch_size)
    fixed_path = _relative_file(fixed_dir, fixed["artifact"]["file"])
    _check(fixed_path, fixed["artifact"]["sha256"])
    plan["arms"]["fixed_wsp"] = _artifact(fixed_path, kind="factors", name=str(fixed_path.relative_to(args.output)))
    independent = getattr(args, "new_holdout", None) is not None
    if independent:
        from wsp_card.runs.gate3_day5_replay import replay_balanced
        variants, receipt = replay_balanced(args.day1, args.checkpoint, args.day5, device=args.device)
        plan["lambda_sweep"] = {}
        for scale, payload in variants.items():
            if scale == 1.0:
                plan["lambda_sweep"]["1.0"] = plan["arms"]["day5"]
                continue
            name = "no-soft-nullspace.pt" if scale is None else f"lambda-{scale:g}.pt"
            with (args.output / name).open("xb") as f:
                f.write(payload)
            arm = _artifact(args.output / name, kind="factors", name=name)
            if scale is None:
                plan["arms"]["no_soft_nullspace"] = arm
            else:
                plan["lambda_sweep"][str(scale)] = arm
    else:
        replay = replay_day5(args.day1, args.checkpoint, args.day5, device=args.device)
        receipt = replay.receipt
        plan["arms"]["no_soft_nullspace"] = _write_delta(args.output, "no-soft-nullspace.pt", replay.layer, replay.ablation)
        plan["lambda_sweep"] = {
            str(value): _write_delta(args.output, f"lambda-{value:g}.pt", replay.layer, delta)
            for value, delta in sorted(replay.sweep.items())}
    plan.update(status="prepared", inputs=_inputs(args), sources=_sources(independent), fixed_wsp=fixed,
                replay=receipt, device=args.device, batch_size=args.batch_size,
                timeout_ms=args.timeout_ms)
    for arm in _METHODS:
        _adapter(args, plan["arms"][arm])
    _write_json(args.output / "precommit.json", plan)
    return plan


def _verified_plan(args):
    path = args.output / "precommit.json"
    _private(path)
    plan = _read_json(path)
    current = _published_inputs(args)
    independent = getattr(args, "new_holdout", None) is not None
    if (plan["status"] != "prepared" or plan["inputs"] != _inputs(args) or plan["sources"] != _sources(independent)
            or plan["device"] != args.device or plan["batch_size"] != args.batch_size
            or plan["timeout_ms"] != args.timeout_ms or set(plan["arms"]) != set(_METHODS)
            or any(plan[key] != current[key] for key in current if key != "arms")
            or any(plan["arms"][name] != entry for name, entry in current["arms"].items())):
        raise ValueError("prepared Day 6 inputs or evaluator differ from the frozen configuration")
    for artifact in (*plan["arms"].values(), *plan["lambda_sweep"].values()):
        artifact_path = _path(args, artifact)
        if artifact["kind"] != "original":
            _private(artifact_path)
        _check(artifact_path, artifact["sha256"])
        if artifact_path.stat().st_size != artifact["bytes"]:
            raise ValueError("prepared Day 6 artifact size changed")
    return plan


def _path(args, receipt):
    path = Path(receipt["file"])
    return path if path.is_absolute() else _relative_file(args.output, path)


@torch.no_grad()
def _adapter(args, receipt):
    path = _path(args, receipt)
    kind = receipt["kind"]
    if kind in {"original", "state"}:
        return PRICEAdapter.from_checkpoint(path, device=args.device)
    adapter = PRICEAdapter.from_checkpoint(args.checkpoint, device=args.device)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "factors" and isinstance(payload, dict) and payload.get("schema") == 2:
        entries = payload.get("layers")
        if (set(payload) != {"schema", "layers"} or not isinstance(entries, dict) or not 1 <= len(entries) <= 4
                or path.stat().st_size >= 500_000):
            raise ValueError("invalid multilayer static patch")
        targets = adapter.get_surgical_targets()
        for name, part in entries.items():
            if name not in targets or not isinstance(part, dict) or set(part) != {"left", "right", "rank"}:
                raise ValueError("invalid multilayer patch entry")
            left, right, rank = part["left"], part["right"], part["rank"]
            shape = targets[name].weight.shape
            if (type(rank) is not int or not 0 < rank <= min(shape) or not isinstance(left, torch.Tensor)
                    or not isinstance(right, torch.Tensor) or not left.is_floating_point() or left.dtype != right.dtype
                    or left.shape != (shape[0], rank) or right.shape != (rank, shape[1])):
                raise ValueError("invalid multilayer factor rank or shape")
            delta = left @ right
            if not torch.isfinite(delta).all() or not torch.any(delta):
                raise ValueError("invalid multilayer update")
            adapter.apply_delta(name, delta)
        return adapter
    expected = {"layer", "left", "right"} if kind == "factors" else {"layer", "delta"}
    if kind not in {"factors", "delta"} or not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError("prepared candidate is missing its static tensor representation")
    delta = payload["left"] @ payload["right"] if kind == "factors" else payload["delta"]
    target = adapter.get_surgical_targets().get(payload["layer"])
    if (target is None or delta.shape != target.weight.shape or not delta.is_floating_point()
            or not torch.isfinite(delta).all() or not torch.any(delta)):
        raise ValueError("prepared static update does not match a finite model weight")
    adapter.apply_delta(payload["layer"], delta)
    return adapter


def _native_inputs(args):
    from wsp_card.runs.gate3_judge import build_final_auditor

    routes = {name: _route(args.sports_runtime, name, args.timeout_ms) for name in ("baseball", "hockey")}
    routes["imdb"] = _route(args.imdb_runtime, "imdb", args.timeout_ms)
    return build_final_auditor(args.day1, routes, verify_live=True)


def _evaluate(args, data, variants, directory, precommit_sha256):
    results = {}
    for name, receipt in variants.items():
        partial = directory / f"{name}.json"
        binding = {"precommit_sha256": precommit_sha256, "role": data.role, "artifact_sha256": receipt["sha256"]}
        if partial.exists():
            _private(partial)
            prior = _read_json(partial)
            if prior["binding"] != binding:
                raise ValueError("completed evaluation arm is bound to a different configuration")
            results[name] = prior["result"]
            print(json.dumps({"event": "reused_receipt", "arm": name}), flush=True)
            continue
        print(json.dumps({"event": "evaluating", "arm": name}), flush=True)
        adapter = _adapter(args, receipt)
        predict = None if receipt["kind"] == "original" else adapter.predict_cardinalities
        result = data.evaluate(predict, batch_size=args.batch_size,
                               patch_bytes=receipt["bytes"] if receipt["kind"] == "factors" else None)
        _write_json(partial, {"binding": binding, "result": result})
        results[name] = result
        print(json.dumps({"event": "evaluated", "arm": name, "status": result["status"]}), flush=True)
    return results


def _marker(path, precommit, rehearsal):
    """Keep one exclusive, durable start record for the frozen Day 1 split."""
    _write_json(path, {
        "precommit_sha256": _digest(precommit), "rehearsal_sha256": _digest(rehearsal),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    })


def _complete(arms, sweep):
    return all(result.get("status") == "verified" for result in (*arms.values(), *sweep.values()))


def _acceptance(report):
    arms = report["arms"]
    main = arms["day5"]
    price = arms["price"]
    def p99(arm, group, metric):
        quantiles = arm[group].get(metric)
        return quantiles["candidate"]["p99"] if quantiles else None
    primary = p99(main, "standalone_subquery", "q_error")
    rivals = [p99(arms[k], "standalone_subquery", "q_error") for k in _METHODS if k != "day5"]
    root_p = p99(main, "root", "p_error")
    price_root_p = p99(price, "root", "p_error")
    checks = {
        "all_exact_replays": _complete(arms, report["lambda_sweep"]),
        "standalone_q_p99_wins": primary is not None and all(r is not None and primary < r for r in rivals),
        "root_p_p99_safe": root_p is not None and price_root_p is not None and root_p <= price_root_p,
        "root_q_p99_safe": p99(main, "root", "q_error") <= p99(price, "root", "q_error"),
        "golden_safe": main["golden"]["plan_regressions"] == 0 and main["golden"]["safety"]["p50_ratio"] <= 1.01,
        "signed_diagnosis_correct": report.get("controls", {}).get("cohort_accuracy") == 1.0,
    }
    return {"passed": all(checks.values()), "checks": checks}


@torch.no_grad()
def evaluate(args, *, frozen):
    from wsp_card.runs.gate3_judge import load_final_judge_data

    plan = _verified_plan(args)
    precommit = args.output / "precommit.json"
    rehearsal = args.output / "rehearsal.json"
    independent = getattr(args, "new_holdout", None) is not None
    marker = args.day1.parent / ("day6-balanced-baseball-five-started.json" if independent else "day6-final-started.json")
    if marker.exists() or marker.is_symlink():
        raise ValueError("this signed frozen cohort already has a Day 6 start record")
    if not frozen and rehearsal.exists():
        raise ValueError("the prepared configuration already has a rehearsal receipt")
    if frozen:
        previous = _read_json(rehearsal)
        if (previous["status"] != "rehearsed" or previous["precommit_sha256"] != _digest(precommit)
                or set(previous["arms"]) != set(_METHODS)
                or set(previous["lambda_sweep"]) != set(plan["lambda_sweep"])
                or not _complete(previous["arms"], previous["lambda_sweep"])):
            raise ValueError("complete matching validation and Golden rehearsal is required")
    precommit_sha256 = _digest(precommit)
    parts = args.output / ("final-parts" if frozen else "rehearsal-parts")
    parts.mkdir(mode=0o700, exist_ok=True)
    _private(parts, directory=True)
    open_client = _native_inputs(args)
    release = {}
    if frozen and independent:
        from tools.wsp_day6_holdout import verify_export, verify_preparation
        lock = args.registration_sha256
        verify_preparation(args.new_holdout, args.output, args.checkpoint, args.day1, lock)
        _, _, holdout_hash, _ = verify_export(args.day1, args.new_holdout, args.checkpoint, lock)
        release = {"independent_export": args.new_holdout, "lock_sha256": lock}
        _write_json(marker, {"precommit_sha256": precommit_sha256, "rehearsal_sha256": _digest(rehearsal),
                             "registration_sha256": lock, "holdout_manifest_sha256": holdout_hash,
                             "started_at_utc": datetime.now(timezone.utc).isoformat()})
    elif frozen:
        _marker(marker, precommit, rehearsal)
    data = load_final_judge_data(args.day1, checkpoint=args.checkpoint, open_client=open_client, frozen=frozen, **release)
    arms = _evaluate(args, data, plan["arms"], parts, precommit_sha256)
    sweep_artifacts = dict(plan["lambda_sweep"])
    shared_lambda = str(plan["replay"]["approved_lambda"])
    reuse_approved = plan["replay"]["replay_bitwise_float32_match"] is True
    if reuse_approved:
        sweep_artifacts.pop(shared_lambda)
    sweep = _evaluate(args, data, sweep_artifacts, parts, precommit_sha256)
    if reuse_approved:
        sweep[shared_lambda] = arms["day5"]
    complete = _complete(arms, sweep)
    report = {
        "status": ("measured" if frozen else "rehearsed") if complete else "incomplete",
        "scope": "frozen_test" if frozen else "val_judge",
        "precommit_sha256": precommit_sha256,
        "manifest_sha256": plan["manifest_sha256"],
        "arms": arms,
        "lambda_sweep": sweep,
    }
    if frozen:
        try:
            report["controls"] = data.diagnose_controls(_adapter(args, plan["arms"]["price"]),
                                                        batch_size=args.batch_size, use_shared_shift=independent)
        except (Gate1DataError, RuntimeError) as error:
            report["status"] = "incomplete"
            report["controls"] = {"status": "incomplete", "error_type": type(error).__name__}
        if independent:
            report.update(holdout_manifest_sha256=holdout_hash, registration_sha256=lock,
                          rehearsal_sha256=_digest(rehearsal))
            report["acceptance"] = _acceptance(report)
    _write_json(args.output / ("report.json" if frozen else "rehearsal.json"), report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--run-final", action="store_true")
    cli.add_argument("--new-holdout", type=Path, help="separate registered five-table Baseball export directory")
    cli.add_argument("--registration-sha256", help="retained digest of the independently signed registration")
    for name in ("day1", "checkpoint", "day5", "adamw_approval", "sports_runtime", "imdb_runtime", "output"):
        cli.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--batch-size", type=int, default=96)
    cli.add_argument("--timeout-ms", type=int, default=30_000)
    args = cli.parse_args()
    if args.new_holdout is not None and args.run_final and not args.registration_sha256:
        cli.error("the independent release needs --registration-sha256")
    if min(args.batch_size, args.timeout_ms) < 1:
        cli.error("batch size and timeout must be positive")
    for name in (*_inputs(args), "output"):
        setattr(args, name, getattr(args, name).resolve())
    os.umask(0o077)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    report = prepare(args) if args.prepare else evaluate(args, frozen=args.run_final)
    print(json.dumps({"status": report["status"], "output": str(args.output)}), flush=True)
    return 1 if report["status"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
