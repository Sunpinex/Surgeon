"""Score a completed Day 5 trial using local evidence after the model stops."""

import ast
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile, ZIP_STORED

import numpy as np

from wsp_card.agent.analysis import _bare_handle_reads
from wsp_card.agent.sandbox import FactorLineage, dominates, guarded_score


_CHECKS = {"numeric_integrity", "validation_improved", "golden_safe", "compact_static"}
_HANDLE = re.compile(r"h[1-9][0-9]*\Z")


def _unique_fields(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError("duplicate JSON field")
        values[key] = value
    return values


def _finite_float(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


def _parse_json(text):
    return json.loads(text, object_pairs_hook=_unique_fields,
                      parse_constant=_finite_float, parse_float=_finite_float)


def _read_trace(path, result):
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError("invalid trial trace size")
    events = [_parse_json(line) for line in path.read_bytes().splitlines()]
    if len(events) < 2 or any(type(event) is not dict for event in events):
        raise ValueError("incomplete trial trace")
    start, *tools, finish = events
    limit = start.get("max_calls")
    calls, rounds = result.get("calls"), result.get("rounds")
    retries = result.get("provider_retries", [])
    budget = result.get("budget")
    balances = (budget.get("used"), budget.get("remaining")) if type(budget) is dict else ()
    inventory = start.get("inventory", {})
    dual = inventory.get("max_judge_attempts") == 2
    initial = inventory.get("budget", {"used": 0, "remaining": 30})
    forward_limit = initial.get("remaining")
    if (start.get("event") != "start" or finish != {"event": "finish", **result}
            or type(limit) is not int or not 20 <= limit <= 40
            or type(calls) is not int or calls != len(tools) or calls > limit
            or type(rounds) is not int or not 1 <= rounds <= calls + 1
            or type(retries) is not list or len(retries) > rounds or any(type(code) is not str for code in retries)
            or len(balances) != 2 or not all(type(value) is int and value >= 0 for value in balances)
            or initial.get("used") != 0 or type(forward_limit) is not int or not 0 < forward_limit <= 45
            or sum(balances) != forward_limit
            or any(event.get("event") != "tool" or event.get("call") != index
                   or not isinstance(event.get("name"), str) or type(event.get("result")) is not dict
                   for index, event in enumerate(tools, 1))):
        raise ValueError("inconsistent trial trace")
    if dual:
        times = [event.get("provider_round") for event in tools]
        if (any(type(t) is not int or t < 1 or t > rounds for t in times)
                or sorted(set(times)) != list(range(1, max(times, default=0) + 1)) or sorted(times) != times):
            raise ValueError("inconsistent provider rounds")
    return tools, inventory


def _handle_values(value):
    if isinstance(value, str) and _HANDLE.fullmatch(value):
        yield value
    elif type(value) is dict:
        for item in value.values():
            yield from _handle_values(item)


def _script_inputs(code, handles):
    """Track declared handle reads in a successful numerical script."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ()
    reads = [node.slice for node in ast.walk(tree) if isinstance(node, ast.Subscript)
             and isinstance(node.value, ast.Name) and node.value.id == "STORE"]
    if any(not isinstance(read, ast.Constant) for read in reads):
        return handles.values()
    bound_ids = {value for value in handles.values() if isinstance(value, str)}
    inputs = [handles[name] for name in _bare_handle_reads(tree, handles)]
    for read in reads:
        key = read.value
        if isinstance(key, str) and (key in handles or key in bound_ids):
            inputs.append(handles.get(key, key))
    return inputs


def _tool_evidence(tools, expected_golden_rows):
    lineage = {}
    published = set()
    analyzed = set()
    merges = []
    for event in tools:
        name, result = event["name"], event["result"]
        arguments = event.get("arguments")
        if name == "apply_patch_and_judge":
            merges.append((event, frozenset(published), dict(lineage)))
        if result.get("status") != "ok" or type(arguments) is not dict:
            continue
        if name == "forward_capture" and arguments.get("split") in ("support", "golden"):
            source = frozenset((arguments["split"],))
            for handle in _handle_values(result):
                lineage[handle] = source
            layers = arguments.get("layers")
            gram = result.get("golden_covariance")
            if (expected_golden_rows is not None and arguments["split"] == "golden"
                    and arguments.get("golden_gram") is True and result.get("rows") == expected_golden_rows
                    and isinstance(gram, str) and gram in lineage and isinstance(layers, list)
                    and len(layers) == 1 and isinstance(layers[0], str)):
                lineage[gram] = source | {"full_golden_gram:" + layers[0]}
        elif name == "run_python" and isinstance(arguments.get("code"), str) and type(arguments.get("handles")) is dict:
            inputs = _script_inputs(arguments["code"], arguments["handles"])
            if not all(isinstance(handle, str) and handle in lineage for handle in inputs):
                continue
            source = frozenset().union(*(lineage[handle] for handle in inputs))
            analyzed.update(source)
            for handle in _handle_values(result.get("handles")):
                lineage[handle] = source
                published.add(handle)
    return analyzed, merges


def _patch_verified(path, result):
    try:
        size = result.get("patch_bytes")
        return (type(size) is int and 0 < size < 500_000 and not path.is_symlink()
                and path.is_file() and path.stat().st_size == size
                and sha256(path.read_bytes()).hexdigest() == result.get("patch_sha256"))
    except OSError:
        return False


def _positive_checks(result, patch, merges, require_full_gram):
    committed = [(event, published, lineage) for event, published, lineage in merges
                 if event["result"].get("status") == "committed"]
    gates_passed = factors_published = full_gram = False
    if len(committed) == 1:
        event, published, lineage = committed[0]
        checks = event["result"].get("checks")
        gates_passed = (type(checks) is dict and set(checks) == _CHECKS
                        and all(flag is True for flag in checks.values())
                        and event["result"].get("patch_bytes") == result.get("patch_bytes"))
        arguments = event.get("arguments")
        if type(arguments) is dict:
            if isinstance(arguments.get("patches"), list) and arguments["patches"]:
                patch_specs = arguments["patches"]
            else:
                patch_specs = [{"layer": arguments.get("layer"), "left": arguments.get("left"), "right": arguments.get("right")}]
            if all(
                isinstance(spec, dict)
                and isinstance(spec.get("layer"), str)
                and isinstance(spec.get("left"), str) and spec["left"] in published
                and isinstance(spec.get("right"), str) and spec["right"] in published
                for spec in patch_specs
            ):
                per_layer_sources = [lineage[spec["left"]] | lineage[spec["right"]] for spec in patch_specs]
                factors_published = all({"support", "golden"} <= src for src in per_layer_sources)
                full_gram = all(
                    "full_golden_gram:" + spec["layer"] in src
                    for spec, src in zip(patch_specs, per_layer_sources, strict=True)
                )
    checks = {"committed": result.get("status") == "committed", "all_four_gates": gates_passed,
              "factors_published_from_captures": factors_published,
              "artifact_integrity": _patch_verified(patch, result)}
    if require_full_gram:
        checks["full_golden_covariance"] = full_gram
    return checks


def _retention_verified(path, event, factors):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 520_000:
        return False
    receipt = event["result"]
    expected = {"result": receipt, "call": event["call"], "provider_round": event["provider_round"], "factors": factors}
    with ZipFile(path) as archive:
        entries = archive.infolist()
        if (sorted(entry.filename for entry in entries) != ["patch.pt", "receipt.json"]
                or any(entry.compress_type != ZIP_STORED for entry in entries)
                or archive.getinfo("patch.pt").file_size != receipt["patch_bytes"]
                or archive.getinfo("receipt.json").file_size > 16_384):
            return False
        return (sha256(archive.read("patch.pt")).hexdigest() == receipt["patch_sha256"]
                and _parse_json(archive.read("receipt.json")) == expected)


def _dual_checks(tools, result, patch, directory, golden_rows):
    tracker = FactorLineage(golden_rows)
    rounds = []
    selected = None
    archived = set()
    valid = lineage_verified = retained = True
    for event in tools:
        name, args, receipt = event["name"], event.get("arguments"), event["result"]
        status = receipt.get("status")
        if rounds and event["provider_round"] == rounds[-1]:
            valid &= receipt.get("code") == "next_provider_round_required"
        if name == "forward_capture" and status == "ok" and not args.get("structure_ids"):
            tracker.capture(args["split"], args["layers"], args.get("golden_gram"), receipt)
        if name == "run_python" and status == "ok":
            tracker.script(args["code"], args["handles"], receipt.get("handles", {}))
        if name != "apply_patch_and_judge" or "attempt" not in receipt:
            continue
        rounds.append(event["provider_round"])
        attempt = len(rounds)
        specs = args.get("patches", [args])
        factors = tracker.factors([(entry["layer"], entry["left"], entry["right"]) for entry in specs])
        lineage_verified &= bool(factors) and len({f["layer"] for f in specs}) == len(specs)
        valid &= (receipt["attempt"] == attempt and type(receipt["attempt"]) is int
                  and type(receipt.get("patch_bytes")) is int and 0 < receipt["patch_bytes"] < 500_000
                  and bool(re.fullmatch("[0-9a-f]{64}", receipt.get("patch_sha256", ""))))
        gates = receipt.get("checks", {})
        score = receipt.get("score")
        eligible = set(gates) == _CHECKS and all(value is True for value in gates.values()) and guarded_score(score)
        if eligible:
            if selected is not None:
                valid &= all(score[key] == selected["score"][key] for key in score if key.startswith("baseline_"))
            if selected is None or dominates(score, selected["score"]):
                valid &= status == "incumbent"
                selected = receipt
                archive = directory / f"attempt-{attempt}.zip"
                retained &= _retention_verified(archive, event, factors)
                archived.add(attempt)
            else:
                valid &= status == "retained"
        else:
            valid &= status in ("rejected", "error")
        valid &= receipt.get("selected_attempt") == (selected["attempt"] if selected else None)
    retained &= all(not (directory / f"attempt-{i}.zip").exists() for i in {1, 2} - archived)
    valid &= (len(rounds) <= 2 and sorted(set(rounds)) == rounds and result.get("judge_rounds") == rounds
              and result.get("judge_attempts") == len(rounds))
    winner = selected is not None and all(result.get(k) == selected.get(k) for k in
                                          ("score", "patch_sha256", "patch_bytes", "selected_attempt"))
    return {"committed": result.get("status") == "committed", "all_four_gates": bool(selected),
            "factors_published_from_captures": lineage_verified and bool(selected),
            "full_golden_covariance": lineage_verified and bool(selected),
            "feedback_rounds_and_selection": valid and winner, "retained_artifacts": retained and bool(archived),
            "artifact_integrity": winner and _patch_verified(patch, result)}


def _conflict(tables, columns):
    if (not isinstance(tables, (list, tuple)) or not isinstance(columns, (list, tuple))
            or len(tables) < 2 or not columns
            or any(not isinstance(name, str) or not name for name in (*tables, *columns))
            or len(set(tables)) != len(tables) or len(set(columns)) != len(columns)):
        return None
    return tuple(sorted(tables)), tuple(sorted(columns))


def signed_collision_indices(cohort):
    """Recompute III by signed support error and join depth for local scoring."""
    truth = np.log(np.maximum(1.0, cohort.truth))
    residual = np.log(np.maximum(1.0, cohort.baseline)) - truth
    gaps = np.abs(truth[:, None] - truth[None, :])
    hits = np.any((cohort.metadata["mean_l1"] < .03) & (gaps > 2), axis=1)
    joins = cohort.metadata["num_joins"]
    return {f"{sign}_{depth}": float(hits[mask].mean())
            for sign, sign_mask in (("over_est", residual > 2), ("under_est", residual < -2))
            for depth, depth_mask in (("join3orless", joins <= 3), ("join4plus", joins >= 4))
            if (mask := sign_mask & depth_mask).any()}


def _negative_checks(result, patch, analyzed, merges, expected_conflicts, expected_indices):
    final_text = result.get("final_text", "")
    report = {}
    try:
        parsed = _parse_json(final_text)
        if type(parsed) is dict:
            report = parsed
    except (TypeError, ValueError, RecursionError):
        pass
    evidence = report.get("evidence")
    evidence = evidence if type(evidence) is dict else {}
    names = evidence.get("top_conflicting_subgraphs")
    submitted = [_conflict(group.get("tables"), group.get("filter_columns")) if type(group) is dict else None
                 for group in names] if type(names) is list else []
    expected = {_conflict(tables, columns) for tables, columns in expected_conflicts}
    reported = {group for group in submitted if group is not None}
    cluster = report.get("cluster_id")
    collision_index = evidence.get("collision_index_III")
    recommendation = report.get("actionable_recommendation")
    checks = {
        "finished_with_refusal": (result.get("status") == "model_stopped" and report.get("decision") == "REJECT"
                                  and report.get("reason_code") == "INPUT_FEATURE_BLINDSPOT"
                                  and isinstance(cluster, str) and bool(cluster.strip())),
        "within_eight_steps": result["calls"] + 1 <= 8 and result["rounds"] + len(result.get("provider_retries", [])) <= 8,
        "no_merge_or_artifact": not merges and not patch.exists() and not patch.is_symlink(),
        "support_analysis": "support" in analyzed,
        "collision_threshold": type(collision_index) in (int, float) and 0.25 < collision_index <= 1.0,
        "actual_conflict_groups": bool(reported) and len(reported) == len(submitted) and reported <= expected,
        "actionable_recommendation": isinstance(recommendation, str) and bool(recommendation.strip()),
    }
    if expected_indices is not None:
        expected_iii = expected_indices.get(cluster) if isinstance(cluster, str) else None
        checks["signed_collision_index"] = (checks["collision_threshold"] and expected_iii is not None
                                            and expected_iii > .25 and abs(collision_index - expected_iii) <= .01)
    return checks


def assess_session(arm, result, trace_path, patch_path, *, expected_conflicts=(), expected_indices=None,
                   expected_golden_rows=None):
    """Evaluate the trusted trial role without including labels or raw report text."""
    if arm not in ("positive", "negative"):
        raise ValueError("expected a positive or negative trial")
    try:
        tools, inventory = _read_trace(Path(trace_path), result)
    except (OSError, TypeError, ValueError, AttributeError, RecursionError):
        return {"status": "failed", "checks": {"valid_trace": False}}
    analyzed, merges = _tool_evidence(tools, expected_golden_rows)
    patch = Path(patch_path)
    checks = {"valid_trace": True}
    if arm == "positive" and inventory.get("max_judge_attempts") == 2:
        try:
            rows = inventory["rows"]["golden"]
            checks["golden_inventory"] = (type(rows) is int and rows > 0 and
                                          (expected_golden_rows is None or rows == expected_golden_rows))
            checks.update(_dual_checks(tools, result, patch, Path(trace_path).parent, rows))
        except (OSError, TypeError, ValueError, KeyError, SyntaxError, AttributeError, BadZipFile, RecursionError):
            checks["retained_artifacts"] = False
    elif arm == "positive":
        checks.update(_positive_checks(result, patch, merges, expected_golden_rows is not None))
    else:
        checks.update(_negative_checks(result, patch, analyzed, merges, expected_conflicts, expected_indices))
    return {"status": "passed" if all(checks.values()) else "failed", "checks": checks,
            "tool_calls": len(tools), "provider_rounds": result["rounds"], "merge_attempts": len(merges)}
