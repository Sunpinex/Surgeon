"""Registered source-isolated probes over authenticated development inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np

from wsp_card.core.collision import CollisionSample, assess_full_radius, fit_collision_scale
from wsp_card.core.predictability import ProbeConfig, ProbeSample, assess_cohort, predict_oof


_ROLES = {"development_support", "hockey_support_calibration", "baseball_signed_calibration"}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _checked_file(spec, base):
    if not isinstance(spec, dict) or set(spec) != {"path", "sha256"}:
        raise ValueError("input file must have a path and SHA-256")
    path = Path(spec["path"])
    path = path if path.is_absolute() else base / path
    path = path.resolve(strict=True)
    if digest(path) != spec["sha256"]:
        raise ValueError("input fingerprint differs")
    return path


def load_manifest(path):
    """Authenticate row metadata, feature arrays, target denominators and roles."""
    path = Path(path).resolve(strict=True)
    manifest = _read(path)
    if manifest.get("schema") != 1 or manifest.get("purpose") != "development_calibration":
        raise ValueError("probe manifest must identify development calibration")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source provenance is required")
    for spec in sources:
        _checked_file(spec, path.parent)
    datasets, names = [], set()
    for spec in manifest.get("datasets", []):
        name, role = spec.get("name"), spec.get("role")
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
                or name in names or role not in _ROLES):
            raise ValueError("dataset names must be unique and roles explicitly authorized")
        names.add(name)
        historical = role != "development_support"
        if spec.get("aggregate_only") is not historical:
            raise ValueError("historical calibration must publish aggregates only")
        metadata = _read(_checked_file(spec["metadata"], path.parent))
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError("empty row metadata")
        targets = spec.get("target_uids")
        if (not isinstance(targets, list) or len(targets) != len(set(targets))
                or len(targets) != spec.get("expected_targets") or not targets):
            raise ValueError("target denominator differs from its registration")
        if not set(targets) <= metadata.keys():
            raise ValueError("missing registered target")
        if role == "baseball_signed_calibration" and set(targets) != metadata.keys():
            raise ValueError("Baseball calibration is restricted to signed endpoints")
        cohorts = spec.get("cohorts")
        if not isinstance(cohorts, dict) or not cohorts:
            raise ValueError("cohort registration is required")
        for key, ids in cohorts.items():
            if (not isinstance(key, str) or not isinstance(ids, list) or not ids
                    or len(ids) != len(set(ids)) or not set(ids) <= set(targets)):
                raise ValueError("cohort targets differ from the registered denominator")
        if set().union(*(set(ids) for ids in cohorts.values())) != set(targets):
            raise ValueError("cohorts must retain every original target")
        samples, blocks, seen, structures = [], [], set(), set()
        for block in spec.get("blocks", []):
            array_path = _checked_file(block["array"], path.parent)
            structure = tuple(block["structure"])
            if len(structure) != 4 or any(not isinstance(x, str) or not x for x in structure):
                raise ValueError("complete database and native layout are required")
            if structure in structures:
                raise ValueError("each native layout must have one combined feature block")
            structures.add(structure)
            with np.load(array_path, allow_pickle=False) as values:
                if set(values.files) != {"uids", "features"}:
                    raise ValueError("feature archive has unexpected fields")
                uids = [str(x) for x in values["uids"]]
                features = np.array(values["features"], dtype=np.float64)
            if (features.ndim != 2 or len(uids) != len(features) or not features.shape[1]
                    or not np.isfinite(features).all() or len(set(uids)) != len(uids)
                    or seen.intersection(uids)):
                raise ValueError("feature rows must be finite, unique and aligned")
            block_samples, reference = [], []
            for uid, vector in zip(uids, features, strict=True):
                row = metadata.get(uid)
                fields = {"true_log_card", "price_log_card", "sources", "scale_reference"}
                if not isinstance(row, dict) or set(row) != fields:
                    raise ValueError("row metadata has unexpected or missing fields")
                if type(row["scale_reference"]) is not bool:
                    raise ValueError("scale reference flags must be explicit")
                if not isinstance(row["sources"], list) or not row["sources"]:
                    raise ValueError("parent source sets are required")
                sample = ProbeSample(uid, structure, vector, row["true_log_card"],
                                     row["price_log_card"], frozenset(row["sources"]))
                samples.append(sample)
                block_samples.append(sample)
                if row["scale_reference"]:
                    reference.append(vector)
            if not reference:
                raise ValueError("fixed auxiliary scale reference is missing")
            blocks.append((structure, block_samples, np.stack(reference)))
            seen.update(uids)
        if seen != metadata.keys():
            raise ValueError("feature and metadata populations differ")
        datasets.append(dict(name=name, role=role, aggregate_only=historical, samples=samples,
                             blocks=blocks, targets=targets, cohorts=cohorts))
    if not datasets:
        raise ValueError("no registered datasets")
    return manifest, datasets


def auxiliary_evidence(dataset, *, radius=0.075):
    """Keep fixed-radius evidence separate from the probe's primary decision."""
    output = {}
    targets = set(dataset["targets"])
    for structure, samples, reference in dataset["blocks"]:
        requested = [sample for sample in samples if sample.uid in targets]
        if not requested:
            continue
        scale = fit_collision_scale(structure, reference)
        candidates = [CollisionSample(s.uid, s.structure, s.features, s.true_log_card, s.sources)
                      for s in samples]
        for target in candidates:
            if target.uid not in targets:
                continue
            assessment = assess_full_radius(target, candidates, scale, radius=radius,
                                             evidence_only=True, truth_floor=10.0)
            output[target.uid] = dict(status=assessment.status, reason=assessment.reason,
                collision=assessment.collision, coverage_sufficient=assessment.coverage_sufficient,
                independent_neighbors=list(assessment.independent_neighbors),
                independent_witnesses=list(assessment.independent_witnesses))
    return output


def _cohort_evidence(evidence, ids):
    selected = [evidence[uid] for uid in ids]
    return dict(n=len(ids), covered=sum(row["coverage_sufficient"] for row in selected),
                collision=sum(row["collision"] is True for row in selected),
                insufficient=sum(row["status"] == "INSUFFICIENT_EVIDENCE" for row in selected),
                status_counts=dict(Counter(row["status"] for row in selected)))


def run_probe(manifest_path, output, *, config=None):
    """Register inputs and rules before fitting, preserving partial failure evidence."""
    config = ProbeConfig() if config is None else config
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest, datasets = load_manifest(manifest_path)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("output must be a new directory")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    core = Path(__file__).resolve().parents[1] / "wsp_card/core"
    from sklearn.ensemble import HistGradientBoostingRegressor
    environment = {name: version(name) for name in ("scikit-learn", "numpy", "torch", "scipy", "threadpoolctl")}
    registered_datasets = [dict(name=row["name"], role=row["role"], aggregate_only=row["aggregate_only"],
        rows=len(row["samples"]), targets=len(row["targets"]),
        cohort_sizes={name: len(ids) for name, ids in row["cohorts"].items()}) for row in datasets]
    registration = dict(schema=1, purpose="development_calibration",
        manifest_sha256=digest(manifest_path), sources=manifest["sources"], datasets=registered_datasets,
        config=config.as_dict(), config_fingerprint=config.fingerprint,
        environment=environment,
        actual_model_parameters=HistGradientBoostingRegressor(**config.model_parameters).get_params(),
        source_sha256={str(path): digest(path) for path in [Path(__file__),
                      core / "predictability.py", core / "collision.py"]},
        primary_target="log(max(1, exact_cardinality))",
        denominator="median absolute PRICE log error, unchanged and without epsilon substitution",
        auxiliary=dict(radius=0.075, normalization="range", truth_floor=10.0, truth_gap=2.0,
                       minimum_independent_neighbors=2, primary_gate=False),
        selection="development-only proposal; original targets remain in every report",
        interpretation="low probe recovery needs capacity and coverage evidence; no information-loss proof")
    _write(output / "registration.json", registration)
    results = {}
    try:
        for dataset in datasets:
            print("probe", dataset["name"], len(dataset["samples"]), flush=True)
            predictions = predict_oof(dataset["samples"], config=config)
            evidence = auxiliary_evidence(dataset)
            cohorts = {name: assess_cohort(predictions, ids, config=config)
                       for name, ids in dataset["cohorts"].items()}
            if dataset["aggregate_only"]:
                cohorts = {name: {key: value for key, value in score.items() if key != "unknown_uids"}
                           for name, score in cohorts.items()}
            summary = dict(role=dataset["role"], rows=len(dataset["samples"]),
                original_targets=len(dataset["targets"]), cohorts=cohorts,
                auxiliary={name: _cohort_evidence(evidence, ids)
                           for name, ids in dataset["cohorts"].items()})
            if not dataset["aggregate_only"]:
                _write(output / (dataset["name"] + "-oof.json"), predictions)
                _write(output / (dataset["name"] + "-auxiliary.json"), evidence)
                selection = {}
                for name, ids in dataset["cohorts"].items():
                    buckets = {"GO": [], "REJECT": [], "INSUFFICIENT_EVIDENCE": []}
                    for uid in ids:
                        score = assess_cohort(predictions, [uid], config=config)
                        buckets[score["status"]].append(uid)
                    selection[name] = buckets
                _write(output / (dataset["name"] + "-selection.json"), dict(
                    status="provisional_development_selection", original_targets_preserved=True,
                    independent_diagnostic_validation_required=True, cohorts=selection))
            results[dataset["name"]] = summary
            _write(output / (dataset["name"] + "-summary.json"), summary)
        _write(output / "report.json", dict(status="measured", registration_sha256=digest(output / "registration.json"),
                                            results=results, formal_gate_changed=False))
        write_report(output, results)
        _write(output / "integrity.json", {path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()})
        return results
    except Exception as error:
        _write(output / "failed.json", dict(status="failed", error_type=type(error).__name__,
                                             completed_datasets=sorted(results)))
        raise


def _ratio(value):
    return "证据不足" if value is None else f"{value:.6f}"


def write_report(output, results):
    lines = ["# 跨来源可预测性探针开发回执", "", "同一套规则逐布局执行五折来源隔离。原始目标和分母保留。", "",
             "| 数据源 | 原分组 | 目标数 | 折外预测数 | R₁D | 判定 | 原因 |", "| --- | --- | ---: | ---: | ---: | --- | --- |"]
    for dataset, result in results.items():
        for name, score in result["cohorts"].items():
            lines.append(f"| {dataset} | {name} | {score['n']} | {score['scored']} | {_ratio(score['ratio'])} | {score['status']} | {score['reason']} |")
    lines += ["", "R₁D≥0.50 为准入候选，R₁D≤0.10 为拒诊候选。中间区间和数据不足单列。",
              "低恢复率表示当前探针恢复不足。输入盲区解释需要额外证据。",
              "高恢复率需继续通过方向集中度、因果干预和真实补丁检查。", "",
              "双见证仅作辅助证据，使用 log(max(y,10))。历史端点只输出分组聚合。",
              "新筛选清单属于开发结果，独立诊断验收需要新的样本。", "",
              "逐项数值与指纹见 registration.json、report.json 和 integrity.json。", ""]
    with (Path(output) / "report.md").open("x") as stream:
        stream.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run_probe(args.manifest, args.output)


if __name__ == "__main__":
    main()
