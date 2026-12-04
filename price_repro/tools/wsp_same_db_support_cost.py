"""Paired neighborhood and PostgreSQL cost diagnostics on the signed TPC-DS support cohort."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from cardest_doctor.framework.pg_audit import digest as vector_digest
from cardest_doctor.integration.audit_inputs import _semantic_key

from price.sql import QueryError, parse_sql
from price.stats import DatabaseStats
from tools import wsp_same_db_export as export
from tools import wsp_same_db_preflight as preflight
from wsp_card.adapters import aligned_price_features
from wsp_card.core.pg_judge import AuditItem
from wsp_card.core.subquery_data import filter_columns_signature, join_subgraph_signature
from wsp_card.runs import gate1_data
from wsp_card.runs.gate3_judge import _ReplayCache, _native_rows

RUNTIME = preflight.RUNTIME
REFERENCE = RUNTIME / 'same-db-development-r2'
ISOLATED = RUNTIME / 'same-db-isolated-r1'
DEFAULT_OUTPUT = RUNTIME / 'support-cost-v7-r2'
DESIGN_SHA = '753f78d3045a216c448120d976b46afb8d9efd1434b5729958b10784b111181d'
FIT_SHA = '48135126bd17053cc065cbab9db77ca63bbe0c8f912d84758a0d7edce4945ddb'
PROVISION_SHA = 'b80f3a1acd3eb8f14492dc42545922306a539964f1b9bde2f77be4fad928f53a'
ISOLATED_SHA = '3ee0ee7b101b0414e3a29ba58b3dfdbe780849967f63f5f4becfd015f4a328ff'
FOLDS = ('reference', 'probe')


def _priority(seed, value):
    return sha256((seed + '\0' + value).encode()).hexdigest()


def _support_roots(pairs, fields):
    """Group parents using their actual monetary windows before consulting any labels."""
    groups = defaultdict(list)
    uids, statements = set(), set()
    for uid, sql in pairs:
        if uid in uids or sql in statements:
            raise ValueError('duplicate support root')
        uids.add(uid)
        statements.add(sql)
        q = parse_sql(sql)
        cents = {}
        for p in q.filters:
            if p.column.name not in fields:
                continue
            key = (p.column.name, p.op)
            amount = Decimal(str(p.value)) * 100
            if key in cents or amount != amount.to_integral_value():
                raise ValueError('expected one exact cent value per monetary endpoint')
            cents[key] = int(amount)
        if set(cents) != {(name, op) for name in fields for op in ('>=', '<=')}:
            raise ValueError('support root missing its registered monetary window')
        if any(cents[name,'>='] > cents[name,'<='] for name in fields):
            raise ValueError('inverted support window')
        window = json.dumps([cents[name,op] for name in fields for op in ('>=','<=')], separators=(',',':'))
        groups[window].append(dict(uid=uid, sql=sql, window=window, tables=len(q.tables)))
    totals = dict.fromkeys(FOLDS, 0)
    roots = []
    for window in sorted(groups, key=lambda w: _priority('support-window-v1', w)):
        fold = min(FOLDS, key=totals.get)
        for row in groups[window]:
            roots.append(dict(row, fold=fold))
        totals[fold] += len(groups[window])
    return sorted(roots, key=lambda x: x['uid'])


def _cost_roots(roots, *, per_width=12):
    parents = []
    for fold in FOLDS:
        used = set()
        for width in (5, 6):
            group = [r for r in roots if r['fold'] == fold and r['tables'] == width]
            ranked = sorted(group, key=lambda r: _priority('support-cost-parent-v1', r['uid']))
            chosen = []
            for r in ranked:
                if r['window'] not in used:
                    chosen.append(r)
                    used.add(r['window'])
                if len(chosen) == per_width:
                    break
            if len(chosen) != per_width:
                raise ValueError('insufficient distinct windows in a registered parent stratum')
            parents.extend(chosen)
    return parents


def _bindings(directory):
    """Authenticate only support evidence, infrastructure metadata and previously fitted weights."""
    gate1_data._check(directory/'design.json', DESIGN_SHA)
    design = preflight._json(directory/'design.json')
    pins = design['inputs']
    given = {
        REFERENCE/'registration.json': export.ISOLATED_REFERENCE_SHA,
        REFERENCE/'support/receipt.json': export.ISOLATED_ROLE_RECEIPTS['support'],
        REFERENCE/'support/evidence.sqlite': pins['support_sqlite'],
        ISOLATED/'registration.json': ISOLATED_SHA,
        ISOLATED/'fit/report.json': FIT_SHA,
        export.PRE/'registration.json': export.PREREG_SHA,
        preflight.CHECKPOINT: preflight.WEIGHT_SHA,
    }
    for path, fingerprint in given.items():
        gate1_data._check(path, fingerprint)
    previous = preflight._json(REFERENCE/'registration.json')
    fitted = preflight._json(ISOLATED/'fit/report.json')
    source_pins = preflight._json(ISOLATED/'registration.json')['sources']
    source_root = preflight.PROJECT/'price_repro'
    for name, fingerprint in source_pins.items():
        gate1_data._check(source_root/name, fingerprint)
    if (fitted['fit_inputs']['support'] != pins['support_sqlite'] or
            fitted['development_registration_sha256'] != ISOLATED_SHA or not fitted['clean_weights_restored']):
        raise ValueError('reference patch provenance differs from the registered cohort')
    patches = {}
    for label in ('weighted','underboost'):
        spec = fitted['patches']['isolated_exact_input_sequential_ffn_then_head_' + label]
        if spec['sha256'] != pins[label] or spec['deployment_eligible']:
            raise ValueError('patch is outside the isolated study')
        patches[label] = ISOLATED/'fit'/spec['file']
        given[patches[label]] = pins[label]
    plan = preflight._json(export.PRE/'registration.json')
    plan['statistics'] = previous['statistics']
    given[Path(plan['statistics'])] = pins['statistics']
    plan['roles']['support']['money_columns'] = {
        v['name']:v['scale'] for v in previous['marginals']['support'].values()
    }
    runtime = Path(plan['runtime'])
    provision = runtime/'provision_receipt.json'
    gate1_data._check(provision, PROVISION_SHA)
    given[provision] = PROVISION_SHA
    given[Path(preflight._json(provision)['engine_manifest'])] = pins['engine']
    for path, fingerprint in given.items():
        gate1_data._check(path, fingerprint)
    return given, plan, patches, source_pins


def _publish(path, data):
    """Resume a completed, identical receipt and preserve any differing prior receipt."""
    payload = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    fingerprint = sha256(payload).hexdigest()
    try:
        return preflight._save(path, data)
    except FileExistsError:
        gate1_data._check(path, fingerprint)
        return fingerprint


def _registration(directory):
    given, plan, patches, sources = _bindings(directory)
    fields = sorted(plan['roles']['support']['money_columns'])
    with closing(export._private_db(REFERENCE, 'support', export.ISOLATED_REFERENCE_SHA)) as db:
        roots = _support_roots(db.execute('SELECT uid, sql FROM roots ORDER BY uid'), fields)
    if len(roots) != 600:
        raise ValueError('expected 600 signed support roots')
    counts = {fold: {'roots': sum(r['fold'] == fold for r in roots),
                     'windows': len({r['window'] for r in roots if r['fold'] == fold})} for fold in FOLDS}
    record = dict(design_sha256=DESIGN_SHA, inputs={str(p):h for p,h in given.items()},
                  inherited_sources=sources, source_sha256=gate1_data._digest(Path(__file__)),
                  fold_counts=counts, parent_assignments=[{k:r[k] for k in ('uid','fold','window','tables')} for r in roots],
                  selected_cost_parents=[r['uid'] for r in _cost_roots(roots)])
    return record, roots, plan, patches


def _registered_phase(directory, registration, name):
    path = directory/(name+'.json')
    receipt = preflight._json(path)
    if receipt['registration_sha256'] != registration:
        raise ValueError('phase receipt belongs to a different study')
    gate1_data._check(path, (directory/(name+'.sha256')).read_text().strip())
    return receipt


def _run(command, directory, expected, neighbor_sha=None):
    metadata, roots, plan, patches = _registration(directory)
    if command == 'register':
        return _publish(directory/'registration.json', metadata)
    gate1_data._check(directory/'registration.json', expected)
    if preflight._json(directory/'registration.json') != metadata:
        raise ValueError('current sources, support or parent selection differ from registration')
    if command == 'costs':
        gate1_data._check(directory/'neighbors.json', neighbor_sha)
        _registered_phase(directory, expected, 'neighbors')
    if (directory/(command+'.sha256')).exists():
        _registered_phase(directory, expected, command)
        return (directory/(command+'.sha256')).read_text().strip()
    stats = DatabaseStats.load(plan['statistics'])
    with closing(export._private_db(REFERENCE, 'support', export.ISOLATED_REFERENCE_SHA)) as db:
        if command == 'neighbors':
            result = neighbor_analysis(db, stats, roots)
        elif command == 'costs':
            result = cost_analysis(db, stats, plan, _cost_roots(roots), patches,
                                   progress=lambda *args: print(*args, flush=True))
        else:
            raise ValueError('unknown study phase')
    receipt = {'registration_sha256':expected, 'phase':command, 'result':result}
    if command == 'costs':
        receipt['neighbors_sha256'] = neighbor_sha
    pin = _publish(directory/(command+'.json'), receipt)
    # The phase marker is published only after its entire JSON has been written and verified.
    with NamedTemporaryFile(dir=directory) as temp:
        temp.write((pin+'\n').encode())
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, directory/(command+'.sha256'))
        except FileExistsError:
            _registered_phase(directory, expected, command)
    return pin


_NEIGHBOR_METHODS = ("aligned_l1", "varying_group_l1", "random")
_NEIGHBOR_METRICS = ("mean_abs_log_truth_gap", "fraction_log_truth_gap_gt_2", "sign_agreement")


@dataclass
class _NeighborExample:
    sid: str
    parent: str
    window: str
    fold: str
    truth: int
    residual: float
    vector: np.ndarray


def _neighbor_owners(roots):
    parents = {}
    windows = {}
    owners = defaultdict(list)
    for root in roots:
        uid, window, fold = root["uid"], root["window"], root["fold"]
        if uid in parents or fold not in ("reference", "probe"):
            raise ValueError("expected unique support parents with registered folds")
        if windows.setdefault(window, fold) != fold:
            raise ValueError("monetary window spans the reference and probe folds")
        parents[uid] = root
        logical, _ = export._parts(root["sql"])
        for sql in set(logical):
            owners[sql].append(uid)
    if set(windows.values()) != {"reference", "probe"}:
        raise ValueError("both support folds are required")
    return parents, owners


def _canonical_parent_alias(db, sql, uid, truth, owners):
    """The development export keeps both the user spelling and logical root spelling."""
    identity = _semantic_key(parse_sql(sql))
    logical, _ = export._parts(sql)
    matches = [s for s in logical if _semantic_key(parse_sql(s)) == identity]
    if len(matches) != 1 or owners.get(matches[0]) != [uid]:
        raise ValueError('raw parent lacks a unique canonical root with the same owner')
    if db.execute('SELECT truth FROM statements WHERE sql=?', (matches[0],)).fetchone() != (truth,):
        raise ValueError('inconsistent exact counts for equivalent parent spellings')


def _neighbor_groups(db, stats, roots):
    parents, owners = _neighbor_owners(roots)
    original_roots = {r["sql"]: r["uid"] for r in roots}
    present = {sql for sql, in db.execute("SELECT sql FROM statements")}
    if not owners.keys() <= present:
        raise ValueError("registered logical members are missing from support evidence")
    groups = defaultdict(list)
    profile = Counter({key: 0 for key in ("reference_unique_sql", "probe_unique_sql",
                                          "multi_parent_sql_excluded", "multi_parent_cross_fold_sql_excluded")})
    for sql, pg, truth, estimate in db.execute(
            "SELECT sql, pg, truth, baseline FROM statements WHERE width >= 2 ORDER BY sql"):
        if sql not in owners:
            if sql not in original_roots:
                raise ValueError("multi-table support statement lacks a registered logical parent")
            _canonical_parent_alias(db, sql, original_roots[sql], truth, owners)
            profile["equivalent_original_root_spellings_excluded"] += 1
            continue
        associated = owners[sql]
        folds = {parents[i]["fold"] for i in associated}
        for fold in folds:
            profile[fold + "_unique_sql"] += 1
        if len(associated) != 1:
            profile["multi_parent_sql_excluded"] += 1
            profile["multi_parent_cross_fold_sql_excluded"] += int(len(folds) > 1)
            continue
        parent = parents[associated[0]]
        query = parse_sql(sql, stats.schema)
        example = export._example(sql, pg, stats)
        layout, vector = aligned_price_features(query, example, bins=stats.bins, artifact_compat=True)
        if type(pg) is not int or pg < 0 or type(truth) is not int or truth < 0 or not math.isfinite(estimate) or estimate < 0:
            raise ValueError("invalid support truth, PG bucket or original prediction")
        signature = (join_subgraph_signature(query, database="tpcds"), filter_columns_signature(query),
                     layout, pg.bit_length() - 1)
        sid = sha256(sql.encode()).hexdigest()
        residual = math.log(max(1, estimate)) - math.log(max(1, truth))
        groups[signature].append(_NeighborExample(sid, parent["uid"], parent["window"], parent["fold"],
                                                  truth, residual, vector))
    return groups, profile


def _neighbor_active_groups(layout_string, reference):
    """Compute reference-only masks on the five normalized, canonically ordered PRICE groups."""
    bins, layout = json.loads(layout_string)
    widths = [len(keys) * width for keys, width in zip(layout, (bins, bins, 4, bins + 3), strict=True)] + [1]
    if sum(widths) != reference.shape[1]:
        raise ValueError("canonical PRICE layout differs from vector dimensions")
    moving = reference.max(axis=0) != reference.min(axis=0)
    offset = 0
    active = []
    for width in widths:
        selected = offset + np.flatnonzero(moving[offset:offset + width])
        if len(selected):
            active.append(selected)
        offset += width
    return active


def _neighbor_sample(anchor, reference, vectors, active):
    """Reference is sorted by SQL digest, also the tie-break for both distances."""
    k = 5
    diff = np.abs(vectors - anchor.vector)
    aligned = diff.mean(axis=1)
    varying = np.mean([diff[:, axis].mean(axis=1) for axis in active], axis=0)
    # Deterministic uniform sampling without replacement from exactly the same candidate ordering.
    seed = int.from_bytes(sha256(("neighbor-random-v1\0" + anchor.sid).encode()).digest()[:16], "big")
    rng = np.random.Generator(np.random.PCG64(seed))
    picks = [np.argsort(aligned, kind="stable")[:k], np.argsort(varying, kind="stable")[:k],
             rng.choice(len(reference), size=k, replace=False)]
    return [[reference[i] for i in selected] for selected in picks]


def _neighbor_metrics(anchor, peers):
    truth = math.log(max(1, anchor.truth))
    gaps = np.array([abs(truth - math.log(max(1, x.truth))) for x in peers])
    match = [np.sign(anchor.residual) == np.sign(x.residual) for x in peers]
    return [float(gaps.mean()), float((gaps > 2).mean()), float(np.mean(match))]


def _neighbor_summary(rows, *, bootstrap=False):
    if not rows:
        return {"anchors": 0, "parents": 0, "windows": 0, "methods": {}, "paired_against_random": {}}
    parents = defaultdict(list)
    for anchor, scores in rows:
        parents[(anchor.window, anchor.parent)].append(scores)
    keys = sorted(parents)
    values = np.array([np.mean(parents[key], axis=0) for key in keys])  # parent × method × metric
    mean = values.mean(axis=0)
    windows = sorted({win for win, _ in keys})
    out = {"anchors": len(rows), "parents": len(parents), "windows": len(windows),
           "methods": {method: dict(zip(_NEIGHBOR_METRICS, m.tolist(), strict=True))
                       for method, m in zip(_NEIGHBOR_METHODS, mean, strict=True)}}
    if bootstrap:
        by_window = defaultdict(list)
        for (win, _), value in zip(keys, values, strict=True):
            by_window[win].append(value)
        # Baseline minus method for gaps; method minus baseline for sign agreement.
        improvement = (values[:, 2:3] - values[:, :2]) * [1, 1, -1]
        rng = np.random.Generator(np.random.PCG64(20261204))
        n = len(windows)
        sizes = np.array([len(by_window[win]) for win in windows])
        sums = np.array([np.sum(by_window[win], axis=0) for win in windows])
        window_deltas = (sums[:, 2:3] - sums[:, :2]) * [1, 1, -1]
        draws = rng.integers(n, size=(2000, n))
        replicates = window_deltas[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None, None]
        intervals = np.percentile(replicates, (2.5, 97.5), axis=0) if n >= 2 else None
        paired = {}
        for i, method in enumerate(_NEIGHBOR_METHODS[:2]):
            paired[method] = {metric: {"improvement": float(improvement[:, i, j].mean()),
                                       "ci95": intervals[:, i, j].tolist() if intervals is not None else None}
                              for j, metric in enumerate(_NEIGHBOR_METRICS)}
        out["paired_against_random"] = paired
    return out


def _analyze_neighbor_groups(groups, profile):
    all_rows = []
    stream = sha256()
    skipped = Counter()
    for signature in sorted(groups):
        examples = sorted(groups[signature], key=lambda x: x.sid)
        reference = [x for x in examples if x.fold == "reference"]
        probes = [x for x in examples if x.fold == "probe"]
        if not probes:
            continue
        if len(reference) < 5:
            skipped["fewer_than_five_reference_sql"] += len(probes)
            continue
        vectors = np.array([x.vector for x in reference])
        active = _neighbor_active_groups(signature[2], vectors)
        if not active:
            skipped["no_varying_reference_coordinate"] += len(probes)
            continue
        for anchor in probes:
            # Entire monetary windows have already been assigned to one fold. Fail on any leak.
            if any(x.window == anchor.window or x.parent == anchor.parent for x in reference):
                raise ValueError("neighbor candidate shares probe window or parent")
            peers = _neighbor_sample(anchor, reference, vectors, active)
            ids = [anchor.sid, [[x.sid for x in group] for group in peers]]
            stream.update((json.dumps(ids, separators=(",", ":")) + "\n").encode())
            all_rows.append((anchor, [_neighbor_metrics(anchor, group) for group in peers]))
    cuts = {"all": all_rows, "zero_truth": [], "positive_truth": [], "high_error": [],
            "high_overestimate": [], "high_underestimate": [], "other_error": [],
            "overestimate": [], "underestimate": [], "equal": []}
    for anchor, scores in all_rows:
        cuts["zero_truth" if anchor.truth == 0 else "positive_truth"].append((anchor, scores))
        sign = "overestimate" if anchor.residual > 0 else "underestimate" if anchor.residual < 0 else "equal"
        cuts[sign].append((anchor, scores))
        if abs(anchor.residual) <= 2:
            cuts["other_error"].append((anchor, scores))
        if abs(anchor.residual) > 2:
            cuts["high_error"].append((anchor, scores))
            cuts["high_overestimate" if anchor.residual > 0 else "high_underestimate"].append((anchor, scores))
    summaries = {key: _neighbor_summary(rows, bootstrap=key == "all") for key, rows in cuts.items()}
    total = profile.get("probe_unique_sql", 0)
    coverage = len(all_rows) / total if total else 0.0
    main = summaries["all"]
    difference = main["paired_against_random"].get("varying_group_l1", {})
    ci = difference.get("mean_abs_log_truth_gap", {}).get("ci95")
    checks = {"at_least_half_probe_sql": coverage >= .5, "at_least_30_covered_windows": main["windows"] >= 30,
              "truth_gap_lower_ci_positive": ci is not None and ci[0] > 0,
              "gap_above_two_less_frequent": difference.get("fraction_log_truth_gap_gt_2", {}).get("improvement", 0) > 0,
              "more_sign_agreement": difference.get("sign_agreement", {}).get("improvement", 0) > 0}
    return {"source_counts": dict(profile), "strata": len(groups), "covered_probe_fraction": coverage,
            "uncovered_single_parent_probes": dict(skipped), "comparisons": summaries, "checks": checks,
            "distinguishes_truth": all(checks.values()), "ordered_peer_stream_sha256": stream.hexdigest()}


def neighbor_analysis(db, stats, roots):
    """Compare fixed five-neighbor methods on a held-out partition of the support data."""
    groups, profile = _neighbor_groups(db, stats, roots)
    return _analyze_neighbor_groups(groups, profile)


_COST_PATCHES = ('weighted', 'underboost')
_COST_SINGLE = ('truth', *_COST_PATCHES)


def _proper_cost_keys(uid, sql, root_key, native):
    """Select at most one raw planner key per distinct proper semantic subquery."""
    parent = set(parse_sql(sql).tables)
    by_semantic = {}
    for key, statement in native.items():
        if key == root_key:
            continue
        query = parse_sql(statement)
        tables = set(query.tables)
        if len(tables) < 2 or not tables < parent:
            continue
        semantic = _semantic_key(query)
        by_semantic.setdefault(semantic, []).append((statement, key, len(tables)))

    def rank(entry):
        canonical, key, width = entry
        token = sha256(('support-cost-key-v1\0' + uid + '\0' + canonical).encode()).digest()
        return (width > 4, token, canonical, key)

    choices = sorted((min(group) for group in by_semantic.values()), key=rank)
    return [key for _, key, _ in choices[:2]]


def _cost_statements(db, required):
    """Read signed support observations keyed by the exact canonical SQL used by native discovery."""
    statements = {}
    ordered = sorted(required)
    for start in range(0, len(ordered), 96):
        batch = ordered[start:start + 96]
        slots = ','.join('?' for _ in batch)
        for sql, pg, truth, base, upper, width in db.execute(
                f'SELECT sql,pg,truth,baseline,upper_decimal,width FROM statements WHERE sql IN ({slots})', batch):
            statements[sql] = export.Statement(pg, truth, base, int(upper), width)
    return statements


@torch.no_grad()
def _make_cost_predictions(adapter, statements, stats, patches):
    if set(patches) != set(_COST_PATCHES):
        raise ValueError('two fixed isolated patches are required')
    predictions, restored = {}, {}
    multi = sorted(sql for sql, obs in statements.items() if obs.width > 1)
    for arm in _COST_PATCHES:
        delta = export.dev_fdkv_surgery.load_lowrank_patch(patches[arm])
        targets = adapter.get_surgical_targets()
        initial = {name: targets[name].weight.detach().clone() for name in delta}
        try:
            for name, change in delta.items():
                adapter.apply_delta(name, change)
            values = {}
            for offset in range(0, len(multi), 96):
                batch = multi[offset:offset + 96]
                features = [export._example(sql, statements[sql].pg, stats) for sql in batch]
                values.update(zip(batch, map(float, adapter.predict_cardinalities(features)), strict=True))
            predictions[arm] = values
        finally:
            adapter.rollback()
            if any(not torch.equal(targets[n].weight, original) for n, original in initial.items()):
                raise RuntimeError('PRICE weight rollback failed')
        restored[arm] = True
    return predictions, restored


def _cost_cases(root, selected, native, truth, baseline, predictions):
    for slot in range(2):
        key = selected[slot] if slot < len(selected) else None
        for arm in _COST_SINGLE:
            candidate = None
            if key is not None:
                candidate = dict(baseline)
                candidate[key] = truth[key] if arm == 'truth' else predictions[arm][native[key]]
            yield 'single', slot + 1, key, arm, candidate
    if root['fold'] == 'probe':
        for arm in _COST_PATCHES:
            candidate = {key: predictions[arm].get(sql, baseline[key]) for key, sql in native.items()}
            yield 'whole', None, None, arm, candidate


def _cost_summaries(rows):
    groups = {}
    for row in rows:
        name = (row['fold'], row['mode'], row['arm'])
        groups.setdefault(name, []).append(row)
    summary = {}
    for (fold, mode, arm), members in groups.items():
        status = Counter(row['status'] for row in members)
        verified = [row for row in members if row['status'] == 'verified']
        ratios = [row['cost_ratio'] for row in verified]
        metrics = {
            'plan_changes': sum(row['plan_changed'] for row in verified),
            'regressions_gt_5pct': sum(row['plan_regressed'] for row in verified),
            'improvements': sum(row['true_costs']['candidate'] < row['true_costs']['baseline'] for row in verified),
            'improvements_gt_5pct': sum(row['true_costs']['candidate'] < .95 * row['true_costs']['baseline']
                                        for row in verified),
            'cost_ratio': ({f'p{q}': float(v) for q, v in zip((0, 50, 90, 95, 99, 100),
                             np.percentile(ratios, (0, 50, 90, 95, 99, 100)), strict=True)} if ratios else None),
        }
        coverage = {'expected': len(members), 'attempted': status['verified'] + status['refused'],
                    'verified': status['verified'], 'refused': status['refused'], 'invalid': status['invalid'],
                    'unavailable': status['unavailable']}
        if sum(coverage[k] for k in ('verified', 'refused', 'invalid', 'unavailable')) != len(members):
            raise ValueError('unaccounted cost intervention')
        summary.setdefault(fold, {}).setdefault(mode, {})[arm] = {
            'coverage': coverage, 'verified_only': metrics, 'full_coverage': len(verified) == len(members),
            'all_registered': metrics if len(verified) == len(members) else None,
        }
    return summary


def _score_cost_case(client, cache, root, root_key, base, truth, upper, candidate, row):
    if candidate is None:
        row.update(status='unavailable', reason='fewer than two distinct proper native keys')
        return
    if candidate.keys() != base.keys() or base.keys() != truth.keys() or base.keys() != upper.keys():
        raise ValueError('incomplete native cost vector')
    if any(not math.isfinite(value) or not 0 <= value <= upper[k] for k, value in candidate.items()):
        row.update(status='invalid', reason='candidate outside finite physical bounds')
        return
    item = AuditItem(root['uid'], 'support', 'root', root['sql'], root_key, truth, base, candidate, upper)
    row['candidate_vector_sha256'] = vector_digest({k: float(v) for k, v in candidate.items()})
    row['values_changed'] = sum(base[k] != v for k, v in candidate.items())
    if row['mode'] == 'single' and any(base[k] != candidate[k] for k in base if k != row['native_key']):
        raise ValueError('single-key intervention changed other native keys')
    verified, refused, reasons = _native_rows(client, [item], allow_frozen=False, cache=cache, record_cache=True)
    if refused:
        if refused != 1 or verified:
            raise ValueError('ambiguous replay refusal')
        row.update(status='refused', reasons=dict(reasons))
        return
    if len(verified) != 1:
        raise ValueError('expected exactly one replay record')
    measured, = verified
    costs, plans = measured['true_costs'], measured['plan_digests']
    if plans['baseline'] == plans['candidate'] and costs['baseline'] != costs['candidate']:
        raise ValueError('identical physical plans have different true costs')
    row.update(status='verified', true_costs=costs, plan_digests=plans,
               cost_ratio=costs['candidate'] / costs['baseline'], plan_changed=measured['plan_changed'],
               plan_regressed=measured['plan_regressed'])


@torch.no_grad()
def cost_analysis(db, stats, plan, roots, patches, progress=None):
    """Measure the influence of each selected proper native key on its parent's plan cost."""
    if (len({r['uid'] for r in roots}) != len(roots) or not roots
            or any(r['fold'] not in ('reference', 'probe') for r in roots)):
        raise ValueError('expected unique registered support roots')
    for root in roots:
        if db.execute('SELECT sql FROM roots WHERE uid=?', (root['uid'],)).fetchone() != (root['sql'],):
            raise ValueError('cost root differs from registered support')
    torch.set_num_threads(1)
    adapter = export.PRICEAdapter.from_checkpoint(export.preflight.CHECKPOINT, device='cpu')
    descriptors, missing_native, needed = {}, {}, set()
    with export._tpcds(plan) as client:
        for root in roots:
            sql, uid = root['sql'], root['uid']
            try:
                root_key, native = export._native(client, sql, parse_sql(sql, stats.schema), stats.schema)
            except QueryError as exc:
                missing_native[uid] = str(exc)
                continue
            if root_key not in native or native[root_key] != sql:
                raise ValueError('native root has no matching support statement')
            descriptors[uid] = (root_key, native)
            needed.update(native.values())

        statements = _cost_statements(db, needed)
        supplement = sorted(needed - statements.keys())
        count_metrics = None
        if supplement:
            counter = export.ExactCounts(client, stats, plan['roles']['support'], role='support')
            export._add_statements(statements, supplement, client, counter, stats, adapter)
            for sql in supplement[:6]:
                if counter.check(parse_sql(sql, stats.schema)) != statements[sql].truth:
                    raise ValueError('supplemental exact count conflicts with direct PostgreSQL COUNT')
            count_metrics = counter.metrics
        if statements.keys() != needed:
            raise ValueError('incomplete support evidence after native discovery')
        predictions, restored = _make_cost_predictions(adapter, statements, stats, patches)
        multitable = {s for s, item in statements.items() if item.width > 1}
        if any(set(predictions[arm]) != multitable for arm in _COST_PATCHES):
            raise ValueError('incomplete patch predictions for native multitable keys')
        outcomes, details = [], {}
        engine = client.deployment['deployment_manifest_sha256']
        for index, root in enumerate(roots, 1):
            uid = root['uid']
            descriptor = descriptors.get(uid)
            if descriptor is None:
                for mode, slot, arm in [('single', s, a) for s in (1, 2) for a in _COST_SINGLE] + (
                        [('whole', None, a) for a in _COST_PATCHES] if root['fold'] == 'probe' else []):
                    outcomes.append({'uid': uid, 'fold': root['fold'], 'mode': mode, 'slot': slot, 'arm': arm,
                                     'native_key': None, 'status': 'unavailable', 'reason': missing_native[uid]})
                continue
            root_key, native = descriptor
            selected = _proper_cost_keys(uid, root['sql'], root_key, native)
            truth = {k: statements[s].truth for k, s in native.items()}
            base = {k: statements[s].baseline for k, s in native.items()}
            upper = {k: statements[s].upper for k, s in native.items()}
            details[uid] = {'sql': root['sql'], 'fold': root['fold'], 'window': root['window'], 'native': native,
                            'root_key': root_key, 'selected_keys': selected, 'truth_vector_sha256': vector_digest(truth),
                            'baseline_vector_sha256': vector_digest({k: float(v) for k, v in base.items()})}
            cache = _ReplayCache(engine)
            costs_by_plan = {}
            for mode, slot, key, arm, candidate in _cost_cases(root, selected, native, truth, base, predictions):
                row = {'uid': uid, 'fold': root['fold'], 'mode': mode, 'slot': slot, 'arm': arm, 'native_key': key}
                _score_cost_case(client, cache, root, root_key, base, truth, upper, candidate, row)
                if row['status'] == 'verified':
                    for source, identity in row['plan_digests'].items():
                        cost = row['true_costs'][source]
                        if costs_by_plan.setdefault(identity, cost) != cost:
                            raise ValueError('true cost of a fixed parent plan changed between interventions')
                outcomes.append(row)
            if progress and (index % 8 == 0 or index == len(roots)):
                progress(f'V7 support root {index}/{len(roots)}')
    observations = {sql: {'pg': obs.pg, 'truth': obs.truth, 'baseline': obs.baseline, 'upper': obs.upper,
                          'width': obs.width, 'patch': {a: val[sql] if math.isfinite(val[sql]) else None
                                                      for a, val in predictions.items() if sql in val}}
                    for sql, obs in statements.items()}
    return {'summary': _cost_summaries(outcomes), 'roots': details, 'observations': observations, 'trials': outcomes,
            'missing_root_descriptors': missing_native, 'native_statements': len(needed),
            'added_native_statements': len(supplement), 'exact_count_checks': count_metrics, 'rollback_verified': restored,
            'engine_sha256': engine}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('register','neighbors','costs'))
    cli.add_argument('--directory', type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument('--registration-sha256')
    cli.add_argument('--neighbors-sha256')
    args = cli.parse_args()
    if args.command == 'costs' and not args.neighbors_sha256:
        cli.error('supply the completed neighbor receipt SHA-256')
    if args.command != 'register' and not args.registration_sha256:
        cli.error('supply the premeasurement registration SHA-256')
    print(_run(args.command, args.directory.resolve(), args.registration_sha256, args.neighbors_sha256), flush=True)


if __name__ == "__main__":
    main()
