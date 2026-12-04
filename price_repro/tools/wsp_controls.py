"""Screen engineering support for provisional WSP controls without opening held-out roles."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from math import log
from pathlib import Path
import sqlite3

from price.data import Example
from price.features import featurize
from price.sql import parse_sql
from price.stats import DatabaseStats
from wsp_card.adapters.price_adapter import aligned_price_features, price_pg_log_estimate
from wsp_card.core.subquery_data import make_subquery_record, validation_controls
from tools.wsp_truth import digest


def run(day1, journal_name, min_tables=1):
    base = day1 / 'truth-sports'
    journal = (base / journal_name).resolve()
    if journal.parent != base.resolve() or not journal.is_file():
        raise ValueError('a private Hockey planner journal is required')
    stats = DatabaseStats.from_official(day1 / 'input' / 'hockey')
    with closing(sqlite3.connect(journal.as_uri() + '?mode=ro', uri=True)) as db:
        binding = json.loads(db.execute('SELECT value FROM binding').fetchone()[0])
        if binding['source']['database'] != 'hockey':
            raise ValueError('screening only accepts the nominated Hockey development region')
        candidates = db.execute("SELECT uid,logical_json,status FROM roots "
                                "WHERE region='region' AND logical_json IS NOT NULL").fetchall()
        keys = set()
        for _, logical, _ in candidates:
            keys.update(json.loads(logical))
        states = Counter(state for _, _, state in candidates)
        rows = [row for row in db.execute('SELECT sql,truth,pg_rows,prediction,numeric_ok FROM predictions') if row[0] in keys]
    if not candidates or len(keys) != len(rows):
        raise ValueError('incomplete logical features in the Hockey development journal')
    records, layouts, estimates, prediction_logs, identities = [], {}, {}, {}, {}
    rejected_singletons = rejected_multi = outside_scope = 0
    schema = stats.schema
    for sql, truth, pg, predicted, numeric_ok in rows:
        query = parse_sql(sql, schema)
        if not numeric_ok:
            if len(query.tables) == 1:
                rejected_singletons += 1
            else:
                rejected_multi += 1
            continue
        if len(query.tables) < min_tables:
            outside_scope += 1
            continue
        example = Example(featurize(stats, query, artifact_compat=True), pg)
        layout, vector = aligned_price_features(query, example, bins=stats.bins, artifact_compat=True)
        identity = sha256(sql.encode()).hexdigest()
        record = make_subquery_record(identity, 0, query, true_cardinality=truth,
                                      aligned_feat_vec=vector, model_input=example, database='hockey')
        records.append(record)
        layouts[record.uid] = layout
        estimates[record.uid] = price_pg_log_estimate(example)
        prediction_logs[record.uid] = log(max(1, predicted))
        identities[record.uid] = identity
    controls = validation_controls(records, prediction_logs, alignment_layout_by_uid=layouts,
                                   pg_log_estimate_by_uid=estimates, query_identity_by_uid=identities)
    identified = {record.uid: record for record in records}
    positive = controls.positive_overestimate_uids
    negative = controls.collision_pairs
    summary = {
        'scope': 'provisional Hockey development controls, before formal split and causal Go/Reject',
        'planner_journal_sha256': digest(journal),
        'root_states': dict(states), 'candidate_roots': len(candidates),
        'unique_eligible_logical_subqueries': len(records),
        'minimum_tables_per_control': min_tables, 'eligible_outside_control_scope': outside_scope,
        'invalid_singleton_outputs': rejected_singletons, 'invalid_multi_table_outputs': rejected_multi,
        'provisional_positive_overestimate_subqueries': len(positive),
        'provisional_positive_by_join_count': dict(Counter(identified[uid].num_joins for uid in positive)),
        'provisional_negative_collision_pairs': len(negative),
        'distinct_negative_subqueries': len({uid for pair in negative for uid in (pair.left_uid, pair.right_uid)}),
        'selection_rule': {'overestimate_log_gap_gt': 2.5, 'min_joins': 4,
                           'negative_mean_l1_lt': 0.03, 'negative_truth_ratio_gt': 10,
                           'negative_pg_log_gap_max': log(10)},
    }
    target = base / ('hockey-join-control-screening.json' if min_tables == 2 else 'hockey-control-screening.json')
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    temporary.replace(target)
    print(json.dumps(summary, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day1', type=Path, default=Path('../.runtime/wsp-card/day1'))
    parser.add_argument('--journal', default='hockey-prepared.sqlite')
    parser.add_argument('--joins-only', action='store_true', help='restrict controls to the multi-table PRICE deployment scope')
    args = parser.parse_args()
    run(args.day1, args.journal, min_tables=2 if args.joins_only else 1)


if __name__ == '__main__':
    main()
