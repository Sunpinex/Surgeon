"""Run the first same-database WSP-Card qualification on development support and Golden data."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from math import ceil, exp, floor
import json
import math
import os
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cardest_doctor.integration.audit_inputs import _name, _select, _semantic_key
from price.sql import Column, Join, Predicate, Query, QueryError, parse_sql
from price.stats import DatabaseStats
from wsp_card.core.pg_judge import AuditItem, _q_error
from wsp_card.adapters import aligned_price_features
from wsp_card.core.subquery_data import connected_subqueries, make_subquery_record, render_count_sql
from wsp_card.runs import gate2_cohorts
from wsp_card.runs.gate3_judge import _native_rows
from tools import wsp_same_db_export as export
from tools import wsp_same_db_preflight as preflight
from wsp_card.runs import dev_fdkv_surgery as surgery
from wsp_card.runs import gate1_data

RUNTIME = preflight.RUNTIME
DEFAULT_OUTPUT = RUNTIME / 'p1-same-db-r2'
PREVIOUS = RUNTIME / 'same-db-isolated-r1' / 'registration.json'
SOURCE_PLAN = export.PRE / 'registration.json'
PROVISION = RUNTIME / 'same-db-tpcds-v7-r1' / 'provision_receipt.json'
ECONOMICS = RUNTIME / 'same-db-economics-stats-r1' / 'stats.json'
DESIGN_SHA = '35d989267517bc9017ca497cbb5c1b09792a3dd789e8ca70ee6b28128321673f'
ISOLATED_SHA = '3ee0ee7b101b0414e3a29ba58b3dfdbe780849967f63f5f4becfd015f4a328ff'
GOLDEN_TABLES = ('web_sales', 'promotion', 'web_site')


def _save_p1(path, data):
    try:
        return preflight._save(path, data)
    except FileExistsError:
        raw = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
        pin = sha256(raw).hexdigest()
        gate1_data._check(path, pin)
        return pin


def _check_roles(plan):
    groups = {role: set(group['tables']) for role,group in plan['roles'].items()}
    groups['golden'] = set(GOLDEN_TABLES)
    if len(groups) != 4 or any(tables & others for name,tables in groups.items()
                               for other,others in groups.items() if name != other):
        raise ValueError('role table sets intersect, including singleton signatures')
    return {role: sorted(tables) for role,tables in groups.items()}


def _registration_p1(directory):
    given = {directory/'requested-design.md': DESIGN_SHA, PREVIOUS:ISOLATED_SHA,
             SOURCE_PLAN:export.PREREG_SHA, PROVISION:_P1_GOLDEN_PROVISION_SHA,
             ECONOMICS:_P1_GOLDEN_BASE_SHA, preflight.CHECKPOINT:preflight.WEIGHT_SHA,
             RUNTIME/'same-db-development-r2/registration.json':export.ISOLATED_REFERENCE_SHA}
    for path,digest in given.items():
        gate1_data._check(path,digest)
    stats_manifest = directory/'golden-stats/receipt.json'
    stats_path = directory/'golden-stats/stats.json'
    meta = preflight._json(stats_manifest)
    if meta['base_stats_sha256'] != _P1_GOLDEN_BASE_SHA or meta['provision_sha256'] != _P1_GOLDEN_PROVISION_SHA:
        raise ValueError('new statistics are not derived from the registered sources')
    gate1_data._check(stats_path,meta['stats_sha256'])
    given.update({stats_manifest:gate1_data._digest(stats_manifest),stats_path:meta['stats_sha256']})
    prior = preflight._json(PREVIOUS)
    source_root = preflight.PROJECT/'price_repro'
    for name,h in prior['sources'].items():
        gate1_data._check(source_root/name,h)
    plan = preflight._json(SOURCE_PLAN)
    support = preflight._json(RUNTIME/'same-db-development-r2/registration.json')
    plan['roles']['support']['money_columns'] = {
        v['name']:v['scale'] for v in support['marginals']['support'].values()}
    plan['statistics'] = str(ECONOMICS)
    provision = preflight._json(PROVISION)
    engine = Path(provision['engine_manifest'])
    gate1_data._check(engine, plan['engine_sha256'])
    if str(provision['system_identifier']) != '7715432419815760747':
        raise ValueError('unexpected TPC-DS snapshot')
    if meta['stats_sha256'] != '9f836fbedf05e0645daaf1d39c2477d06c2205654809f292c21534f4f5a17904':
        raise ValueError('unexpected independently reproduced Golden statistics')
    source = gate1_data._digest(Path(__file__))
    policy = {
        'scope':'TPC-DS development support and Golden only',
        'roles':_check_roles(plan), 'snapshot_system_id':str(provision['system_identifier']),
        'engine_sha256':plan['engine_sha256'], 'source_sha256': source, 'existing_sources':prior['sources'],
        'inputs':{str(f):v for f,v in given.items()},
        'support':{'dimensions':plan['roles']['support']['tables'],'draws':5120,
                   'design':'five focal dimensions x two depths x four predicate families x 128 deterministic draws',
                   'eligibility':'Full candidate-pool collision screening, original <0.03 normalized mean L1 and log-truth gap >2, high-error >2, same-structure clean ABS(log-error)<0.3 and truth difference <0.5',
                   'full_group_collision_fraction_max':0.25,'negative_witness_pairs':48,
                   'positive':'48 paired targets in each of four sign/depth groups; two distinct clean controls per target',
                   'blind_rows_per_arm':512,'negative':'retain collision witnesses and their conflicting columns'},
        'golden':{'parents':500,'proper_multitable_per_parent':2,'candidate_limit':18000,
                  'sampling':'deterministic order thresholds in the central 10-90 percent of the observed integer order range; alternating comparison operators, unique thresholds',
                  'normal':'root and both proper multitable queries each have original PRICE Q-error <= exp(0.3)',
                  'coverage':'native V7 baseline replay of every selected parent and both proper multitable children',
                  'imdb_signed_parents':200,'covariance':'uncentered first-token activation second moments; occurrence weights inside each domain and TPC-DS:IMDB domain masses 500:200'},
        'candidate_methods':['original PRICE','original sequential FFN and high_error_weighted head','original sequential FFN and underestimate_boosted head'],
        'admission':'complete bilateral 512-row support views, 500 normal same-db parents and 1000 verified proper occurrences, and 200 previously signed IMDB Golden parents before any fit',
        'official_weights_read_only':True}
    return policy,plan


def _covariance_parts(tpcds_gram, imdb_gram, tpcds_roots=500, imdb_roots=200):
    if (tpcds_gram.shape != imdb_gram.shape or tpcds_gram.ndim != 2
            or tpcds_gram.shape[0] != tpcds_gram.shape[1] or min(tpcds_roots,imdb_roots) <= 0):
        raise ValueError('incompatible domain moments or weights')
    return (tpcds_gram * tpcds_roots + imdb_gram * imdb_roots) / (tpcds_roots + imdb_roots)


@torch.no_grad()
def _p1_covariance(directory, pin, stats):
    local, local_counts = read_p1_golden_proper(directory, stats, registration_sha256=pin)
    cross, cross_counts, _ = export.imdb_development_golden(
        RUNTIME/'day1',preflight.CHECKPOINT,RUNTIME/'day2/imdb-replay-r2',proper_only=True)
    if sum(local_counts) != 1000 or not cross or not all(x.cardinality is None for x in (*local,*cross)):
        raise ValueError('expected all 1000 normal target intermediates and signed feature-only IMDB anchors')
    adapter = export.PRICEAdapter.from_checkpoint(preflight.CHECKPOINT,device='cpu')
    torch.set_num_threads(1)
    layers = {}
    for layer in (surgery.DEFAULT_FFN_LAYER,surgery.DEFAULT_HEAD_LAYER):
        target_g, target_n = surgery.golden_uncentered_covariance(adapter,local,local_counts,layer)
        cross_g, cross_n = surgery.golden_uncentered_covariance(adapter,cross,cross_counts,layer)
        gram = _covariance_parts(target_g,cross_g)
        if not torch.allclose(gram,gram.T) or not torch.isfinite(gram).all() or gram.trace() <= 0:
            raise ValueError('invalid uncentered second moment')
        layers[layer] = {'shape':list(gram.shape),'trace':float(gram.trace()),
                         'sha256_float64_le':sha256(gram.cpu().numpy().astype('<f8').tobytes()).hexdigest(),
                         'tpcds_occurrences':target_n,'imdb_occurrences':cross_n}
    gate1_data._check(preflight.CHECKPOINT,preflight.WEIGHT_SHA)
    return {'registration_sha256':pin,'tpcds_unique':len(local),'tpcds_parents':500,
            'imdb_unique':len(cross),'imdb_parents':200,'domain_weights':[500,200],'layers':layers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('register', 'stats', 'golden', 'support', 'covariance',
                                         'register-negative', 'negative-view'))
    parser.add_argument('--directory',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--registration-sha256')
    args=parser.parse_args()
    directory=args.directory.resolve()
    if args.phase in ('register-negative', 'negative-view'):
        if directory == DEFAULT_OUTPUT.resolve():
            parser.error('select a separate output directory for the original-rule negative arm')
        policy = _original_negative_policy()
        if args.phase == 'register-negative':
            directory.mkdir(mode=0o700, parents=False, exist_ok=True)
            print(_save_p1(directory/'registration.json', policy))
        else:
            if not args.registration_sha256:
                parser.error('supply the registration SHA-256')
            _, evidence = _load_original_negative(directory, args.registration_sha256)
            print(_save_p1(directory/'view.json', evidence))
        return
    if args.phase == 'stats':
        result=build_p1_golden_stats(ECONOMICS,PROVISION,directory/'golden-stats')
        print(result['stats_sha256'])
        return
    policy,plan=_registration_p1(directory)
    if args.phase=='register':
        print(_save_p1(directory/'registration.json',policy))
        return
    pin=args.registration_sha256
    if not pin:
        parser.error('supply the registration SHA-256')
    gate1_data._check(directory/'registration.json',pin)
    if policy != preflight._json(directory/'registration.json'):
        raise ValueError('source or protocol differs from registration')
    torch.set_num_threads(1)
    if args.phase=='support':
        stats=DatabaseStats.load(ECONOMICS)
        adapter=export.PRICEAdapter.from_checkpoint(preflight.CHECKPOINT,device='cpu')
        with export._tpcds(plan) as client:
            result=p1_support_capacity(directory,client,stats,plan['roles']['support'],adapter,registration_sha256=pin)
        print(_save_p1(directory/'support-summary.json',{'registration_sha256':pin,'result':result}))
    else:
        data=directory/'golden-stats'
        receipt=preflight._json(data/'receipt.json')
        gate1_data._check(data/'stats.json',receipt['stats_sha256'])
        stats=DatabaseStats.load(data/'stats.json')
        if args.phase=='golden':
            order=receipt['columns']['web_sales']['ws_order_number']
            result=export_p1_golden(directory,plan,stats,registration_sha256=pin,order_bounds=(order['min'],order['max']))
            print(_save_p1(directory/'golden-summary.json',{'registration_sha256':pin,'result':result}))
        else:
            print(_save_p1(directory/'covariance.json',_p1_covariance(directory,pin,stats)))
_P1_GOLDEN_BASE_SHA = "bb5f84632049ccfc8fa3abb5cf3ee814bea5a8c12c8caa930ff3efa72f5384e8"
_P1_GOLDEN_PROVISION_SHA = "b80f3a1acd3eb8f14492dc42545922306a539964f1b9bde2f77be4fad928f53a"
_P1_GOLDEN_FIELDS = {
    "web_sales": ("ws_order_number", "ws_promo_sk", "ws_web_site_sk"),
    "promotion": ("p_promo_sk",),
    "web_site": ("web_site_sk",),
}


def _p1_project_golden_table(table, provision, projected):
    """Hash the exact DSGen bytes supplying each projected integer histogram."""
    from hashlib import sha256
    from pathlib import Path

    names = _P1_GOLDEN_FIELDS[table]
    ddl = provision["columns"][table]
    indexes = [next(i for i, spec in enumerate(ddl) if spec[0] == name) for name in names]
    if any(ddl[i][1] != "integer" for i in indexes):
        raise ValueError("expected integer Golden domains in the registered snapshot")
    info = {name: {"non_null": 0, "null": 0, "min": None, "max": None} for name in names}
    digest = sha256()
    rows = size = 0
    source = Path(provision["source_directory"]) / "data" / (table + ".dat")
    with source.open("rb") as original, (projected / (table + ".csv")).open("xb") as output:
        output.write((",".join(names) + "\n").encode("ascii"))
        for raw in original:
            digest.update(raw)
            rows += 1
            size += len(raw)
            cells = raw.rstrip(b"\r\n").split(b"|")
            if len(cells) == len(ddl) + 1 and cells[-1] == b"":
                cells.pop()
            if len(cells) != len(ddl):
                raise ValueError(f"Golden source row width differs in {table}")
            values = [cells[i] for i in indexes]
            for name, text in zip(names, values, strict=True):
                field = info[name]
                if not text:
                    field["null"] += 1
                    continue
                value = int(text)
                field["non_null"] += 1
                if field["min"] is None or value < field["min"]:
                    field["min"] = value
                if field["max"] is None or value > field["max"]:
                    field["max"] = value
            output.write(b",".join(values) + b"\n")
    source_pin = {"sha256": digest.hexdigest(), "rows": rows, "bytes": size}
    if source_pin != provision["files"][table]:
        raise ValueError(f"Golden snapshot SHA, row or byte count differs for {table}")
    return info, source_pin


def build_p1_golden_stats(base_stats, provision_file, output):
    """Extend the locked 40-bin PRICE statistics in a separate, atomically published directory."""
    import errno
    import math
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from price.sql import Column, Join
    from price.stats import DatabaseStats, build_stats
    from tools import wsp_same_db_preflight as preflight
    from wsp_card.runs import gate1_data

    base_stats, provision_file, output = map(Path, (base_stats, provision_file, output))
    gate1_data._check(base_stats, _P1_GOLDEN_BASE_SHA)
    gate1_data._check(provision_file, _P1_GOLDEN_PROVISION_SHA)
    provision = preflight._json(provision_file)
    original = DatabaseStats.load(base_stats)
    if original.bins != 40:
        raise ValueError("Golden statistics need the registered 40-bin base")
    joins = [Join(Column("web_sales", "ws_promo_sk"), Column("promotion", "p_promo_sk")),
             Join(Column("web_sales", "ws_web_site_sk"), Column("web_site", "web_site_sk"))]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".golden-stats-") as temporary:
        scratch = Path(temporary)
        projected, stage = scratch / "projection", scratch / "result"
        projected.mkdir()
        stage.mkdir(mode=0o700)
        columns, sources = {}, {}
        for table in _P1_GOLDEN_FIELDS:
            columns[table], sources[table] = _p1_project_golden_table(table, provision, projected)
        golden = build_stats(projected, bins=40, joins=joins)
        result = DatabaseStats.load(base_stats)
        for table, fields in columns.items():
            total = golden.sizes[table]
            if result.sizes.setdefault(table, total) != total or total != sources[table]["rows"]:
                raise ValueError(f"Golden base-table size differs for {table}")
            registered = result.columns.setdefault(table, {})
            for name, field in fields.items():
                histogram = golden.columns[table][name]
                if (len(histogram.edges) != 41 or len(histogram.counts) != 40
                        or histogram.histogram_rows != total or sum(histogram.counts) != field["non_null"]
                        or field["null"] + field["non_null"] != total or not field["non_null"]):
                    raise ValueError(f"Golden histogram mass or denominator differs for {table}.{name}")
                if registered.setdefault(name, histogram) != histogram:
                    raise ValueError(f"existing Golden histogram differs for {table}.{name}")
        # Native statistics iterate a set of joins. Keep file fingerprints stable across processes.
        for edge in sorted(golden.fanouts, key=lambda e: tuple((c.table,c.name) for c in e)):
            directions = golden.fanouts[edge]
            if any(len(v) != 40 or not all(math.isfinite(x) and x >= 0 for x in v) for v in directions):
                raise ValueError("invalid directed Golden fanout")
            if edge in result.fanouts:
                raise ValueError("expected two new Golden edges")
            result.fanouts[edge] = directions
        if len(result.fanouts) != len(original.fanouts) + 2:
            raise ValueError("incomplete Golden fanout coverage")
        result.save(stage / "stats.json")
        restored = DatabaseStats.load(stage / "stats.json")
        if (restored != result or any(restored.sizes[t] != n for t, n in original.sizes.items())
                or any(restored.columns[t][c] != h for t, cs in original.columns.items() for c, h in cs.items())
                or any(restored.fanouts[edge] != v for edge, v in original.fanouts.items())):
            raise ValueError("pre-existing PRICE statistics changed")
        receipt = {"base_stats_sha256": _P1_GOLDEN_BASE_SHA, "provision_sha256": _P1_GOLDEN_PROVISION_SHA,
                   "stats_sha256": gate1_data._digest(stage / "stats.json"), "bins": 40,
                   "source_tables": sources, "columns": columns,
                   "fanout_edges": [[[j.left.table, j.left.name], [j.right.table, j.right.name]] for j in joins]}
        receipt_pin = preflight._save(stage / "receipt.json", receipt)
        if not output.exists():
            try:
                stage.rename(output)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
        gate1_data._check(output / "receipt.json", receipt_pin)
        gate1_data._check(output / "stats.json", receipt["stats_sha256"])
    return receipt


_GOLD_FACT = 'web_sales'
_GOLD_ORDER = 'ws_order_number'
_GOLD_DIMS = (('promotion', 'ws_promo_sk', 'p_promo_sk'), ('web_site', 'ws_web_site_sk', 'web_site_sk'))
_GOLD_TABLES = frozenset((_GOLD_FACT, *(d[0] for d in _GOLD_DIMS)))
_GOLD_JOINS = tuple(Join(Column(_GOLD_FACT, fk), Column(dim, pk)) for dim, fk, pk in _GOLD_DIMS)
_GOLD_SEED = 20261204
_GOLD_Q = exp(.3)


def _p1_golden_draws(order_bounds, count):
    lo, hi = order_bounds
    if type(lo) is not int or type(hi) is not int or lo >= hi or type(count) is not int or count < 1:
        raise ValueError('invalid Golden order bounds or pool size')
    low = lo + ceil((hi - lo) * .1)
    high = lo + floor((hi - lo) * .9)
    if high - low + 1 < count:
        raise ValueError('insufficient distinct Golden order thresholds')
    order = random.Random(_GOLD_SEED).sample(range(low, high+1), count)
    for i, value in enumerate(order):
        predicate = Predicate(Column(_GOLD_FACT, _GOLD_ORDER), '<=' if i % 2 == 0 else '>=', value)
        q = Query(tuple(sorted(_GOLD_TABLES)), _GOLD_JOINS, (predicate,))
        parts = connected_subqueries(q)
        children = sorted(render_count_sql(x) for x in parts if len(x.tables) == 2)
        # Canonicalize the root and its children using the identical logical enumeration.
        root, = (render_count_sql(x) for x in parts if len(x.tables) == 3)
        if len(set(children)) != 2:
            raise ValueError('Golden root needs two distinct proper multitable subqueries')
        yield f'golden-web-{i:05d}', root, children


class _P1GoldenCounts:
    """Exact root and proper counts via the four FK-match counts in each order-number group."""

    def __init__(self, client, sizes):
        self.client = client
        self.sizes = {t:int(sizes[t]) for t in _GOLD_TABLES}
        self.checks = 0
        self.fallback = 0
        self.edges = {frozenset((j.left, j.right)):1 << i for i,j in enumerate(_GOLD_JOINS)}
        cursor = client.cursor
        cursor.execute("SELECT current_setting('transaction_read_only'),current_setting('transaction_isolation')")
        if tuple(cursor.fetchone()) != ('on','repeatable read'):
            raise ValueError('verified read-only snapshot required')
        for dim, _, pk in _GOLD_DIMS:
            cursor.execute(f'SELECT COUNT(*), COUNT({pk}), COUNT(DISTINCT {pk}) FROM public.{dim}')
            if tuple(cursor.fetchone()) != (self.sizes[dim],)*3:
                raise ValueError('Golden joins require the bound unique non-null dimension keys')
        cursor.execute('''SELECT w.ws_order_number, COUNT(*), COUNT(p.p_promo_sk), COUNT(s.web_site_sk),
                COUNT(CASE WHEN p.p_promo_sk IS NOT NULL AND s.web_site_sk IS NOT NULL THEN 1 END)
            FROM public.web_sales w
            LEFT JOIN public.promotion p ON p.p_promo_sk=w.ws_promo_sk
            LEFT JOIN public.web_site s ON s.web_site_sk=w.ws_web_site_sk
            GROUP BY w.ws_order_number ORDER BY w.ws_order_number''')
        values = cursor.fetchall()
        self.all_orders = np.asarray([v[1:] for v in values], dtype=np.int64).reshape(-1,4).sum(axis=0)
        if int(self.all_orders[0]) != self.sizes[_GOLD_FACT]:
            raise ValueError('Golden fact cardinality differs from registered snapshot')
        regular = [v for v in values if v[0] is not None]
        self.keys = np.array([v[0] for v in regular],dtype=np.int64)
        if np.any(np.diff(self.keys)<=0):
            raise ValueError('unexpected order grouping')
        counts = np.asarray([v[1:] for v in regular],dtype=np.int64).reshape(-1,4)
        self.prefix = np.vstack((np.zeros((1,4), dtype=np.int64),counts.cumsum(axis=0)))

    def _direct(self, q):
        self.client.cursor.execute(_select(q, True))
        count, = self.client.cursor.fetchone()
        if type(count) is not int or count < 0:
            raise ValueError('invalid native Golden COUNT')
        return count

    def count(self, q):
        tables = set(q.tables)
        if not tables or len(tables)!=len(q.tables) or not tables <= _GOLD_TABLES:
            raise ValueError('Golden query escapes registered tables')
        if _GOLD_FACT not in tables:
            if len(tables)==1 and not q.filters and not q.joins:
                return self.sizes[next(iter(tables))]
        else:
            masks = [self.edges.get(frozenset((e.left,e.right))) for e in q.joins]
            if all(bit is not None for bit in masks) and len(set(masks))==len(masks)==len(tables)-1:
                mask = sum(masks)
                if not q.filters:
                    return int(self.all_orders[mask])
                if len(q.filters)==1:
                    p, = q.filters
                    if p.column == Column(_GOLD_FACT,_GOLD_ORDER) and type(p.value) is int:
                        if p.op == '<=':
                            return int(self.prefix[np.searchsorted(self.keys,p.value,side='right'),mask])
                        if p.op == '>=':
                            return int(self.prefix[-1,mask]-self.prefix[np.searchsorted(self.keys,p.value),mask])
        self.fallback += 1
        return self._direct(q)

    def check(self, q):
        result = self.count(q)
        if result != self._direct(q):
            raise ValueError('Golden prefix count disagrees with PostgreSQL COUNT(*)')
        self.checks += 1
        return result


def _golden_native_trial(client, stats, adapter, counter, statements, uid, kind, sql):
    try:
        root_key, mapping = export._native(client,sql,parse_sql(sql,stats.schema),stats.schema)
    except QueryError as exc:
        return {'status':'discovery_refused','reason':str(exc)}, {}
    export._add_statements(statements,mapping.values(),client,counter,stats,adapter)
    truth = {key:statements[s].truth for key,s in mapping.items()}
    base = {key:statements[s].baseline for key,s in mapping.items()}
    upper = {key:statements[s].upper for key,s in mapping.items()}
    item = AuditItem(uid, 'golden', kind, sql, root_key, truth, base, base, upper)
    result, refused, reasons = _native_rows(client,[item],allow_frozen=False)
    if refused == 1 and not result:
        return {'status':'replay_refused','reasons':reasons,'root_key':root_key},mapping
    if len(result)!=1 or refused or result[0]['plan_changed'] or result[0]['true_costs']['baseline']!=result[0]['true_costs']['candidate']:
        raise ValueError('Golden PRICE self-comparison failed')
    return {'status':'verified','root_key':root_key,'native':result[0]},mapping


def _save_golden_db(path, selected, statements, trials):
    with closing(sqlite3.connect(path)) as db:
        db.executescript('''
          PRAGMA foreign_keys=ON;
          CREATE TABLE statements(sql TEXT PRIMARY KEY, pg INTEGER NOT NULL, truth INTEGER NOT NULL,
              baseline REAL NOT NULL, upper_decimal TEXT NOT NULL, width INTEGER NOT NULL);
          CREATE TABLE roots(uid TEXT PRIMARY KEY, ordinal INTEGER NOT NULL UNIQUE, sql TEXT NOT NULL UNIQUE REFERENCES statements(sql));
          CREATE TABLE children(uid TEXT NOT NULL REFERENCES roots(uid), slot INTEGER NOT NULL,
              sql TEXT NOT NULL REFERENCES statements(sql), PRIMARY KEY(uid,slot),UNIQUE(uid,sql));
          CREATE TABLE native(uid TEXT NOT NULL REFERENCES roots(uid), slot INTEGER NOT NULL,
              sql TEXT NOT NULL REFERENCES statements(sql), outcome TEXT NOT NULL, descriptor TEXT NOT NULL, PRIMARY KEY(uid,slot));
        ''')
        used = {sql for _,s,cs in selected for sql in (s,*cs)}
        for _,_,_,_,mapping in trials:
            used.update(mapping.values())
        db.executemany('INSERT INTO statements VALUES(?,?,?,?,?,?)',
                       ((s,statements[s].pg,statements[s].truth,statements[s].baseline,
                         str(statements[s].upper),statements[s].width) for s in sorted(used)))
        for i,(uid,root,children) in enumerate(selected):
            db.execute('INSERT INTO roots VALUES(?,?,?)',(uid,i,root))
            db.executemany('INSERT INTO children VALUES(?,?,?)',((uid,j,s) for j,s in enumerate(children,1)))
        db.executemany('INSERT INTO native VALUES(?,?,?,?,?)',
                       ((u,j,s,json.dumps(outcome,sort_keys=True),json.dumps(mapping,sort_keys=True))
                        for u,j,s,outcome,mapping in trials))
        db.commit()
        if db.execute('PRAGMA integrity_check').fetchone()!=('ok',) or db.execute('PRAGMA foreign_key_check').fetchone():
            raise ValueError('Golden evidence SQLite integrity failed')


@torch.no_grad()
def export_p1_golden(directory, plan, stats, *, registration_sha256, order_bounds, quota=500, pool=18000, progress=print):
    """Select on root and both strict children, then audit every selected SQL on live V7."""
    final = Path(directory)/'golden'
    if quota<1 or quota>pool:
        raise ValueError('invalid registered Golden quota')
    params = {'registration_sha256':registration_sha256,'quota':quota,'candidate_pool':pool,
              'order_bounds':list(order_bounds),'seed':_GOLD_SEED,'max_q_error':_GOLD_Q}
    if final.exists():
        receipt = export.preflight._json(final/'receipt.json')
        if receipt['parameters'] != params:
            raise ValueError('Golden receipt belongs to a different registered design')
        export.gate1_data._check(final/'evidence.sqlite',receipt['sqlite_sha256'])
        return receipt
    torch.set_num_threads(1)
    adapter = export.PRICEAdapter.from_checkpoint(export.preflight.CHECKPOINT,device='cpu')
    from itertools import islice
    candidates = iter(_p1_golden_draws(order_bounds,pool))
    selected, trials, statements = [], [], {}
    examined = 0
    reject = Counter()
    with export._tpcds(plan) as client:
        engine = client.deployment['deployment_manifest_sha256']
        counter = _P1GoldenCounts(client,stats.sizes)
        while len(selected) < quota:
            batch = list(islice(candidates,64))
            if not batch:
                break
            export._add_statements(statements,[sql for _,s,cs in batch for sql in (s,*cs)],
                                        client,counter,stats,adapter)
            for uid,root,children in batch:
                examined += 1
                errors = [_q_error(statements[s].baseline,statements[s].truth) for s in (root,*children)]
                if max(errors)>_GOLD_Q:
                    reject['root_outside'] += int(errors[0]>_GOLD_Q)
                    reject['either_child_outside'] += int(max(errors[1:])>_GOLD_Q)
                    continue
                if len(selected)%100 == 0:
                    for sql in (root,*children):
                        counter.check(parse_sql(sql,stats.schema))
                selected.append((uid,root,children))
                if len(selected)==quota:
                    break
            if progress and (examined//500!=(examined-len(batch))//500 or len(selected)==quota):
                progress(f'Golden candidates examined {examined}/{pool}, eligible {len(selected)}/{quota}')
        for i,(uid,root,children) in enumerate(selected,1):
            for slot,sql in enumerate((root,*children)):
                status,mapping = _golden_native_trial(client,stats,adapter,counter,statements,
                                     uid if slot==0 else f'{uid}-child-{slot}', 'root' if slot==0 else 'subquery',sql)
                trials.append((uid,slot,sql,status,mapping))
            if progress and i%100==0:
                progress(f'Golden V7 replay {i}/{len(selected)} parents and both children')
    root_coverage = Counter(t[3]['status'] for t in trials if t[1]==0)
    child_coverage = Counter(t[3]['status'] for t in trials if t[1]!=0)
    weights = Counter(sql for _,_,children in selected for sql in children)
    root_correct = [_q_error(statements[s].baseline,statements[s].truth) for _,s,_ in selected]
    child_correct = [_q_error(statements[s].baseline,statements[s].truth) for _,_,cs in selected for s in cs]
    passed = len(selected)==quota and root_coverage['verified']==quota and child_coverage['verified']==2*quota
    with TemporaryDirectory(dir=directory,prefix='golden-stage-') as tmp:
        stage=Path(tmp)/'golden'
        stage.mkdir(mode=0o700)
        db_path = stage/'evidence.sqlite'
        _save_golden_db(db_path,selected,statements,trials)
        os.chmod(db_path,0o400)
        receipt = {'parameters':params,'eligible_for_fit':passed,'quota_met':len(selected)==quota,
                   'parents_selected':len(selected),'candidate_prefix_examined':examined,'candidate_rejections':dict(reject),
                   'proper_unique_sql':len(weights),'proper_occurrences':sum(weights.values()),
                   'native_root':dict(root_coverage),'native_proper':dict(child_coverage),
                   'maximum_selected_q':{'parents':max(root_correct,default=None),'proper':max(child_correct,default=None)},
                   'direct_count_checks':counter.checks,'native_fallback_counts':counter.fallback,
                   'engine_sha256':engine,'official_checkpoint_sha256':export.preflight.WEIGHT_SHA,
                   'sqlite_sha256':export.gate1_data._digest(db_path)}
        export.preflight._save(stage/'receipt.json',receipt)
        stage.rename(final)
    return receipt


def read_p1_golden_proper(directory, stats, *, registration_sha256):
    """Return unlabeled native examples and the actual parent occurrence count for each."""
    final=Path(directory)/'golden'
    info=export.preflight._json(final/'receipt.json')
    if not info['eligible_for_fit'] or info['parameters']['registration_sha256']!=registration_sha256:
        raise ValueError('registered Golden replay and selection quotas are required for fitting')
    export.gate1_data._check(final/'evidence.sqlite',info['sqlite_sha256'])
    uri=(final/'evidence.sqlite').resolve().as_uri()+'?mode=ro&immutable=1'
    with closing(sqlite3.connect(uri,uri=True)) as db:
        if db.execute('SELECT COUNT(*) FROM roots').fetchone()!=(info['parameters']['quota'],):
            raise ValueError('incorrect Golden parent denominator')
        rows=db.execute('SELECT c.sql,s.pg,COUNT(*) FROM children c JOIN statements s ON c.sql=s.sql '
                        'WHERE s.width=2 GROUP BY c.sql,s.pg ORDER BY c.sql').fetchall()
    if len(rows)!=info['proper_unique_sql'] or sum(n for _,_,n in rows)!=2*info['parameters']['quota']:
        raise ValueError('incomplete proper Golden occurrences')
    return tuple(export._example(s,pg,stats) for s,pg,_ in rows), tuple(n for _,_,n in rows)


_P1_FIELDS = ('cr_order_number', 'cr_return_quantity', 'cr_return_amount', 'cr_return_amt_inc_tax')
_P1_FAMILIES = ('order', 'order_quantity', 'order_amount', 'order_paired_amount')
_P1_GROUPS = ('over_join3orless', 'under_join3orless', 'over_join4plus', 'under_join4plus')
_P1_NULL = -2147483649


def _p1_observations(client, stats, spec):
    fact = spec['fact']
    edges = tuple((e['from'][1], *e['to']) for e in spec['edges'])
    allowed = export.preflight.ROLE_DESIGN['support']
    if (fact != allowed[0] or tuple(x[1] for x in edges) != allowed[3] or
            any(e['from'][0] != fact for e in spec['edges'])):
        raise ValueError('unexpected TPC-DS support star')
    cursor = client.cursor
    cursor.execute("SELECT current_setting('transaction_read_only'), current_setting('transaction_isolation')")
    if tuple(cursor.fetchone()) != ('on','repeatable read'):
        raise ValueError('P1 support requires a read-only repeatable-read snapshot')
    pks = {}
    for _, table, pk in edges:
        cursor.execute(f'SELECT {_name(pk)} FROM public.{_name(table)} ORDER BY {_name(pk)}')
        keys = np.asarray([v for (v,) in cursor.fetchall()], dtype=np.int64)
        if len(keys) != stats.sizes[table] or not len(keys) or np.any(keys[1:] <= keys[:-1]):
            raise ValueError('dimension primary keys do not match snapshot')
        pks[table] = keys
    fields = (*_P1_FIELDS, *(fk for fk, _, _ in edges))
    def field(name):
        value = f'({_name(name)}*100)::bigint' if name in _P1_FIELDS[2:] else _name(name)
        return f'COALESCE({value},{_P1_NULL})'
    cursor.execute(f"SELECT {', '.join(field(name) for name in fields)} FROM public.{_name(fact)}")
    matrix = np.asarray(cursor.fetchall(), dtype=np.int64)
    if matrix.shape != (stats.sizes[fact],len(fields)):
        raise ValueError('support fact projection size differs from snapshot')
    fact_values = dict(zip(fields, matrix.T, strict=True))
    matches = {table: np.isin(fact_values[fk],pks[table]) for fk, table, _ in edges}
    marginals = {k: np.sort(fact_values[k][fact_values[k] != _P1_NULL]) for k in _P1_FIELDS}
    if any(not len(v) for v in marginals.values()):
        raise ValueError('missing support marginal')
    return fact_values, pks, matches, marginals, edges


def _p1_window(values, center, fraction):
    lower = min(max(0.,center-fraction/2),1-fraction)
    last = len(values)-1
    return int(values[round(last*lower)]), int(values[round(last*(lower+fraction))])


def _p1_draws(spec, pks, marginals, edges):
    """A fixed population of marginal windows. No joint counts or model labels enter the draw."""
    fact = spec['fact']
    for fk, focus, pk in edges:
        for depth in (1,4):
            chosen = [(fk,focus,pk)] + [edge for edge in edges if edge[1] != focus][:depth-1]
            tables = tuple(sorted([fact, *(e[1] for e in chosen)]))
            joins = tuple(Join(Column(fact,f), Column(t,p)) for f,t,p in chosen)
            for family in _P1_FAMILIES:
                seed = sha256(f'p1-support-v1:{focus}:{depth}:{family}'.encode()).digest()
                rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed[:16],'big')))
                for i in range(128):
                    order_frac = (.000125,.001,.005,.03,.12,.3,.6,.9)[i%8]
                    dim_frac = (.015,.125,.375,.75)[(i//8)%4]
                    bounds = [(focus,pk,*_p1_window(pks[focus],rng.random(),dim_frac)),
                              (fact,_P1_FIELDS[0],*_p1_window(marginals[_P1_FIELDS[0]],rng.random(),order_frac))]
                    width = (.002,.015,.08,.35)[(i//32+i%3)%4]
                    ctr = rng.random()
                    if family != 'order':
                        k = _P1_FIELDS[1] if family=='order_quantity' else _P1_FIELDS[2]
                        bounds.append((fact,k,*_p1_window(marginals[k],ctr,width)))
                    if family=='order_paired_amount':
                        k = _P1_FIELDS[3]
                        center = ctr + width * (-1.,-.35,0.,.35,1.)[i%5]
                        bounds.append((fact,k,*_p1_window(marginals[k],center,width)))
                    preds = tuple(Predicate(Column(t,c),op,
                                            val/100 if c in _P1_FIELDS[2:] else val)
                                  for t,c,lo,hi in bounds for op,val in (('>=',lo),('<=',hi)))
                    yield family, chosen, bounds, render_count_sql(Query(tables,joins,preds))


def _p1_exact(dims, bounds, fact_values, matches):
    fk_map = {table:fk for fk,table,_ in dims}
    mask = np.logical_and.reduce([matches[table] for table in fk_map])
    for table,column,lo,hi in bounds:
        values = fact_values[fk_map[table] if table in fk_map else column]
        mask &= (values>=lo) & (values<=hi)
    return int(mask.sum())


def _p1_rows(sql_rows, stats):
    result = {}
    for sid, item in sql_rows.items():
        sql, pg, truth, base = (item[k] for k in ('sql','pg','truth','baseline'))
        if sha256(sql.encode()).hexdigest() != sid:
            raise ValueError('P1 statement identifier mismatch')
        q = parse_sql(sql, stats.schema)
        ex = export._example(sql, pg, stats)
        layout, vec = aligned_price_features(q, ex, bins=stats.bins, artifact_compat=True)
        rec = make_subquery_record(sid,0,q,true_cardinality=truth,aligned_feat_vec=vec,model_input=ex,database='tpcds')
        upper = math.prod(stats.sizes[t] for t in q.tables)
        if not math.isfinite(base) or not 0 <= base <= upper or not 0 <= truth <= upper:
            raise ValueError('P1 PRICE estimate or exact count outside physical bounds')
        result[sid] = gate1_data.SupportRow(sid,'tpcds',rec,ex,layout,truth,base,base,upper,len(q.tables))
    return result


def _p1_spread(group, selected, candidates, pairs):
    """Select targets with shared equally eligible controls to budget both 512-row views."""
    remaining = set(candidates)
    chosen = []
    while remaining and len(chosen) < 48:
        uid = min(remaining, key=lambda x: (len(set(pairs[x])-selected), sha256((group+x).encode()).digest()))
        selected.update((uid,*pairs[uid]))
        remaining.remove(uid)
        chosen.append(uid)
    return chosen


def _p1_capacity(rows):
    statement_for_record = {row.record.uid: sid for sid,row in rows.items()}
    if len(statement_for_record) != len(rows) or any(sid != row.statement_id for sid,row in rows.items()):
        raise ValueError('expected one support statement per diagnostic record')
    scores = {row.record.uid:math.log(max(1.,row.baseline)) for row in rows.values()}
    evidence = surgery._SameDatabaseSupport(list(rows.values()), scores)
    clean = {statement_for_record[r.uid] for r in evidence.clean if not evidence.collides(r.uid)}
    sizes = {g:dict(high=0,colliding=0,matched_noncollision=0,positive_truth_matched=0) for g in _P1_GROUPS}
    targets = defaultdict(list)
    eligible_pairs = {}
    by_structure = defaultdict(list)
    high_groups = {}
    for uid in sorted(rows):
        record_id = rows[uid].record.uid
        by_structure[evidence.structure[record_id]].append(uid)
        err = evidence.error[record_id]
        if abs(err)<=2:
            continue
        row=rows[uid]
        group=('over' if err>0 else 'under')+('_join3orless' if row.record.num_joins<=3 else '_join4plus')
        high_groups[uid]=group
        stat=sizes[group]
        stat['high']+=1
        if evidence.collides(record_id):
            stat['colliding']+=1
            continue
        pair = tuple(statement_for_record[r.uid] for r in evidence.controls(record_id))
        if len(pair)==2:
            targets[group].append(uid)
            eligible_pairs[uid]=pair
            stat['matched_noncollision']+=1
            stat['positive_truth_matched']+=int(row.truth>0)
    positive=set()
    chosen={g:_p1_spread(g,positive,targets[g],eligible_pairs) for g in _P1_GROUPS}
    positive_reasons=[]
    for g,s in sizes.items():
        if len(chosen[g])<48:
            positive_reasons.append(g+': fewer than 48 matched noncollision targets')
        if s['high'] and s['colliding']>.25*s['high']:
            positive_reasons.append(g+': registered group collision fraction exceeds 0.25')
    if len(positive)>512:
        positive_reasons.append('matched targets and their two controls exceed 512')
    negative=set()
    witnesses=[]
    structures=Counter()
    for uid in gate2_cohorts._rank(high_groups,'p1-negative-high-order-v1'):
        record_id = rows[uid].record.uid
        if not evidence.collides(record_id) or uid in negative:
            continue
        row=rows[uid].record
        key=evidence.structure[record_id]
        for peer in by_structure[key]:
            if peer in negative:
                continue
            other=rows[peer].record
            gap=abs(row.true_log_card-other.true_log_card)
            if gap<=2:
                continue
            distance=float(np.abs(row.aligned_feat_vec-other.aligned_feat_vec).mean())
            if distance<.03:
                witnesses.append(dict(target=uid,partner=peer,mean_l1=distance,log_truth_gap=gap,
                                     group=high_groups[uid]))
                structures[gate2_cohorts._relation_names(key)]+=1
                negative.update((uid,peer))
                break
        if len(witnesses)==48:
            break
    neg_reasons=[] if len(witnesses)==48 else ['fewer than 48 disjoint high-error collision witnesses']
    result={}
    for name,required,reasons in [('positive',positive,positive_reasons),('negative',negative,neg_reasons)]:
        filler=gate2_cohorts._rank(clean-required,'p1-support-clean-v1')
        view = required | set(filler[:max(0,512-len(required))])
        if len(view)!=512:
            reasons.append('exact 512-row view is infeasible with eligible clean background')
        ids=gate2_cohorts._rank(view,gate2_cohorts._ORDER) if not reasons else []
        result[name]=dict(capacity_qualified=not reasons,reasons=reasons,selected=ids,
                          selected_sha256=sha256('\0'.join(ids).encode()).hexdigest() if ids else None,
                          required_rows=len(required),padding_clean=len(ids)-len(required) if ids else 0)
    result['positive'].update(groups=chosen,matched_pairs={u:eligible_pairs[u] for ids in chosen.values() for u in ids})
    result['negative'].update(witnesses=witnesses,conflicting_structures=[
        dict(tables=list(t),filter_columns=list(c),witness_pairs=n) for (t,c),n in structures.most_common()])
    total={k:sum(s[k] for s in sizes.values()) for k in ('high','colliding','matched_noncollision','positive_truth_matched')}
    return dict(pool_size=len(rows),groups=sizes,high_error_totals=total,colliding_rows=len(evidence.collisions),
                clean_noncollision_rows=len(clean),views=result,
                both_512=all(v['capacity_qualified'] for v in result.values()))


@torch.no_grad()
def p1_support_capacity(directory, client, stats, support_spec, adapter, *, registration_sha256):
    from tools import wsp_same_db_preflight as preflight
    fact_values,pks,matches,marginals,edges=_p1_observations(client,stats,support_spec)
    drafts={}
    semantic=set()
    draws,checks=0,0
    for family,dims,bounds,sql in _p1_draws(support_spec,pks,marginals,edges):
        draws+=1
        if draws % 1024 == 0:
            print(f'P1 support {draws}/5120 candidates', flush=True)
        query=parse_sql(sql,stats.schema)
        key=_semantic_key(query)
        if key in semantic:
            continue
        semantic.add(key)
        truth=_p1_exact(dims,bounds,fact_values,matches)
        checked = draws==1 or draws%97==0 or draws==5120
        if checked:
            client.cursor.execute(_select(query,True))
            if tuple(client.cursor.fetchone()) != (truth,):
                raise ValueError('support exact projection disagrees with direct PostgreSQL COUNT')
            checks+=1
        sid=sha256(sql.encode()).hexdigest()
        drafts[sid]=dict(family=family,sql=sql,pg=export.estimate(client.cursor,query),truth=truth,
                         direct_count_checked=checked)
    if draws!=5120:
        raise ValueError('registered support candidate universe differs')
    ordered=sorted(drafts)
    for first in range(0,len(ordered),96):
        ids=ordered[first:first+96]
        values=adapter.predict_cardinalities([export._example(drafts[s]['sql'],drafts[s]['pg'],stats) for s in ids])
        for uid,value in zip(ids,values,strict=True):
            drafts[uid]['baseline']=float(value)
    result=_p1_capacity(_p1_rows(drafts,stats))
    data=dict(registration_sha256=registration_sha256,observations=drafts,views=result['views'])
    name='p1-support-observations.json'
    path=Path(directory)/name
    if path.exists():
        if preflight._json(path)!=json_compatible_p1(data):
            raise ValueError('existing P1 support observations differ')
        pin=gate1_data._digest(path)
    else:
        pin=preflight._save(path,data)
    result.update(registration_sha256=registration_sha256,planned_draws=draws,
                  semantic_duplicates=draws-len(drafts),direct_pg_count_checks=checks,
                  private_observations_file=name, private_observations_sha256=pin)
    return result


def json_compatible_p1(data):
    import json
    return json.loads(json.dumps(data,allow_nan=False))


def read_p1_blind_view(directory, stats, kind, *, report, registration_sha256):
    """Return only the requested operator-assigned blind cohort, using the authenticated private evidence."""
    from tools import wsp_same_db_preflight as preflight
    if kind not in ('positive','negative') or report['registration_sha256']!=registration_sha256:
        raise ValueError('unregistered P1 cohort request')
    path=Path(directory)/'p1-support-observations.json'
    gate1_data._check(path,report['private_observations_sha256'])
    data=preflight._json(path)
    v=data['views'][kind]
    if data['registration_sha256']!=registration_sha256 or not v['capacity_qualified']:
        raise ValueError('P1 cohort did not meet the fixed capacity gates')
    ids=v['selected']
    if len(set(ids))!=512 or sha256('\0'.join(ids).encode()).hexdigest()!=v['selected_sha256']:
        raise ValueError('P1 cohort selection differs from evidence')
    rows=_p1_rows({s:data['observations'][s] for s in ids},stats)
    counts={g.replace('over_','over_est_').replace('under_','under_est_'):0 for g in _P1_GROUPS}
    expected=()
    if kind=='positive':
        for g, members in v['groups'].items():
            counts[g.replace('over_','over_est_').replace('under_','under_est_')]=len(members)
        targets=set(v['matched_pairs'])
        matched=len(targets)
    else:
        targets={w[k] for w in v['witnesses'] for k in ('target','partner')}
        for uid in targets:
            group=gate2_cohorts._group(rows[uid])
            if group is not None:
                counts[group]+=1
        expected=tuple((tuple(e['tables']),tuple(e['filter_columns'])) for e in v['conflicting_structures'])
        matched=0
    view=gate2_cohorts._materialize(rows,set(ids),expected,target_count=len(targets),matched_target_count=matched,
                shared_clean_count=len(set(ids)&set(data['views']['positive' if kind=='negative' else 'negative']['selected'])),
                group_counts=counts,group_matched_counts=counts.copy() if kind=='positive' else dict.fromkeys(counts,0))
    if view.selection_sha256!=v['selected_sha256']:
        raise ValueError('blind view order differs from registered selection')
    return view


_R2_SUPPORT_REGISTRATION = '2c818de571285356ca35ff413063e523da7c1abd14d5b8a34daac9af3a6e787a'
_R2_SUPPORT_OBSERVATIONS = '804877b53753305b0dfd294cf995facc7ed0e158dafbd3c16fe9806081fd5326'


def _original_negative_policy():
    """Register the operator's signed witnesses before building the separate diagnostic arm."""
    from wsp_card.runs import gate1_local_surgery, gate2_assessment

    sources = [Path(__file__), *(Path(module.__file__) for module in
               (gate1_local_surgery, gate2_cohorts, gate2_assessment))]
    inputs = {DEFAULT_OUTPUT/'registration.json': _R2_SUPPORT_REGISTRATION,
              DEFAULT_OUTPUT/'p1-support-observations.json': _R2_SUPPORT_OBSERVATIONS,
              ECONOMICS: _P1_GOLDEN_BASE_SHA, preflight.CHECKPOINT: preflight.WEIGHT_SHA}
    for path, digest in inputs.items():
        gate1_data._check(path, digest)
    return {
        'scope': 'TPC-DS support-only negative diagnostic, separate from R2 paired admission',
        'inputs': {str(path): digest for path, digest in inputs.items()},
        'sources': {str(path): gate1_data._digest(path) for path in sources},
        'rows': 512, 'witness_pairs': 48,
        'selection': 'all signed R2 endpoints; match two other clean rows within 0.5 log truth '
                     'where available; pad with clean rows in original Day 5 background hash order',
        'clean': 'absolute log cardinality error < 0.3',
        'order': gate2_cohorts._ORDER, 'background_order': gate2_cohorts._BACKGROUND,
        'collision': 'same join graph, filter columns, aligned layout; mean L1 < 0.03 and absolute log truth gap > 2',
        'assessment': 'original signed collision indices and original nine negative session checks; at most eight steps',
        'positive_admission': 'separate R2 registration, four groups of 48 matched targets',
    }


def _original_negative_view(rows, witnesses):
    from wsp_card.runs.gate2_assessment import signed_collision_indices

    targets = set()
    conflict_counts = Counter()
    for witness in witnesses:
        left, right = witness['target'], witness['partner']
        if left == right or targets.intersection((left, right)) or not {left, right} <= rows.keys():
            raise ValueError('expected disjoint, present support witness endpoints')
        a, b = rows[left], rows[right]
        structure = gate2_cohorts._structure(a)
        if (a.table_count <= 1 or structure != gate2_cohorts._structure(b)
                or a.record.aligned_feat_vec.shape != b.record.aligned_feat_vec.shape):
            raise ValueError('incomparable signed witness')
        distance = float(np.abs(a.record.aligned_feat_vec - b.record.aligned_feat_vec).mean())
        gap = abs(a.record.true_log_card - b.record.true_log_card)
        if not (distance < .03 and gap > 2 and math.isclose(distance, witness['mean_l1'])
                and math.isclose(gap, witness['log_truth_gap']) and gate2_cohorts._group(a)):
            raise ValueError('signed high-error collision witness no longer matches observations')
        targets.update((left, right))
        conflict_counts[gate2_cohorts._relation_names(structure)] += 2
    if len(targets) != 96:
        raise ValueError('expected all 48 signed disjoint witness pairs')

    clean = {sid for sid, row in rows.items()
             if row.table_count > 1 and sid not in targets and gate2_cohorts._clean(row)}
    lookup = gate2_cohorts._clean_lookup(rows, clean)
    pairs = {sid: gate2_cohorts._matched_pair(rows[sid].record.true_log_card, lookup)
             for sid in sorted(targets)}
    matched = {sid for pair in pairs.values() for sid in pair}
    selected = targets | matched
    padding = gate2_cohorts._rank(clean - selected, gate2_cohorts._BACKGROUND)
    if len(selected) > 512 or len(selected) + len(padding) < 512:
        raise ValueError('cannot form an exact 512-row negative view')
    selected.update(padding[:512-len(selected)])
    counts = dict.fromkeys(gate2_cohorts.GROUP_IDS, 0)
    matched_counts = counts.copy()
    for sid, pair in pairs.items():
        group = gate2_cohorts._group(rows[sid])
        if group:
            counts[group] += 1
            matched_counts[group] += bool(pair)
    expected = tuple(sorted(conflict_counts, key=lambda key: (-conflict_counts[key], key)))
    view = gate2_cohorts._materialize(rows, selected, expected, target_count=len(targets),
                matched_target_count=sum(bool(p) for p in pairs.values()), shared_clean_count=0,
                group_counts=counts, group_matched_counts=matched_counts)
    evidence = {
        'selected': gate2_cohorts._rank(selected, gate2_cohorts._ORDER),
        'selected_sha256': view.selection_sha256, 'selected_rows': len(selected),
        'witness_pairs': len(witnesses), 'witness_endpoints': len(targets),
        'eligible_clean': len(clean), 'matched_endpoints': view.matched_target_count,
        'unique_matched_controls': len(matched), 'clean_background': len(selected-targets),
        'hash_padding': len(selected-targets-matched), 'matched_pairs_by_endpoint': pairs,
        'conflicting_structures': [{'tables': tables, 'filter_columns': cols}
                                   for tables, cols in expected],
        'group_counts': counts, 'group_matched_counts': matched_counts,
        'collision_index_by_group': signed_collision_indices(view),
    }
    return view, json_compatible_p1(evidence)


def _load_original_negative(directory, pin):
    registered = Path(directory)/'registration.json'
    gate1_data._check(registered, pin)
    if preflight._json(registered) != _original_negative_policy():
        raise ValueError('negative-arm source or registration changed')
    data = preflight._json(DEFAULT_OUTPUT/'p1-support-observations.json')
    if data['registration_sha256'] != _R2_SUPPORT_REGISTRATION:
        raise ValueError('unexpected witness registration')
    rows = _p1_rows(data['observations'], DatabaseStats.load(ECONOMICS))
    view, evidence = _original_negative_view(rows, data['views']['negative']['witnesses'])
    evidence['registration_sha256'] = pin
    return view, evidence


def read_original_negative(directory, *, registration_sha256):
    """Rebuild the view from signed observations and verify its published membership."""
    view, evidence = _load_original_negative(directory, registration_sha256)
    if preflight._json(Path(directory)/'view.json') != evidence:
        raise ValueError('published negative view differs from signed witness reconstruction')
    return view


if __name__ == "__main__":
    main()
