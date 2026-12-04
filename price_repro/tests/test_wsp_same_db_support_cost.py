import json
import sqlite3
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
import math

import numpy as np
import pytest

from tools import wsp_same_db_support_cost as study


def test_split_keeps_repeated_amount_windows_on_one_side_and_ignores_order():
    pairs = []
    for i in range(30):
        low = i // 3
        sql = (f'SELECT COUNT(*) FROM fact WHERE lo >= {low} AND lo <= {low+1} '
               f'AND hi >= 1.25 AND hi <= 8.75 AND unused >= {i}')
        pairs.append((f'row{i}', sql))
    rows = study._support_roots(pairs, ('lo','hi'))
    assert rows == study._support_roots(reversed(pairs), ('lo','hi'))
    assert len(rows) == len(pairs)
    a,b = ({r['window'] for r in rows if r['fold'] == fold} for fold in study.FOLDS)
    assert a.isdisjoint(b) and len(a) == len(b) == 5


def test_cost_selection_is_stratified_and_uses_each_window_once_per_fold():
    rows = [dict(uid=f'{fold}-{width}-{i}', fold=fold, tables=width, window=str(i))
            for fold in study.FOLDS for width in (5,6) for i in range(30)]
    picked = study._cost_roots(rows)
    assert picked == study._cost_roots(rows[::-1]) and len(picked) == 48
    for fold in study.FOLDS:
        selected = [r for r in picked if r['fold']==fold]
        assert len({r['window'] for r in selected}) == 24
        assert sum(r['tables']==5 for r in selected) == 12


def _neighbor_test_rows():
    layout = json.dumps([1, [["a"], [], [], []]])
    signature = ("join", "filter", layout, 2)
    groups = {signature: []}
    for fold, n in (("reference", 135), ("probe", 55)):
        for i in range(n):
            # Nearby coordinates agree on truth and residual direction. Half are exact zeros.
            left = i % 2 == 0
            x = (.1 if left else .8) + (i / n) * .08
            truth = 0 if left else int(math.exp(7 + x))
            uid = f"{fold}-{i:03d}"
            groups[signature].append(study._NeighborExample(
                sid=uid, parent=uid, window=uid, fold=fold, truth=truth,
                residual=3. if left else -4., vector=np.array([x, 0.])))
    return groups, {"probe_unique_sql": 55, "reference_unique_sql": 135}


def test_neighbor_pairs_reproducible_root_weighted_and_truth_separating():
    groups, profile = _neighbor_test_rows()
    info = study._analyze_neighbor_groups(groups, profile)
    assert info["distinguishes_truth"] and all(info["checks"].values())
    summary = info["comparisons"]["all"]
    assert [summary[k] for k in ("parents", "windows", "anchors")] == [55] * 3
    assert info["covered_probe_fraction"] == 1.
    assert summary["methods"]["varying_group_l1"]["fraction_log_truth_gap_gt_2"] == 0
    assert summary["methods"]["varying_group_l1"]["sign_agreement"] == 1
    assert summary["paired_against_random"]["varying_group_l1"]["mean_abs_log_truth_gap"]["ci95"][0] > 0
    assert info["comparisons"]["zero_truth"]["anchors"] == 28
    assert info["comparisons"]["high_underestimate"]["anchors"] == 27
    assert all(key in info["comparisons"] for key in ("high_error", "high_overestimate", "positive_truth"))
    assert info == study._analyze_neighbor_groups({k:list(reversed(v)) for k,v in groups.items()}, profile)


def test_neighbor_skips_small_strata_and_reference_constant_coordinates():
    groups, profile = _neighbor_test_rows()
    key, = groups
    for sample in groups[key]:
        if sample.fold == "reference":
            sample.vector = np.array([0.5, 0.])
    info = study._analyze_neighbor_groups(groups, profile)
    assert info["uncovered_single_parent_probes"]["no_varying_reference_coordinate"] == 55
    assert not info["distinguishes_truth"] and not info["comparisons"]["all"]["methods"]
    members = [x for x in groups[key] if x.fold == "reference"][:4] + [x for x in groups[key] if x.fold == "probe"]
    info = study._analyze_neighbor_groups({key:members}, profile)
    assert info["uncovered_single_parent_probes"]["fewer_than_five_reference_sql"] == 55


def test_neighbor_shared_multi_parent_sql_excluded_and_window_separation_enforced(monkeypatch):
    import sqlite3
    from contextlib import closing

    roots = [{"uid":str(i), "fold":f, "window":str(i), "sql":f"root {i}"} for i,f in enumerate(("reference","probe","probe"))]
    monkeypatch.setattr(study.export, "_parts", lambda sql:(["reused"], None))
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE statements(sql TEXT, width INTEGER, pg INTEGER, truth INTEGER, baseline REAL)")
        with pytest.raises(ValueError, match="logical members are missing"):
            study.neighbor_analysis(db, None, roots)
        db.execute("INSERT INTO statements VALUES('reused', 2, 1, 2, 1.5)")
        report = study.neighbor_analysis(db, None, roots)
        assert report["source_counts"] == {"reference_unique_sql":1, "probe_unique_sql":1,
                                         "multi_parent_sql_excluded":1, "multi_parent_cross_fold_sql_excluded":1}
        roots[-1]["window"] = "0"
        with pytest.raises(ValueError, match="window spans"):
            study.neighbor_analysis(db, None, roots)


def test_neighbor_effects_and_bootstrap_are_parent_weighted():
    def obs(parent, window, score):
        row = study._NeighborExample(parent,parent,window,"probe",10,0,np.zeros(1))
        return row, [[score,0,0], [score,0,0], [0,0,0]]
    observations = [obs("p1","w1",10.) for _ in range(10)] + [obs("p2","w1",1.), obs("p3","w2",1.)]
    result = study._neighbor_summary(observations,bootstrap=True)
    assert result["methods"]["aligned_l1"]["mean_abs_log_truth_gap"] == 4.
    gap = result["paired_against_random"]["aligned_l1"]["mean_abs_log_truth_gap"]
    assert gap["improvement"] == -4.
    assert gap["ci95"] == [-5.5, -1.]


def _cost_fixture():
    root = 'SELECT COUNT(*) FROM a,b,c WHERE a.id=b.id AND b.id=c.id'
    child = 'SELECT COUNT(*) FROM a,b WHERE a.id=b.id'
    other = 'SELECT COUNT(*) FROM b,c WHERE b.id=c.id'
    leaf = 'SELECT COUNT(*) FROM a'
    return root, {'root-key': root, 'ab': child, 'alias-ab': child, 'bc': other, 'alone': leaf}


def test_cost_selects_distinct_proper_subqueries_without_using_observations():
    root, native = _cost_fixture()
    native['equivalent-ab'] = 'SELECT COUNT(*) FROM b,a WHERE b.id=a.id'
    native['different-conditions-same-tables-as-root'] = root + ' AND a.id>10'
    chosen = study._proper_cost_keys('r', root, 'root-key', native)
    assert len(chosen) == 2 and 'bc' in chosen
    assert len(set(chosen) & {'ab', 'alias-ab', 'equivalent-ab'}) == 1
    assert chosen == study._proper_cost_keys('r', root, 'root-key', dict(reversed(native.items())))


def test_cost_intervenes_on_exactly_one_planner_key_and_preserves_shared_singletons():
    root, native = _cost_fixture()
    truth = dict.fromkeys(native, 2)
    base = dict.fromkeys(native, 9.)
    pred = {arm: {s: value for k, s in native.items() if k != 'alone'}
            for arm, value in [('weighted', 4.), ('underboost', 7.)]}
    cases = list(study._cost_cases({'fold': 'probe'}, ['ab', 'bc'], native, truth, base, pred))
    assert len(cases) == 8 and len(list(study._cost_cases({'fold': 'reference'}, ['ab','bc'], native, truth, base, pred))) == 6
    for mode, _, key, arm, candidate in cases:
        if mode == 'single':
            assert [k for k in base if base[k] != candidate[k]] == [key]
            assert candidate[key] == (truth[key] if arm == 'truth' else pred[arm][native[key]])
        else:
            assert candidate['root-key'] == candidate['ab'] == candidate['alias-ab'] == pred[arm][root]
        assert candidate['alone'] == 9.
    one = list(study._cost_cases({'fold': 'probe'}, ['ab'], native, truth, base, pred))
    assert [c[4] for c in one[3:6]] == [None, None, None]


def test_native_cost_reporting_keeps_invalid_and_refused_slots_and_checks_plan_identity(monkeypatch):
    t = study
    uid = {'uid': 'r', 'sql': _cost_fixture()[0]}
    base, truth, upper = {'r': 3., 'k': 1.}, {'r': 5, 'k': 4}, {'r': 10, 'k': 9}
    def row():
        return {'fold':'probe', 'mode':'single', 'arm':'truth', 'native_key':'k'}
    with pytest.raises(ValueError, match='incomplete'):
        t._score_cost_case(None, None, uid, 'r', base, truth, upper, {'k':4}, row())
    invalid, missing, refused, ok = (row() for _ in range(4))
    t._score_cost_case(None, None, uid, 'r', base, truth, upper, {'r':3.,'k':10.}, invalid)
    t._score_cost_case(None, None, uid, 'r', base, truth, upper, None, missing)
    monkeypatch.setattr(t, '_native_rows', lambda *a, **kw: ([],1,Counter({'different':1})))
    t._score_cost_case(None, None, uid, 'r', base, truth, upper, {'r':3.,'k':4}, refused)
    assert refused['reasons'] == {'different':1}
    measured = {'plan_digests': {'baseline':'a','candidate':'b','truth':'a'},
                'true_costs': {'baseline':100.,'candidate':106.,'truth':100.},
                'plan_changed':True, 'plan_regressed':True}
    monkeypatch.setattr(t, '_native_rows', lambda *a, **kw: ([measured],0,Counter()))
    t._score_cost_case(None, None, uid, 'r', base, truth, upper, {'r':3.,'k':4.}, ok)
    g=t._cost_summaries([invalid,missing,refused,ok])['probe']['single']['truth']
    assert g['coverage'] == dict(expected=4,attempted=2,verified=1,refused=1,invalid=1,unavailable=1)
    assert g['all_registered'] is None and g['verified_only']['regressions_gt_5pct'] == 1
    measured['plan_digests']['candidate']='a'
    with pytest.raises(ValueError,match='identical physical plans'):
        t._score_cost_case(None, None, uid, 'r', base, truth, upper, {'r':3.,'k':4.}, row())


def test_cost_analysis_reuses_support_and_completes_missing_native_evidence(monkeypatch):
    t = study
    dev=t.export
    root, native = _cost_fixture()
    db = sqlite3.connect(':memory:')
    try:
        dev._schema(db)
        db.execute('INSERT INTO roots VALUES (0,?,?,NULL,NULL,NULL)',('r',root))
        for sql, width in [(root,3),(native['ab'],2),(native['alone'],1)]:
            db.execute('INSERT INTO statements VALUES (?,?,?,?,?,?)',(sql,12,5,10.,'100',width))
        fake=SimpleNamespace(deployment={'deployment_manifest_sha256':'V7'})
        monkeypatch.setattr(dev.PRICEAdapter,'from_checkpoint',lambda *a, **kw: None)
        monkeypatch.setattr(dev,'_tpcds',lambda plan: nullcontext(fake))
        monkeypatch.setattr(dev,'_native',lambda *a:('root-key',native))
        checks=[]
        class CounterForSupport:
            def __init__(self, client, stats, spec, *, role):
                assert role == 'support' and spec == {'support':True}
                self.metrics={'checks':0}
            def check(self, q):
                self.metrics['checks']+=1
                return 3
        monkeypatch.setattr(dev,'ExactCounts',CounterForSupport)
        def add(stmts, supplement, *args):
            checks.extend(supplement)
            stmts[native['bc']] = dev.Statement(1,3,5.,100,2)
        monkeypatch.setattr(dev,'_add_statements',add)
        def predict(adapter, observed, stats, patches):
            return ({arm:{s:6. for s,o in observed.items() if o.width>1} for arm in patches},
                    dict.fromkeys(patches,True))
        monkeypatch.setattr(t,'_make_cost_predictions',predict)
        def replay(client, items, **kwargs):
            item,=items
            assert item.split == 'support' and item.truth['bc'] == 3 and item.baseline['bc'] == 5.
            return ([dict(true_costs=dict.fromkeys(('candidate','baseline','truth'),80.),
                          plan_digests=dict.fromkeys(('candidate','baseline','truth'),'plan'),
                          plan_changed=False,plan_regressed=False)],0,Counter())
        monkeypatch.setattr(t,'_native_rows',replay)
        out=t.cost_analysis(db,SimpleNamespace(schema=None),{'roles':{'support':{'support':True}}},
                             [{'uid':'r','sql':root,'fold':'probe','window':'w'}],dict.fromkeys(t._COST_PATCHES))
        assert checks == [native['bc']] and out['added_native_statements'] == 1 and len(out['trials']) == 8
        assert out['summary']['probe']['whole']['weighted']['coverage']['verified']==1
        assert out['summary']['probe']['whole']['underboost']['coverage']['verified']==1
        assert db.execute('SELECT COUNT(*) FROM statements').fetchone()==(3,)
    finally:
        db.close()


def test_receipt_publication_is_idempotent_and_rejects_changed_content(tmp_path):
    path = tmp_path / 'receipt.json'
    first = study._publish(path, {'stage': 'neighbors'})
    assert first == study._publish(path, {'stage': 'neighbors'})
    with pytest.raises(ValueError):
        study._publish(path, {'stage': 'costs'})
    assert json.loads(path.read_text()) == {'stage': 'neighbors'}


def test_canonical_parent_spellings_require_one_owner_and_equal_exact_truth():
    from contextlib import closing

    sql = 'SELECT COUNT(*) FROM b, a WHERE b.id=a.id AND b.id>=2'
    candidates, _ = study.export._parts(sql)
    canonical, = (s for s in candidates if len(study.parse_sql(s).tables) == 2)
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE statements(sql TEXT PRIMARY KEY, truth INTEGER)')
        db.execute('INSERT INTO statements VALUES(?,?)', (canonical, 37))
        study._canonical_parent_alias(db, sql, 'id', 37, {canonical:['id']})
        with pytest.raises(ValueError, match='exact counts'):
            study._canonical_parent_alias(db, sql, 'id', 38, {canonical:['id']})
        with pytest.raises(ValueError, match='same owner'):
            study._canonical_parent_alias(db, sql, 'id', 37, {canonical:['other']})
