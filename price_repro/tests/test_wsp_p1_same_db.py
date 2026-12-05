import pytest
import torch

from tools import wsp_p1_same_db as p1


def test_golden_region_is_disjoint_from_each_role_including_singletons():
    roles={name:{'tables':[name]} for name in ('support','val_judge','new_frozen_test','golden')}
    assert set(p1._check_roles({'roles':roles})['golden'])==set(p1.GOLDEN_TABLES)
    roles['support']['tables'].append('web_site')
    with pytest.raises(ValueError,match='intersect'):
        p1._check_roles({'roles':roles})


def test_uncentered_domain_moments_preserve_normal_working_point():
    a=torch.tensor([[4.,6.],[6.,9.]],dtype=torch.float64)
    b=torch.tensor([[1.,2.],[2.,4.]],dtype=torch.float64)
    assert torch.equal(p1._covariance_parts(a,b), (5*a+2*b)/7)
    with pytest.raises(ValueError,match='incompatible'):
        p1._covariance_parts(a,b[:1])



def _p1_golden_fixture(directory, monkeypatch):
    import hashlib
    import json
    from price.stats import DatabaseStats, ColumnStats
    from tools import wsp_p1_same_db as p1

    data = directory / "data"
    data.mkdir()
    columns = {"web_sales": ["ws_order_number", "ws_promo_sk", "ws_web_site_sk"],
               "promotion": ["p_promo_sk"], "web_site": ["web_site_sk"]}
    rows = {"web_sales": ["12|1|1|", "13|2|1|", "14||2|", "15|9||", "16|1|2|", "17|1|77|"],
            "promotion": ["1|", "2|", "3|"], "web_site": ["1|", "2|", "3|"]}
    spec = {"source_directory": str(directory), "files": {},
            "columns": {t:[[c, "integer", False] for c in names] for t, names in columns.items()}}
    for table, entries in rows.items():
        raw = ("\n".join(entries) + "\n").encode("ascii")
        (data / (table + ".dat")).write_bytes(raw)
        spec["files"][table] = {"bytes":len(raw), "rows":len(entries), "sha256":hashlib.sha256(raw).hexdigest()}
    receipt = directory/"provision.json"
    receipt.write_text(json.dumps(spec))
    base = directory/"base.json"
    DatabaseStats(40, {"old":1}, {"old":{"old_key":ColumnStats([float(i) for i in range(41)],
                                                                 [1] + [0] * 39, 1)}}, {}).save(base)
    monkeypatch.setattr(p1, "_P1_GOLDEN_BASE_SHA", hashlib.sha256(base.read_bytes()).hexdigest())
    monkeypatch.setattr(p1, "_P1_GOLDEN_PROVISION_SHA", hashlib.sha256(receipt.read_bytes()).hexdigest())
    return p1,base,receipt


def test_incremental_golden_stats_authenticates_both_directions_and_keeps_null_denominators(tmp_path, monkeypatch):
    import hashlib
    from price.sql import Column, Join
    from price.stats import DatabaseStats, _bucket

    p1,base,provision = _p1_golden_fixture(tmp_path, monkeypatch)
    output = tmp_path / "expanded"
    old_bytes = base.read_bytes()
    report = p1.build_p1_golden_stats(base, provision, output)
    assert base.read_bytes() == old_bytes
    assert report["stats_sha256"] == hashlib.sha256((output/"stats.json").read_bytes()).hexdigest()
    result = DatabaseStats.load(output / "stats.json")
    assert result.columns["old"] == DatabaseStats.load(base).columns["old"]
    assert report["columns"]["web_sales"]["ws_promo_sk"] == {"non_null":5, "null":1, "min":1, "max":9}
    promo = result.columns["web_sales"]["ws_promo_sk"]
    assert promo.histogram_rows == 6 and sum(promo.counts) == 5
    a,b = Column("web_sales","ws_promo_sk"), Column("promotion","p_promo_sk")
    c,d = Column("web_sales","ws_web_site_sk"), Column("web_site","web_site_sk")
    fwd,rev = result.fanout(Join(a,b))
    assert result.fanout(Join(b,a)) == (rev,fwd)
    assert fwd[_bucket(promo.edges,1)] == 1 and fwd[_bucket(promo.edges,9)] == 0
    dim = result.columns["promotion"]["p_promo_sk"]
    assert [rev[_bucket(dim.edges,k)] for k in (1,2,3)] == [3.,1.,0.]
    site,rev_site = result.fanout(Join(c,d))
    assert result.fanout(Join(d,c)) == (rev_site,site)
    site_dim = result.columns["web_site"]["web_site_sk"]
    assert [rev_site[_bucket(site_dim.edges,k)] for k in (1,2,3)] == [2.,2.,0.]
    assert report == p1.build_p1_golden_stats(base, provision, output)


def test_golden_stats_rejects_corrupt_sources_overlap_and_existing_output(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from price.stats import DatabaseStats, ColumnStats

    p1,base,provision = _p1_golden_fixture(tmp_path, monkeypatch)
    output = tmp_path/"expanded"
    fact = tmp_path/"data/web_sales.dat"
    before = fact.read_bytes()
    fact.write_bytes(before.replace(b"77",b"78"))
    with pytest.raises(ValueError, match="snapshot SHA"):
        p1.build_p1_golden_stats(base, provision, output)
    assert not output.exists()
    fact.write_bytes(before)
    p1.build_p1_golden_stats(base, provision, output)
    (output/"stats.json").write_bytes(b"stale")
    with pytest.raises(ValueError):
        p1.build_p1_golden_stats(base, provision, output)
    assert (output/"stats.json").read_bytes() == b"stale"
    original = DatabaseStats.load(base)
    original.sizes["promotion"] = 3
    original.columns["promotion"] = {"p_promo_sk": ColumnStats([i/40 for i in range(41)],[0]*40,3)}
    original.save(base)
    monkeypatch.setattr(p1, "_P1_GOLDEN_BASE_SHA", hashlib.sha256(base.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="existing Golden histogram"):
        p1.build_p1_golden_stats(base, provision, tmp_path/"invalid")
    assert not (tmp_path/"invalid").exists()


import sqlite3
from collections import Counter
from contextlib import closing, nullcontext
from types import SimpleNamespace

import pytest

from tools import wsp_p1_same_db as p1


def test_p1_golden_draws_fix_actual_order_endpoints_and_proper_children():
    out = list(p1._p1_golden_draws((1, 600), 120))
    assert out == list(p1._p1_golden_draws((1, 600), 120))
    endpoints = set()
    for i,(uid,root,children) in enumerate(out):
        q = p1.parse_sql(root)
        tables = {frozenset(p1.parse_sql(child).tables) for child in children}
        assert tables == {frozenset(('web_sales','promotion')),frozenset(('web_sales','web_site'))}
        assert q.filters[0].op == ('<=' if i % 2 == 0 else '>=')
        assert 61 <= q.filters[0].value <= 540
        endpoints.add(q.filters[0].value)
    assert len(endpoints) == len(out)
    with pytest.raises(ValueError,match='insufficient'):
        list(p1._p1_golden_draws((1,5),20))


def test_p1_golden_count_accepts_null_orders_and_nullable_or_missing_foreign_keys():
    class Fake:
        def __init__(self,cx):
            self.cursor=cx.cursor()

        def execute(self,sql):
            if sql.startswith('SELECT current_setting'):
                sql="SELECT 'on','repeatable read'"
            return self.cursor.execute(sql)

        def fetchone(self):
            return self.cursor.fetchone()

        def fetchall(self):
            return self.cursor.fetchall()

    with closing(sqlite3.connect(':memory:')) as cx:
        cx.execute("ATTACH DATABASE ':memory:' AS public")
        cx.executescript('''
            CREATE TABLE public.promotion(p_promo_sk INT);
            INSERT INTO public.promotion VALUES (1),(2);
            CREATE TABLE public.web_site(web_site_sk INT);
            INSERT INTO public.web_site VALUES (3),(4);
            CREATE TABLE public.web_sales(ws_order_number INT, ws_promo_sk INT, ws_web_site_sk INT);
            INSERT INTO public.web_sales VALUES (1,1,3),(1,2,NULL),(2,99,4),(3,NULL,NULL),
                                                (4,1,99),(5,2,4),(NULL,2,4);
        ''')
        client=SimpleNamespace(cursor=Fake(cx))
        sizes={'promotion':2,'web_site':2,'web_sales':7}
        counter=p1._P1GoldenCounts(client,sizes)
        for value in (-1,0,1,2,3,4,5,6):
            for op in ('>=','<=', '>', '='):
                pred=p1.Predicate(p1.Column('web_sales','ws_order_number'),op,value)
                q=p1.Query(tuple(sorted(sizes)),p1._GOLD_JOINS,(pred,))
                for sub in p1.connected_subqueries(q):
                    assert counter.check(sub)>=0
        for sub in p1.connected_subqueries(p1.Query(tuple(sorted(sizes)),p1._GOLD_JOINS,())):
            assert counter.check(sub)>=0
        assert counter.fallback>0 and counter.checks>100
        with pytest.raises(ValueError,match='escapes'):
            counter.count(p1.parse_sql('SELECT * FROM unrelated'))
        cx.execute('INSERT INTO public.promotion VALUES(2)')
        sizes['promotion'] += 1
        with pytest.raises(ValueError,match='non-null dimension keys'):
            p1._P1GoldenCounts(client,sizes)


@pytest.mark.parametrize('refuse', [False,True])
def test_p1_golden_parent_and_both_children_normal_and_replayed(tmp_path, monkeypatch, refuse):
    stats=SimpleNamespace(schema=None,sizes={})
    golden_draws=list(p1._p1_golden_draws((0,100),6))
    bad_root=golden_draws[0][1]
    bad_child=golden_draws[1][2][0]
    monkeypatch.setattr(p1.export.PRICEAdapter, 'from_checkpoint', lambda *a,**kw: object())
    monkeypatch.setattr(p1.export,'_tpcds',lambda plan:nullcontext(SimpleNamespace(deployment={'deployment_manifest_sha256':'engine'})))
    monkeypatch.setattr(p1,'_P1GoldenCounts',lambda *a:SimpleNamespace(check=lambda q:10,checks=0,fallback=0))
    def add(statements,texts,client,counter,stats,adapter):
        for sql in texts:
            statements[sql]=p1.export.Statement(8,10,20.0 if sql in (bad_root,bad_child) else 10.0,
                                                     100,len(p1.parse_sql(sql).tables))
    monkeypatch.setattr(p1.export,'_add_statements',add)
    failed_child=golden_draws[2][2][0]
    def replay(client,stats,adapter,counter,statements,uid,kind,sql):
        return {'status':'replay_refused' if refuse and sql==failed_child else 'verified'}, {'key':sql}
    monkeypatch.setattr(p1,'_golden_native_trial',replay)
    info=p1.export_p1_golden(tmp_path,{},stats,registration_sha256='r',order_bounds=(0,100),quota=3,pool=6,progress=None)
    assert info['parents_selected']==3 and info['candidate_prefix_examined']==5
    assert info['candidate_rejections']=={'root_outside':1,'either_child_outside':1}
    assert info['proper_unique_sql']==6 and info['proper_occurrences']==6
    assert info['native_root']=={'verified':3} and info['native_proper']['verified']==6-int(refuse)
    assert info['eligible_for_fit'] is (not refuse)
    if refuse:
        with pytest.raises(ValueError,match='replay and selection'):
            p1.read_p1_golden_proper(tmp_path,stats,registration_sha256='r')
    else:
        monkeypatch.setattr(p1.export,'_example',lambda sql,pg,stats:(sql,pg))
        features,weights=p1.read_p1_golden_proper(tmp_path,stats,registration_sha256='r')
        assert len(features)==6 and weights==(1,)*6
        assert all(len(p1.parse_sql(sql).tables)==2 for sql,pg in features)
        assert info==p1.export_p1_golden(tmp_path,{},stats,registration_sha256='r',order_bounds=(0,100),quota=3,pool=6,progress=None)



def test_p1_candidate_draws_are_fixed_by_observed_marginals():
    import numpy as np
    from price.sql import parse_sql
    from tools import wsp_p1_same_db as p1

    dims=('call_center','catalog_page','ship_mode','warehouse','reason')
    edges=tuple((f'fk{i}',t,'pk') for i,t in enumerate(dims))
    pks={t:np.arange(1,101) for t in dims}
    marginals={c:np.arange(1,1001) for c in p1._P1_FIELDS}
    spec={'fact':'catalog_returns'}
    def draws():
        return list(p1._p1_draws(spec,pks,marginals,edges))
    a=draws()
    assert len(a)==5120 and a==draws()
    assert {len(joins) for _,joins,_,_ in a}=={1,4}
    for family,joins,bounds,sql in a[::113]:
        q=parse_sql(sql)
        assert set(q.tables)=={'catalog_returns',*(x[1] for x in joins)}
        assert len(q.filters)==2*len(bounds)
        assert all(lo<=hi for _,_,lo,hi in bounds)
        assert (family=='order_paired_amount')==any(c==p1._P1_FIELDS[3] for _,c,_,_ in bounds)


def test_p1_projected_counts_match_sql_nulls_bounds_and_foreign_key_membership():
    import numpy as np
    import sqlite3
    from contextlib import closing
    from tools import wsp_p1_same_db as p1

    nil=p1._P1_NULL
    pk=np.array([1,2,4])
    fk=np.array([2,1,8,nil,2,4,2,2])
    amount=np.array([101,103,106,102,nil,199,101,105])
    qty=np.array([3,1,2,3,4,nil,9,4])
    data={'fk':fk,'amount':amount,'qty':qty}
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE d(pk INTEGER PRIMARY KEY)')
        db.execute('CREATE TABLE f(fk INTEGER,amount INTEGER,qty INTEGER)')
        db.executemany('INSERT INTO d VALUES(?)',[(int(x),) for x in pk])
        db.executemany('INSERT INTO f VALUES(?,?,?)',[[int(x) if x!=nil else None for x in row] for row in zip(fk,amount,qty)])
        for dlo,dhi,alo,ahi,qhi in [(1,4,101,105,4),(2,2,101,101,10),(1,8,103,200,9),(4,4,1,1000,99)]:
            actual=p1._p1_exact((('fk','d','pk'),),[('d','pk',dlo,dhi),('f','amount',alo,ahi),('f','qty',1,qhi)],
                                data,{'d':np.isin(fk,pk)})
            oracle=db.execute('SELECT count(*) FROM f,d WHERE f.fk=d.pk AND d.pk BETWEEN ? AND ? '
                              'AND f.amount BETWEEN ? AND ? AND f.qty BETWEEN 1 AND ?',
                              (dlo,dhi,alo,ahi,qhi)).fetchone()[0]
            assert actual==oracle


def test_p1_complete_population_collision_gate_and_independent_symmetric_negative_view():
    import json
    import math
    from types import SimpleNamespace
    import numpy as np
    from tools import wsp_p1_same_db as p1

    def add(rows, uid, truth, log_error, layout, joins):
        rec=SimpleNamespace(uid=uid+'_sub0', aligned_feat_vec=np.array([.01]), true_log_card=math.log(truth),
                            join_subgraph_sig=json.dumps(['test',['f','d'],[]]),
                            filter_cols_sig=json.dumps([['d','pk']]),num_joins=joins)
        rows[uid]=SimpleNamespace(record=rec,statement_id=uid,truth=truth,layout=layout,baseline=truth*math.exp(log_error))
    rows={}
    for i in range(520):
        add(rows,'background'+str(i),100,0,'background',1)
    for g in p1._P1_GROUPS:
        joins=1 if '3orless' in g else 4
        for i in range(192 if g=='over_join3orless' else 48):
            add(rows,g+str(i),100,3 if 'over_' in g else -3,g,joins)
        for i in range(2):
            add(rows,g+'clean'+str(i),100,0,g,joins)
    for i in range(48):
        add(rows,'bad'+str(i),1,3,'alias'+str(i),1)
        add(rows,'peer'+str(i),100,0,'alias'+str(i),1)
    ok=p1._p1_capacity(rows)
    assert ok['both_512'] and len(ok['views']['negative']['witnesses'])==48
    for v in ok['views'].values():
        assert len(set(v['selected']))==512 and v['capacity_qualified']
    good=ok['views']['positive']
    assert len(good['matched_pairs'])==192
    assert all(set(pair)<=set(good['selected']) and len(pair)==2 for pair in good['matched_pairs'].values())
    for i in range(50):
        add(rows,'extra_bad'+str(i),1,3,'alias'+str(i%48),1)
    rejected=p1._p1_capacity(rows)
    assert not rejected['both_512'] and not rejected['views']['positive']['selected']
    assert rejected['groups']['over_join3orless']['matched_noncollision']>=48
    assert rejected['views']['negative']['capacity_qualified']
    assert any('collision fraction' in v for v in rejected['views']['positive']['reasons'])


def test_original_negative_retains_colliding_clean_background_and_verifies_witnesses():
    from math import log
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from tools import wsp_p1_same_db as p1

    def row(truth, estimate):
        record = SimpleNamespace(true_log_card=log(truth), num_joins=1,
                                 aligned_feat_vec=np.array([0.]),
                                 join_subgraph_sig='["test",["d","f"],[]]',
                                 filter_cols_sig='[["d","pk"]]')
        return SimpleNamespace(truth=truth, baseline=estimate, record=record,
                               layout='same', table_count=2, example=None)

    rows = {f'clean-{i}': row(1 if i % 2 else 100, 1 if i % 2 else 100)
            for i in range(520)}
    witnesses = []
    for i in range(48):
        target, partner = f'target-{i}', f'partner-{i}'
        rows[target], rows[partner] = row(1, 25), row(100, 100)
        witnesses.append(dict(target=target, partner=partner, mean_l1=0., log_truth_gap=log(100)))
    view, evidence = p1._original_negative_view(rows, witnesses)
    assert len(view.examples) == len(set(evidence['selected'])) == 512
    assert evidence['eligible_clean'] == 520 and evidence['clean_background'] == 416
    assert evidence['unique_matched_controls'] == 4 and evidence['hash_padding'] == 412
    assert evidence['matched_endpoints'] == 96 and view.target_count == 96
    assert evidence['collision_index_by_group'] == {'over_est_join3orless': 1.}
    assert view.expected_conflicts == ((('d', 'f'), ('d.pk',)),)
    assert view.selection_sha256 == p1._original_negative_view(rows, witnesses[::-1])[0].selection_sha256
    with pytest.raises(ValueError, match='disjoint'):
        p1._original_negative_view(rows, [witnesses[0], *witnesses])
    with pytest.raises(ValueError, match='witness no longer matches'):
        p1._original_negative_view(rows, [{**witnesses[0], 'log_truth_gap': 3}, *witnesses[1:]])
    with pytest.raises(ValueError, match='512-row'):
        p1._original_negative_view({s:r for s,r in rows.items() if not s.startswith('clean')}, witnesses)


def test_sales_geometry_keeps_constant_dimensions_in_the_distance_denominator():
    import numpy as np
    import pytest
    from tools import wsp_p1_same_db as p1

    rows = np.zeros((3, 10))
    rows[:, 0] = [0., .125, .5]
    result = p1._sales_distances(rows)
    assert result['width'] == 10 and result['varying_dimensions'] == 1
    assert result['comparable_pairs'] == 3 and result['pairs_below_003'] == 1
    assert result['max_mean_l1'] == pytest.approx(.05)
    assert result['nearest_mean_l1_quantiles'][0] == pytest.approx(.0125)
    assert p1._sales_distances(np.zeros((2,10)))['pairs_below_003'] == 1
    assert p1._sales_distances(rows[:1])['comparable_pairs'] == 0


def _sales_test_source(tmp_path, monkeypatch):
    import csv
    import hashlib
    import json
    import sqlite3

    data = tmp_path/'data'
    data.mkdir()
    csv_dir = tmp_path/'projected'
    csv_dir.mkdir()
    db = sqlite3.connect(':memory:')
    provision = {'source_directory':str(tmp_path),'columns':{},'files':{},'primary_keys':{}}
    for table,cols in p1._SALES_FIELDS.items():
        count = 56 if table==p1._SALES_FACT else 7
        provision['columns'][table] = [[c,'numeric(7,2)' if c in p1._SALES_MONEY else 'integer',False] for c in cols]
        if table!=p1._SALES_FACT:
            provision['primary_keys'][table] = f'PRIMARY KEY ({cols[0]})'
        db.execute('CREATE TABLE '+table+' ('+','.join(c+' NUMERIC' for c in cols)+')')
        records = []
        for row in range(count):
            values = []
            for i,col in enumerate(cols):
                if i==0 and table!=p1._SALES_FACT:
                    v = str(row+1)
                elif table==p1._SALES_FACT and i<4:
                    v = None if row==0 and i==0 else str(1+(row+i)%9)
                elif (row+i)%13==0:
                    v = None
                elif col in p1._SALES_MONEY:
                    v = f'{((row-3)*9+i)/100:.2f}'
                else:
                    v = str(row+i)
                values.append(v)
            records.append(values)
        db.executemany('INSERT INTO '+table+' VALUES ('+','.join('?' for _ in cols)+')',records)
        raw = ''.join('|'.join(v or '' for v in row)+'|\n' for row in records).encode()
        (data/(table+'.dat')).write_bytes(raw)
        with (csv_dir/(table+'.csv')).open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerows(records)
        provision['files'][table] = {'rows':count,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    ri = tmp_path/'DSGen-software-code-4.0.0'/'tools'/'tpcds_ri.sql'
    ri.parent.mkdir(parents=True)
    ri.write_text('\n'.join(f'alter table catalog_sales add constraint edge_{i} foreign key ({fk}) references {dim} ({pk});'
                            for i,(dim,fk,pk) in enumerate(p1._SALES_EDGES)))
    provision['source_pins'] = {str(ri): hashlib.sha256(ri.read_bytes()).hexdigest()}
    path = tmp_path/'provision.json'
    path.write_text(json.dumps(provision))
    monkeypatch.setattr(p1,'_P1_GOLDEN_PROVISION_SHA',hashlib.sha256(path.read_bytes()).hexdigest())
    return path,csv_dir,db


def test_sales_stats_match_native_price_and_preserve_exact_predicate_units(tmp_path,monkeypatch):
    import numpy as np
    from price.sql import Column,Join
    from price.stats import DatabaseStats,build_stats
    provision,csv_dir,db = _sales_test_source(tmp_path,monkeypatch)
    dest = tmp_path/'stats'
    receipt = p1.build_sales_support_stats(provision,dest)
    joins = [Join(Column(p1._SALES_FACT,fk),Column(d,pk)) for d,fk,pk in p1._SALES_EDGES]
    assert DatabaseStats.load(dest/'stats.json')==build_stats(csv_dir,bins=40,joins=joins)
    projected = {t:np.load(dest/(t+'.npy'),mmap_mode='r') for t in p1._SALES_FIELDS}
    counter = p1._SalesExactCounts(projected)
    assert p1._sales_decode(b'-.07',100)==-7
    assert p1._sales_decode(b'.00',100)==0 and p1._sales_decode(b'',100)==p1._SALES_NULL
    with pytest.raises(ValueError):
        p1._sales_decode(b'1.234',100)
    assert len(receipt['array_sha256'])==5
    total, checked, strata, bounds_seen = 0, 0, set(), set()
    for family,dims,bounds,sql in p1.sales_support_draws(dest):
        strata.add((family,dims[0],len(dims)))
        total += 1
        if total%29==0 or total==1:
            assert counter.count(dims,bounds)==db.execute(sql).fetchone()[0]
            checked += 1
        if total<=16:
            bounds_seen.add(bounds)
    assert total==4096 and checked==142 and len(strata)==32 and len(bounds_seen)>8
    assert p1.build_sales_support_stats(provision,dest)==receipt
    db.close()


def test_sales_stats_refuse_mismatched_source(tmp_path,monkeypatch):
    provision,_,db = _sales_test_source(tmp_path,monkeypatch)
    raw = tmp_path/'data'/'warehouse.dat'
    raw.write_bytes(raw.read_bytes().replace(b'1|',b'9|',1))
    with pytest.raises(ValueError,match='source differs'):
        p1.build_sales_support_stats(provision,tmp_path/'stats')
    db.close()


def test_sales_support_requires_all_declared_edges_and_sql_types(tmp_path,monkeypatch):
    import hashlib
    import json
    provision,_,db = _sales_test_source(tmp_path,monkeypatch)
    spec = json.loads(provision.read_text())
    ri = next(iter(spec['source_pins']))
    src = p1.Path(ri)
    original = src.read_bytes()
    for wrong in ('type','edge'):
        if wrong=='type':
            for c in spec['columns']['catalog_sales']:
                if c[0]=='cs_list_price':
                    c[1]='integer'
        else:
            src.write_bytes(original.replace(b'cs_ship_mode_sk',b'wrong_key',1))
            spec['source_pins'][ri] = hashlib.sha256(src.read_bytes()).hexdigest()
        provision.write_text(json.dumps(spec))
        monkeypatch.setattr(p1,'_P1_GOLDEN_PROVISION_SHA',hashlib.sha256(provision.read_bytes()).hexdigest())
        with pytest.raises(ValueError,match='SQL type' if wrong=='type' else 'join edges differ'):
            p1.build_sales_support_stats(provision,tmp_path/'stats')
    db.close()
