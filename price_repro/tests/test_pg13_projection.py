"""Set CARDEST_PG13_REPLAY_BIN to the audit build's bin/ for a real engine test."""
import json
import os
from pathlib import Path
import re
import subprocess

import pytest


def _replay_program(tmp_path):
    directory = os.environ.get('CARDEST_PG13_REPLAY_BIN')
    if not directory:
        pytest.skip('requires the PostgreSQL 13.1 replay build')
    binary = Path(directory).resolve()
    assert subprocess.check_output([binary/'postgres','--version'],text=True).strip() == 'postgres (PostgreSQL) 13.1'
    # Private standalone backend: no connections to the running research dataset.
    data = tmp_path/'data'
    subprocess.run([binary/'initdb','--no-locale','-A','trust','-D',data],check=True,capture_output=True)
    return binary, data


def test_native_hash_outer_projection_preserves_cost(tmp_path):
    binary, data = _replay_program(tmp_path)
    explain = 'EXPLAIN (VERBOSE, FORMAT JSON) SELECT COUNT(*) FROM m aa JOIN r bb ON aa.k=bb.k;'
    commands = ['CREATE TABLE m(k int, v int, s text);', 'CREATE TABLE r(k int, v int, s text);',
                "INSERT INTO m SELECT a,a%11,'demo' FROM generate_series(1,1000) a;",
                "INSERT INTO r SELECT a,a%13,'demo' FROM generate_series(1,100) a;",
                'ANALYZE m;', 'ANALYZE r;', 'SET max_parallel_workers_per_gather=0;',
                "SET work_mem='16MB';", explain, "SET cardest_doctor.replay_small_tlist='aa,bb';", explain,
                "SET cardest_doctor.replay_small_tlist='';", "SET cardest_doctor.replay_physical_tlist='aa,bb';", explain]
    run = subprocess.run([binary/'postgres','--single','-D',data,'postgres'], input='\n'.join(commands)+'\n',
                         capture_output=True,text=True,check=True)
    decoder = json.JSONDecoder()
    plans = [decoder.raw_decode(run.stdout[m.start():])[0][0]['Plan']
             for m in re.finditer(r'\[\s*\{\s*"Plan"',run.stdout)]
    assert len(plans) == 3
    outer = [p['Plans'][0]['Plans'][0] for p in plans]
    assert [p['Output'] for p in outer] == [['aa.k','aa.v','aa.s'], ['aa.k'], ['aa.k','aa.v','aa.s']]
    assert len({p['Total Cost'] for p in plans}) == 1
    assert plans[0] == plans[2]


def test_native_merge_materialization_uses_postgresql_costs(tmp_path):
    binary, data = _replay_program(tmp_path)
    query = 'EXPLAIN(VERBOSE,FORMAT JSON) SELECT COUNT(*) FROM m aa JOIN r bb ON aa.k=bb.k;'
    commands = ['CREATE TABLE m(k int,x int);', 'CREATE TABLE r(k int,x int);',
                'INSERT INTO m SELECT a%20,a FROM generate_series(1,1000) a;',
                'INSERT INTO r SELECT a%20,a FROM generate_series(1,300) a;',
                'CREATE INDEX m_k ON m(k);','CREATE INDEX r_k ON r(k);',
                'VACUUM ANALYZE m;','VACUUM ANALYZE r;','SET max_parallel_workers_per_gather=0;',
                'SET enable_hashjoin=off;','SET enable_nestloop=off;',
                'SET enable_seqscan=off;','SET enable_sort=off;',
                'SET enable_material=on;',query,'SET enable_material=off;',query,
                "SET cardest_doctor.replay_merge_material_inner='aa,bb';",query]
    proc = subprocess.run([binary/'postgres','--single','-D',data,'postgres'], check=True,
                          text=True,capture_output=True,input='\n'.join(commands)+'\n')
    decoder = json.JSONDecoder()
    material,bare,forced = [decoder.raw_decode(proc.stdout[m.start():])[0][0]['Plan']
                            for m in re.finditer(r'\[\s*\{\s*"Plan"',proc.stdout)]
    assert material['Plans'][0]['Plans'][1]['Node Type'] == 'Materialize'
    assert bare['Plans'][0]['Plans'][1]['Node Type'] == 'Index Only Scan'
    assert material == forced
    assert bare['Total Cost'] > forced['Total Cost']
