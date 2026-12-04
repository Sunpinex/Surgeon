"""Train native-schema MSCN on support and switch the existing DoctorSession/Judge to it.

The example uses only six sampled JOB movie-star base relations for feature
construction. Feature vocabulary and min/max ranges are fixed before reading
queries; training and normalization of target cardinality use support alone.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from price.sql import Column, parse_sql
from cardest_doctor.adapters.mscn_adapter import MSCN, MSCNAdapter, MSCNExample
from cardest_doctor.datasets import EXPERIMENT_MANIFEST_SHA, check, verify
from cardest_doctor.experiment import _latency, _write_json, freeze_id
from cardest_doctor.framework.judge import Judge, q_metrics
from cardest_doctor.framework.orchestrator import DoctorSession
from .factorized import FROZEN_SOURCE, KEYS, NULL, OPS, MovieJoinCounter


class JobFeatures:
    def __init__(self, cache, bits=1000, seed=42):
        # Verifies the bytes of all projected columns prior to producing bitmaps.
        self.counter = MovieJoinCounter.from_cache(cache, snapshot_id=FROZEN_SOURCE)
        tables = self.counter.tables
        self.names = sorted(tables)
        self.schema = {t: sorted(tables[t]) for t in self.names}
        self.columns = [Column(t,c) for t in self.names for c in self.schema[t]]
        self.edges = list(itertools.combinations(self.names, 2))
        self.ops = sorted(OPS)
        self.bits = bits
        self.samples, self.ranges = {}, {}
        rng = np.random.default_rng(seed)
        for t in self.names:
            rows = rng.choice(len(tables[t][KEYS[t]]), bits, replace=False)
            for c in self.schema[t]:
                a = tables[t][c]
                self.samples[Column(t,c)] = a[rows].copy()
                low, high = np.iinfo(np.int32).max, NULL
                for i in range(0,len(a),1024*1024):
                    piece = a[i:i+1024*1024]
                    low = min(low, piece.min(initial=low, where=piece!=NULL))
                    high = max(high, piece.max(initial=high))
                self.ranges[Column(t,c)] = (int(low),int(high))
        self.widths = (len(self.names)+bits,len(self.columns)+len(self.ops)+1,len(self.edges))
        h = hashlib.sha256()
        for col in self.columns:
            h.update(self.samples[col].tobytes())
            h.update(json.dumps([col.table,col.name,self.ranges[col]]).encode())
        self.encoding_id = h.hexdigest()

    def encode(self, sql, cardinality=None):
        return self.encode_query(parse_sql(sql, self.schema), cardinality)

    def encode_query(self, q, cardinality=None):
        predicates = np.zeros((len(q.filters), self.widths[1]),np.float32)
        filters = defaultdict(list)
        for i,p in enumerate(q.filters):
            lo, hi = self.ranges[p.column]
            literal = float(p.value)
            predicates[i,self.columns.index(p.column)] = 1
            predicates[i,len(self.columns)+self.ops.index(p.op)] = 1
            predicates[i,-1] = (literal-lo)/max(1,hi-lo)
            filters[p.column.table].append(p)
        samples = np.zeros((len(q.tables),self.widths[0]),np.float32)
        for i,t in enumerate(q.tables):
            samples[i,self.names.index(t)] = 1
            bitmap = np.ones(self.bits, dtype=bool)
            for p in filters[t]:
                values = self.samples[p.column]
                bitmap &= (values!=NULL) & OPS[p.op](values,float(p.value))
            samples[i,len(self.names):] = bitmap
        joins = np.zeros((len(q.joins),self.widths[2]),np.float32)
        for i,j in enumerate(q.joins):
            a,b = j.left,j.right
            if a.name!=KEYS[a.table] or b.name!=KEYS[b.table]:
                raise ValueError('JOIN key outside the frozen movie-star schema')
            joins[i,self.edges.index(tuple(sorted((a.table,b.table))))] = 1
        return MSCNExample(samples,predicates,joins,cardinality)


def _records(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def load_visible(encoder,path):
    return [encoder.encode(r['sql'],r['cardinality']) for r in _records(path)]


def judge_rows(encoder,path):
    # Raw blind targets go straight into Judge's private split. The prediction
    # input has no target, so an adapter cannot access it during inference.
    return {r['id']:(r['sql'],r['cardinality'],encoder.encode(r['sql'])) for r in _records(path)}


def fit(rows, encoder, seed, epochs=60):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    y = torch.tensor([r.cardinality for r in rows],dtype=torch.float32).log1p()
    model = MSCN(*encoder.widths, hidden=64, log_max=float(y.max()), encoding_id=encoder.encoding_id)
    adapter = MSCNAdapter(model)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(rows),generator=rng).split(48):
            chosen = [rows[i] for i in indices.tolist()]
            optimizer.zero_grad(set_to_none=True)
            # Minimize log q-error (L1 distance in log1p space) to stabilize
            # the long tails in these small, support-only training batches.
            loss = torch.nn.functional.l1_loss(adapter.forward_tensor(chosen),y[indices])
            loss.backward()
            optimizer.step()
    model.eval()
    return adapter


def _load_checkpoint(payload, encoder):
    if (payload.get("format") != "mscn-doctor-v1" or payload.get("source_sha256") != FROZEN_SOURCE
            or payload["config"]["encoding_id"] != encoder.encoding_id):
        raise ValueError("MSCN checkpoint differs from the bound data snapshot or feature encoding")
    model = MSCN(**payload["config"])
    if model.widths != encoder.widths:
        raise ValueError("MSCN checkpoint feature widths differ from the verified bitmap encoder")
    model.load_state_dict(payload["state_dict"], strict=True)
    return MSCNAdapter(model)


def run(cache, splits, out, *, seed=42, epochs=60, baseline_checkpoint=None,
        live_audit_manifest=None, audit_dir=None, controller="local"):
    if out.exists():
        raise FileExistsError(f'Choose a new run directory: {out}')
    if live_audit_manifest is not None:
        check(live_audit_manifest, FROZEN_SOURCE)
        if not all(os.environ.get(key) for key in ("PGUSER", "PGDATABASE")):
            raise ValueError("live audit requires the local PostgreSQL connection environment")
    elif audit_dir is not None:
        raise ValueError("a live audit directory needs the local snapshot manifest")
    manifest = verify(splits, EXPERIMENT_MANIFEST_SHA)
    torch.set_num_threads(1)
    checkpoint = None
    if baseline_checkpoint is not None:
        checkpoint = torch.load(baseline_checkpoint, map_location="cpu", weights_only=True)
        seed = checkpoint["sample_seed"]
    encoder = JobFeatures(cache,seed=seed)
    support = load_visible(encoder,splits/'support.jsonl')
    if checkpoint is None:
        started = time.monotonic()
        adapter = fit(support,encoder,seed,epochs)
        training = {'labels':'released support only','seed':seed, 'epochs':epochs,
                    'seconds':time.monotonic()-started, 'objective':'L1 log1p cardinality', 'optimizer':'Adam',
                    'weights':'locally trained native MSCN; supplied checkpoint is not the original authors\' weights'}
    else:
        adapter = _load_checkpoint(checkpoint, encoder)
        training = {"source":"frozen local MSCN checkpoint", "seed":seed}
    original = MSCNAdapter(deepcopy(adapter.model))
    out.mkdir(parents=True, mode=0o700)
    baseline_id = freeze_id(adapter)
    torch.save({'format':'mscn-doctor-v1','state_dict':original.model.state_dict(),
                'config':asdict(original.model.config),'sample_seed':seed,'source_sha256':FROZEN_SOURCE},out/'mscn.pt')
    golden = load_visible(encoder,splits/'golden.jsonl')
    audit_options = {}
    if live_audit_manifest is not None:
        from cardest_doctor.framework.pg_audit import _atomic_json, digest
        from .live_audit import live_provider
        audit_dir = audit_dir if audit_dir is not None else out / "audit"
        collect = live_provider(stats=None, baseline=original, snapshot_id=FROZEN_SOURCE, audit_dir=audit_dir,
                                cache_path=audit_dir / "counts.sqlite", factorized=encoder.counter,
                                local_snapshot_id=FROZEN_SOURCE, schema=encoder.schema,
                                proper_encoder=encoder.encode_query)

        def provider(request, staged):
            _atomic_json(audit_dir / "requests" / f"{digest(request)}.json", request)
            return collect(request, staged)

        audit_options = {"audit_dir":audit_dir, "local_snapshot_id":FROZEN_SOURCE, "audit_provider":provider}
    judge = Judge(golden=judge_rows(encoder,splits/'golden.jsonl'),
                  blind=judge_rows(encoder,splits/'blind.jsonl'),baseline_predictor=original,
                  baseline_id=baseline_id,objective='p95', **audit_options)
    baseline = judge.evaluate(original, candidate_id=baseline_id,
                              ledger={'level':'baseline','repair_seconds':0.,'extra_bytes':0,'latency_delta_ms':0.})
    candidates = []
    def evaluate(ledger):
        candidate_id = freeze_id(adapter)
        stage = out / "candidates" / candidate_id
        stage.mkdir(parents=True, exist_ok=True)
        _write_json(stage / "patches.json", adapter.export_patches())
        timing = _latency(original,adapter,support[:16],5)
        report = judge.evaluate(adapter,candidate_id=candidate_id,
                                ledger={**ledger,'latency_delta_ms':timing['latency_delta_ms']})
        report["candidate_id"] = candidate_id
        candidates.append(report)
        return report
    session = DoctorSession(adapter,support,golden,evaluate,log_path=out/'trace.jsonl')
    if controller == "stdio":
        session.run_stdio()
    else:
        session.run_demo()
    report = {'model':'MSCN','controller':controller,'framework_classes':[type(session).__name__,type(judge).__name__],
              'capabilities':list(session.registry),'split_manifest_sha256':EXPERIMENT_MANIFEST_SHA,
              'raw_source_sha256':FROZEN_SOURCE,'encoding_id':encoder.encoding_id,'bitmap_rows':encoder.bits,
              'support_count':len(support),'golden_count':len(golden),'blind_count':manifest['subsets']['blind']['count'],
              'feature_widths':encoder.widths,'training':training,
              'support':q_metrics(original.predict(support,False),[r.cardinality for r in support]),
              'baseline':baseline,'candidates':candidates,'steps':session.steps,'commit_tag':session.last_commit,
              'baseline_id':baseline_id,'selected_id':freeze_id(adapter),'final_evaluated':False,
              'plan_audit':{'enabled':live_audit_manifest is not None,
                            'snapshot_id':FROZEN_SOURCE if live_audit_manifest is not None else None}}
    _write_json(out/'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',required=True,type=Path)
    parser.add_argument('--splits',type=Path,default=Path('doctor_runs/imdb/data'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--baseline-checkpoint', type=Path)
    parser.add_argument('--live-audit-manifest', type=Path)
    parser.add_argument('--audit-dir', type=Path)
    parser.add_argument('--controller', choices=('local', 'stdio'), default='local')
    args = parser.parse_args()
    if args.epochs<1:
        parser.error('epochs must be positive')
    report = run(args.cache,args.splits,args.out,seed=args.seed,epochs=args.epochs,
                 baseline_checkpoint=args.baseline_checkpoint, live_audit_manifest=args.live_audit_manifest,
                 audit_dir=args.audit_dir, controller=args.controller)
    print(json.dumps({k:report[k] for k in ('model','support_count','golden_count','blind_count','steps','commit_tag')},indent=2))
    print('Blind median / P95 q-error:', report['baseline']['blind']['baseline']['p50'],report['baseline']['blind']['baseline']['p95'])


if __name__=='__main__':
    main()
