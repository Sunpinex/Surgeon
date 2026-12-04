"""Exact cardinalities on an immutable integer projection of the JOB movie-id star.

For connected inner equijoins on the one movie key, count = sum over keys of
the product of the filtered relation frequencies. All other shapes and types
raise NotImplementedError so callers can execute ordinary COUNT(*) instead.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from math import prod
import operator
from pathlib import Path
import tempfile

import numpy as np

from price.sql import Query, parse_sql


KEYS = {t: ("id" if t == "title" else "movie_id") for t in
        ("title","cast_info","movie_keyword","movie_companies","movie_info","movie_info_idx")}
NULL = np.iinfo(np.int32).min
MAX = np.iinfo(np.int64).max
OPS = {"=":operator.eq, "<":operator.lt, "<=":operator.le, ">":operator.gt, ">=":operator.ge}


# Independent commitments for the archived local replay. New exports bind to their
# own source manifest and can optionally supply a separate projection commitment.
FROZEN_SOURCE = "50a100c4d64d14714ae53420a7ec5863bf91898f0c5edce52246474933b0ed25"
FROZEN_PROJECTION = "229701947498f31040cd043274b64770e0266c42f16b5046c9e86e22f714d645"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified(path, expected):
    if sha(path) != expected:
        raise ValueError(f"content hash mismatch: {path.name}")


def _csv_batches(path, cols):
    # Arrow streams only the requested columns and preserves SQL NULL via a sentinel.
    # The stdlib fallback uses the same conversion and does not require pandas.
    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv
        import pyarrow.compute as pc
    except ImportError:
        import sys
        csv.field_size_limit(sys.maxsize)
        with path.open(encoding="utf8",newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            idx = [header.index(c) for c in cols]
            values = [[] for c in cols]
            for row in reader:
                for dest,i in zip(values,idx):
                    n = int(row[i]) if row[i] else None
                    if n is not None and not NULL < n <= 2147483647:
                        raise ValueError("unsupported integer outside projection domain")
                    dest.append(NULL if n is None else n)
                if len(values[0]) == 65536:
                    yield [np.asarray(a,dtype=np.int32) for a in values]
                    values = [[] for c in cols]
            if values[0]:
                yield [np.asarray(a,dtype=np.int32) for a in values]
        return
    opts = pacsv.ConvertOptions(include_columns=cols, column_types={c:pa.int32() for c in cols},
                                null_values=[""])
    with pacsv.open_csv(path,convert_options=opts,
                        parse_options=pacsv.ParseOptions(newlines_in_values=True)) as stream:
        for batch in stream:
            arrays=[]
            for col in batch.columns:
                # A real INT_MIN collides with the chosen missing-value encoding.
                if pc.any(pc.equal(col, int(NULL))).as_py():
                    raise ValueError("source has INT_MIN; use PostgreSQL COUNT")
                arrays.append(col.fill_null(int(NULL)).to_numpy())
            yield arrays


def build_cache(source, target, snapshot_id):
    source, target = Path(source),Path(target)
    _verified(source/"manifest.json", snapshot_id)
    raw = json.loads((source/"manifest.json").read_text())
    _verified(source/"columns.csv",raw["sha256"]["columns.csv"])
    with (source/"columns.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".movie-counts-",dir=target.parent) as tmp:
        stage=Path(tmp)
        manifest={"format":1,"source_sha256":snapshot_id,"tables":{}}
        (stage/"source-manifest.json").write_bytes((source/"manifest.json").read_bytes())
        for t, key in KEYS.items():
            n = raw["table_counts"][t]
            path = source / (t+".csv")
            _verified(path,raw["sha256"][path.name])
            cols=[r["col"] for r in rows if r["tbl"]==t and r["typ"] in ("smallint","integer")]
            if key not in cols:
                raise ValueError(f"missing integer movie key in {t}")
            arrays = {c:np.lib.format.open_memmap(stage/f"{t}.{c}.npy",mode="w+",dtype="<i4",shape=(n,))
                      for c in cols}
            off=0
            for parts in _csv_batches(path,cols):
                end=off+len(parts[0])
                if end>n:
                    raise ValueError(f"row count exceeds source metadata for {t}")
                for c,a in zip(cols,parts,strict=True):
                    arrays[c][off:end]=a
                off=end
            if off!=n:
                raise ValueError(f"row count differs from source metadata for {t}")
            for a in arrays.values():
                a.flush()
            del arrays
            manifest["tables"][t]={"rows":n,"columns":{c:sha(stage/f"{t}.{c}.npy") for c in cols}}
        (stage/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
        stage.rename(target)


class MovieJoinCounter:
    def __init__(self, tables):
        self.tables=tables
        ranges=[]
        for t,columns in tables.items():
            a=columns[KEYS[t]]
            valid=a[a!=NULL]
            if len(valid):
                ranges.append((int(valid.min()),int(valid.max())))
        self.low=min((a for a,b in ranges),default=0)
        self.width=max((b for a,b in ranges),default=self.low)-self.low+1
        if self.width>10_000_000:
            raise ValueError("key range too wide for exact dense JOB counter")
        # Keep unfiltered counts separately; cap live filtered arrays to limit memory.
        self._unfiltered={}
        self._filtered=lru_cache(maxsize=12)(self._hist)

    @classmethod
    def from_cache(cls,cache_dir,*,snapshot_id,projection_sha256=None):
        base=Path(cache_dir)
        if snapshot_id == FROZEN_SOURCE:
            _verified(base/"manifest.json", FROZEN_PROJECTION)
        if projection_sha256 is not None:
            _verified(base/"manifest.json", projection_sha256)
        _verified(base/"source-manifest.json",snapshot_id)
        source=json.loads((base/"source-manifest.json").read_text())
        meta=json.loads((base/"manifest.json").read_text())
        if meta["source_sha256"]!=snapshot_id or meta["format"]!=1 or set(meta["tables"])!=set(KEYS):
            raise ValueError("incompatible factorized counter snapshot")
        tables={}
        for t,info in meta["tables"].items():
            tables[t]={}
            if info["rows"]!=source["table_counts"][t]:
                raise ValueError("projection row count differs from snapshot")
            for c,h in info["columns"].items():
                if not c.isidentifier():
                    raise ValueError("invalid projected column name")
                path=base/f"{t}.{c}.npy"
                _verified(path,h)
                a=np.load(path,mmap_mode="r",allow_pickle=False)
                if a.dtype!=np.dtype("<i4") or a.shape!=(info["rows"],):
                    raise ValueError("corrupt projected integer column")
                tables[t][c]=a
            if KEYS[t] not in tables[t]:
                raise ValueError("missing projected key")
        return cls(tables)

    def _mask(self,table,terms):
        mask=None
        for c,op,v in terms:
            a=self.tables[table][c]
            valid=OPS[op](a,v)
            # INT_MIN is the sentinel for NULL, which never matches a comparison.
            np.logical_and(valid,a!=NULL,out=valid)
            if mask is None:
                mask=valid
            else:
                np.logical_and(mask,valid,out=mask)
        return mask

    def _hist(self,table,terms):
        a=self.tables[table][KEYS[table]]
        mask=self._mask(table,terms)
        keep=(a!=NULL)
        if mask is not None:
            np.logical_and(keep,mask,out=keep)
        keys=a[keep].astype(np.int64)
        keys-=self.low
        freq=np.bincount(keys,minlength=self.width)
        largest=int(freq.max())
        if largest<=np.iinfo(np.int32).max:
            freq=freq.astype(np.int32)
        return freq,largest

    def count(self,query:Query):
        if not query.tables or len(set(query.tables))!=len(query.tables) or not set(query.tables)<=self.tables.keys():
            raise NotImplementedError("outside the projected JOB relations")
        edges=defaultdict(set)
        for j in query.joins:
            a,b=j.left,j.right
            if a.table not in query.tables or b.table not in query.tables or a.table==b.table or (a.name,b.name)!=(KEYS[a.table],KEYS[b.table]):
                raise NotImplementedError("join does not equate the common movie key")
            edges[a.table].add(b.table)
            edges[b.table].add(a.table)
        connected=set()
        todo=[query.tables[0]]
        while todo:
            t=todo.pop()
            if t not in connected:
                connected.add(t)
                todo.extend(edges[t]-connected)
        if len(connected)!=len(query.tables):
            raise NotImplementedError("disconnected join")
        filters=defaultdict(list)
        for p in query.filters:
            c=p.column
            if c.table not in query.tables or c.name not in self.tables[c.table] or p.op not in OPS or type(p.value) is not int:
                raise NotImplementedError("unprojected column or unsupported comparison/literal")
            if not -(2**63) <= p.value < 2**63:
                raise NotImplementedError("numeric literal exceeds integer comparison precision")
            filters[c.table].append((c.name,p.op,p.value))
        if len(query.tables)==1:
            t=query.tables[0]
            mask=self._mask(t,filters[t])
            return len(self.tables[t][KEYS[t]]) if mask is None else int(mask.sum())
        frequencies=[]
        maxima=[]
        for t in query.tables:
            terms=tuple(sorted(filters[t]))
            if terms:
                freq,maximum=self._filtered(t,terms)
            else:
                if t not in self._unfiltered:
                    self._unfiltered[t]=self._hist(t,())
                freq,maximum=self._unfiltered[t]
            frequencies.append(freq)
            maxima.append(maximum)
        # Maximum possible sum bounds both the final reduction and every product.
        if 0 in maxima:
            return 0
        dtype=np.int64 if self.width*prod(maxima)<=MAX else object
        product=frequencies[0].astype(dtype)
        for freq in frequencies[1:]:
            np.multiply(product,freq,out=product)
        return int(product.sum(dtype=dtype))


def reconcile(cache, data, output, snapshot_id):
    """Trusted evaluator; persist only aggregates for blind and never open final."""
    counter=MovieJoinCounter.from_cache(cache,snapshot_id=snapshot_id)
    report={"snapshot":snapshot_id,"counter_manifest_sha256":sha(Path(cache)/"manifest.json"),
            "method":"exact sum of products of per-key filtered tuple multiplicities","splits":{}}
    for role in ("support","golden","blind"):
        path=Path(data)/(role+".jsonl")
        stats={"checked":0,"equal":0,"local_larger":0,"local_smaller":0,
               "max_absolute_difference":0,"max_relative_difference":0.0}
        with path.open() as f:
            for line in f:
                row=json.loads(line)
                q=parse_sql(row["sql"])
                card=counter.count(q)
                label=int(row["cardinality"])
                if label!=row["cardinality"]:
                    raise ValueError("expected an integer source label")
                delta=card-label
                stats["checked"]+=1
                stats["equal" if not delta else ("local_larger" if delta>0 else "local_smaller")]+=1
                stats["max_absolute_difference"]=max(stats["max_absolute_difference"],abs(delta))
                stats["max_relative_difference"]=max(stats["max_relative_difference"],abs(delta)/max(1,label))
        report["splits"][role]=stats
    Path(output).write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    build=subs.add_parser("build")
    build.add_argument("--raw",type=Path,required=True)
    rec=subs.add_parser("reconcile")
    rec.add_argument("--data",type=Path,required=True)
    rec.add_argument("--out",type=Path,required=True)
    for p in [build,rec]:
        p.add_argument("--cache",type=Path,required=True)
        p.add_argument("--snapshot",required=True)
    args=parser.parse_args()
    if args.action=="build":
        build_cache(args.raw,args.cache,args.snapshot)
    else:
        reconcile(args.cache,args.data,args.out,args.snapshot)


if __name__=="__main__":
    main()
