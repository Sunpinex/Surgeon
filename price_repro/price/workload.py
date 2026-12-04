"""Read one query per line, preserving provenance for parsing errors and predictions."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class Record:
    sql: str
    pg_estimate: float | None
    cardinality: float | None
    query_id: str | int
    line: int


def read_records(path: Path | str) -> Iterator[Record]:
    """JSONL, or the official SQL||actual||pg[||@id@] text format."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                if line.startswith("{"):
                    obj = json.loads(line)
                    sql, pg, actual = obj["sql"], obj.get("pg_estimate"), obj.get("cardinality")
                    identifier = obj.get("id", number)
                else:
                    tag = re.search(r"\|\|(@[^|]*@)\s*$", line)
                    identifier = tag.group(1) if tag else number
                    body = line[:tag.start()] if tag else line.removesuffix("||")
                    sql, actual, pg = body.rsplit("||", 2)
                if not isinstance(sql, str) or not sql.strip():
                    raise ValueError("missing SQL")
                yield Record(sql, None if pg is None else float(pg),
                             None if actual is None else float(actual), identifier, number)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{number}: invalid workload record ({exc})") from exc
