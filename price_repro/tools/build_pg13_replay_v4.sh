#!/usr/bin/env bash
# Incrementally build v4 from a verified, already compiled v3 runtime.
set -euo pipefail
umask 077
if (( $# != 2 )); then
    echo "usage: bash $0 V3_RUNTIME V4_RUNTIME" >&2
    exit 2
fi
v3=$(realpath "$1")
v4=$(realpath -m "$2")
tools_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
overlay="$tools_dir/../cardest_doctor/integration/pg13/aggregate_merge_replay.patch"
if [[ $v3 == "$v4" || -e $v4/pg13-replay || -e $v4/pgsrc-replay || -e $v4/replay-engine.json ]]; then
    echo "choose a separate v4 path without an existing installation" >&2
    exit 2
fi
mkdir -p "$v4"
exec 8>"$v4/replay-build.lock"
flock -x 8
if [[ -e $v4/pg13-replay || -e $v4/pgsrc-replay || -e $v4/replay-engine.json ]]; then
    echo "this v4 destination already contains an installation" >&2
    exit 2
fi
python3 - "$v3" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
receipt = json.loads((root / "pg13-ops/replay-engine.json").read_bytes())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for path, expected in receipt["sha256"].items():
    if digest(root / "pg13-replay" / path) != expected:
        raise SystemExit("v3 installation differs from its build receipt")
if digest(root / "pgsrc-replay/src/backend/postgres") != receipt["sha256"]["bin/postgres"]:
    raise SystemExit("v3 compiled source tree differs from the installed backend")
PY
stage=$(mktemp -d "$v4/.replay-build.XXXXXXXX")
cp -a --reflink=auto "$v3/pgsrc-replay" "$stage/source"
cp -a --reflink=auto "$v3/pg13-replay" "$stage/install"
patch -d "$stage/source" -p1 --fuzz=0 < "$overlay"
make_bin=${MAKE:-make}
if ! command -v "$make_bin" >/dev/null && [[ $make_bin == make && -x $v3/buildtools/bin/make ]]; then
    make_bin="$v3/buildtools/bin/make"
fi
"$make_bin" -C "$stage/source/src/backend" -j"${JOBS:-4}" \
    abs_top_builddir="$stage/source" abs_top_srcdir="$stage/source"
cp "$stage/source/src/backend/postgres" "$stage/install/bin/postgres"
python3 - "$v3" "$stage" "$overlay" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

v3, stage, overlay = map(Path, sys.argv[1:])
receipt = json.loads((v3 / "pg13-ops/replay-engine.json").read_bytes())
receipt["patch_sha256"][overlay.name] = sha256(overlay.read_bytes()).hexdigest()
receipt["sha256"]["bin/postgres"] = sha256((stage / "install/bin/postgres").read_bytes()).hexdigest()
(stage / "replay-engine.json").write_text(json.dumps(receipt, indent=2) + "\n")
PY
mv "$stage/install" "$v4/pg13-replay"
mv "$stage/source" "$v4/pgsrc-replay"
mv "$stage/replay-engine.json" "$v4/replay-engine.json"
rmdir "$stage"
printf 'Built PostgreSQL 13.1 replay v4 in %s\n' "$v4"
