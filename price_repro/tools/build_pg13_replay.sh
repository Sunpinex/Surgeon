#!/usr/bin/env bash
# Build a separate replay-capable server from the pinned PilotScope checkout.
# The original install and PGDATA can remain online throughout this build.
set -euo pipefail
umask 077
if [[ $# != 1 ]]; then echo "usage: $0 STATE_FROM_provision_pilotscope.sh" >&2; exit 2; fi
state=$(realpath "$1")
tools_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
source "$tools_dir/pg13_compiler.sh"
repo="$state/pilotscope-postgresql"
source_sha=3f119f5cf76f1121a434d658a87633c1b9eacc06
hint_sha=35e8ff6229272c040f417e5d607e5534542f7ff87447d72649b1c4762b90af02
kernel_patch="$tools_dir/../cardest_doctor/integration/pg13/hash_outer_replay.patch"
merge_patch="$tools_dir/../cardest_doctor/integration/pg13/merge_inner_replay.patch"
hint_patch="$tools_dir/../cardest_doctor/integration/pg13/preserve_hash_mem.patch"
prefix="$state/pg13-replay"
[[ -e "$state/build-complete" && -f "$kernel_patch" && -f "$merge_patch" && -f "$hint_patch" ]] || {
    echo "The base build and both checked-in patches are required." >&2; exit 2; }
git -C "$repo" cat-file -e "$source_sha^{commit}"
exec 8>"$state/replay-build.lock"
flock -x 8
if [[ -f "$state/replay-engine.json" ]]; then
    python3 - "$state" "$kernel_patch" "$merge_patch" "$hint_patch" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

state = Path(sys.argv[1])
receipt = json.loads((state / "replay-engine.json").read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
patches = [Path(p) for p in sys.argv[2:]]
if receipt["patch_sha256"] != {p.name: digest(p) for p in patches}:
    raise SystemExit("Existing replay receipt uses different patches. Use a separate build state to preserve the prior installation.")
for name in ("bin/postgres", "lib/postgresql/pg_hint_plan.so"):
    if receipt["sha256"][name] != digest(state / "pg13-replay" / name):
        raise SystemExit(f"Installed replay binary disagrees with receipt: {name}")
PY
    echo "Verified the existing paired replay build at $prefix."
    exit 0
fi
# Stage the complete install before publishing it. PostgreSQL supports relocation
# of its share and library directories along with the program installation.
stage=$(mktemp -d "$state/.replay-build.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/src" "$stage/plugin"
git -C "$repo" archive "$source_sha" | tar -x -C "$stage/src"
patch -d "$stage/src" -p1 < "$kernel_patch"
patch -d "$stage/src" -p1 < "$merge_patch"
(cd "$stage/src" && ./configure --prefix="$prefix" --without-readline --without-zlib --disable-nls &&
    make -j"${JOBS:-4}" && make install DESTDIR="$stage/install")
printf '%s  %s\n' "$hint_sha" "$stage/src/plugins/REL13_1_3_9.tar.gz" | sha256sum -c -
tar -xzf "$stage/src/plugins/REL13_1_3_9.tar.gz" -C "$stage/plugin"
plugin="$stage/plugin/pg_hint_plan-REL13_1_3_9"
patch -d "$plugin" -p1 < "$hint_patch"
staged_prefix="$stage/install$prefix"
# The base PGXS makefiles point to actual installed headers. They're ABI-compatible
# with this replay build. Put only the resulting shared module in the staging tree.
make -C "$plugin" PG_CONFIG="$state/install/bin/pg_config" -j"${JOBS:-4}"
cp "$plugin/pg_hint_plan.so" "$staged_prefix/lib/postgresql/pg_hint_plan.so"
cp -a "$state/install/share/postgresql/extension"/pg_hint_plan* "$staged_prefix/share/postgresql/extension/"
if [[ -e "$prefix" ]]; then
    echo "Unreceipted replay installation exists at $prefix. Choose another state directory or inspect it before rebuilding." >&2
    exit 1
fi
mv "$staged_prefix" "$prefix"
python3 - "$state" "$source_sha" "$kernel_patch" "$merge_patch" "$hint_patch" <<'PY'
from hashlib import sha256
import json, pathlib, sys
state, rev, kern, merge, hint = sys.argv[1:]
state = pathlib.Path(state)
prefix = state/'pg13-replay'
enc = lambda p: sha256(pathlib.Path(p).read_bytes()).hexdigest()
artifact = {"source_commit":rev,
            "sha256":{p:enc(prefix/p) for p in ("bin/postgres","lib/postgresql/pg_hint_plan.so")},
            "patch_sha256":{pathlib.Path(p).name:enc(p) for p in (kern,merge,hint)}}
receipt = state/'replay-engine.json'
temp = state/'replay-engine.json.tmp'
temp.write_text(json.dumps(artifact,indent=2)+'\n')
temp.replace(receipt)
PY
echo "Replay installation built. Stop and start the instance with tools/postgres_job.py."
