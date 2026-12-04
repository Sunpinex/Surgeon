#!/usr/bin/env bash
# Build the next PostgreSQL replay overlay from its pinned, configured parent.
set -euo pipefail
umask 077

case $# in
    2|4) ;;
    *) printf 'usage: bash %s V4_RUNTIME V5_RUNTIME\n       bash %s PARENT_RUNTIME TARGET_RUNTIME PARENT_MANIFEST_SHA256 OVERLAY_SHA256\n' "$0" "$0" >&2
       exit 2 ;;
esac
parent=$(realpath "$1")
target=$(realpath -m "$2")
if (( $# == 2 )); then
    version=5
    overlay_name=parameterized_index_replay.patch
else
    version=$(python3 -c 'import json,sys; print(7 if "parallel_finalize_replay.patch" in json.load(open(sys.argv[1]))["patch_sha256"] else 6)' "$parent/replay-engine.json")
    if (( version == 7 )); then
        overlay_name=nested_outer_gather_replay.patch
    else
        overlay_name=parallel_finalize_replay.patch
    fi
fi
tools_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
overlays="$tools_dir/../cardest_doctor/integration/pg13"
overlay="$overlays/$overlay_name"
if [[ $target == "$parent" || $target == "$parent/"* || ! -f $overlay ]]; then
    echo "A separate v$version destination and the checked-in patch are required." >&2
    exit 2
fi

mkdir -p "$target"
exec 8>"$target/replay-build.lock"
flock -x 8
if [[ -e $target/pg13-replay || -e $target/pgsrc-replay || -e $target/replay-engine.json ]]; then
    echo "The v$version destination already contains a build." >&2
    exit 2
fi

make_bin=${MAKE:-make}
if ! command -v "$make_bin" >/dev/null && [[ $make_bin == make ]]; then
    if (( version >= 6 )); then
        make_bin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["build_attestation"]["make"]["path"])' "$parent/replay-engine.json")
    else
        make_bin="$(dirname "$parent")/buildtools/bin/make"
    fi
fi
make_bin=$(realpath "$(command -v "$make_bin")")
compiler=$(sed -n 's/^CC = //p' "$parent/pgsrc-replay/src/Makefile.global")
compiler=$(realpath "$(command -v "$compiler")")
unset MAKEFLAGS MFLAGS MAKEOVERRIDES

stage=$(mktemp -d "$target/.replay-build.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

python3 - "$parent" "$stage" "$overlays" "$compiler" "$make_bin" "$version" "$overlay_name" "${3-}" "${4-}" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

parent, stage, overlays, compiler, make = map(Path, sys.argv[1:6])
version, overlay_name, parent_pin, overlay_pin = sys.argv[6:]
source = parent / "pgsrc-replay"
manifest = parent / "replay-engine.json"
receipt = json.loads(manifest.read_bytes())

def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()

artifacts = {"bin/postgres", "lib/postgresql/pg_hint_plan.so"}
patches = {"aggregate_merge_replay.patch", "hash_outer_replay.patch",
           "merge_inner_replay.patch", "preserve_hash_mem.patch"}
if version in ("6", "7"):
    patches.add("parameterized_index_replay.patch")
    if digest(manifest) != parent_pin:
        raise SystemExit("parent manifest differs from its pinned digest")
    for name, path in (("compiler", compiler), ("make", make)):
        if digest(path) != receipt["build_attestation"][name]["sha256"]:
            raise SystemExit(f"{name} differs from the pinned parent build toolchain")
if version == "7":
    patches.add("parallel_finalize_replay.patch")
if (receipt.get("source_commit") != "3f119f5cf76f1121a434d658a87633c1b9eacc06"
        or set(receipt["sha256"]) != artifacts or set(receipt["patch_sha256"]) != patches):
    raise SystemExit("expected a complete pinned parent build receipt")
for name, expected in receipt["sha256"].items():
    if digest(parent / "pg13-replay" / name) != expected:
        raise SystemExit(f"parent installation differs from its receipt: {name}")
for name, expected in receipt["patch_sha256"].items():
    if digest(overlays / name) != expected:
        raise SystemExit(f"parent patch differs from its receipt: {name}")
if digest(source / "src/backend/postgres") != receipt["sha256"]["bin/postgres"]:
    raise SystemExit("compiled parent source tree differs from the installed backend")

header = (source / "src/include/pg_config.h").read_text(encoding="utf-8")
compiler_version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
configured_version = next(line for line in header.splitlines() if line.startswith("#define PG_VERSION_STR "))
if compiler_version.partition(" ")[2] not in configured_version:
    raise SystemExit("current compiler differs from the configured parent toolchain")
make_version = subprocess.check_output([make, "--version"], text=True).splitlines()[0]
flags = re.search(r"^CFLAGS = (.+)$", (source / "src/Makefile.global").read_text(), re.M)
if flags is None:
    raise SystemExit("configured parent CFLAGS missing")
overlay = overlays / overlay_name
overlay_hash = digest(overlay)
if version != "5" and overlay_hash != overlay_pin:
    raise SystemExit("overlay differs from its pinned digest")
receipt["patch_sha256"][overlay.name] = overlay_hash
receipt["build_attestation"] = {
    "parent_manifest_sha256": digest(manifest),
    "parent_postgres_sha256": receipt["sha256"]["bin/postgres"],
    "compiler": {"path": str(compiler), "sha256": digest(compiler), "version": compiler_version,
                 "configured_cflags": flags.group(1)},
    "make": {"path": str(make), "sha256": digest(make), "version": make_version},
}
(stage / "replay-engine.json").write_text(json.dumps(receipt, indent=2) + "\n")
PY

cp -a --reflink=auto "$parent/pgsrc-replay" "$stage/source"
cp -a --reflink=auto "$parent/pg13-replay" "$stage/install"
cp -- "$overlay" "$stage/$overlay_name"

# The configured parent tree has generated-header links that refer to the original
# source directory. Retarget all links to this copy so the build uses its own
# files and the tree remains usable after it is moved out of staging.
cat > "$stage/relocate.py" <<'PY'
from pathlib import Path
import os
import re
import sys

tree, old_tree = map(Path, sys.argv[1:])
status = tree / "config.status"
old_stat = status.stat()
text = status.read_text(encoding="utf-8")
updated = re.sub(r"^ac_pwd=.*$", 'ac_pwd="$(pwd -P)"', text, count=1, flags=re.M)
if updated != text:
    status.write_text(updated, encoding="utf-8")
    os.utime(status, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

makefile = tree / "src/Makefile.global"
text = makefile.read_text(encoding="utf-8")
if "$(abspath $(top_builddir))" not in text:
    prior_source = re.search(r"^abs_top_srcdir = (.+)$", text, re.M)
    if prior_source is None:
        raise SystemExit("configured source directory missing")
    roots = (tree, old_tree, Path(prior_source.group(1)))
    text = re.sub(r"^abs_top_(build|src)dir = .+$",
                  lambda m: f"abs_top_{m.group(1)}dir = $(abspath $(top_builddir))", text, flags=re.M)
    makefile.write_text(text, encoding="utf-8")
else:
    roots = (tree, old_tree)
for link in tree.rglob("*"):
    if not link.is_symlink():
        continue
    target = link.readlink()
    if target.is_absolute():
        relative = next((target.relative_to(root) for root in roots if target.is_relative_to(root)), None)
        if relative is None:
            raise SystemExit(f"unexpected absolute source link: {link.relative_to(tree)}")
        replacement = tree / relative
        link.unlink()
        link.symlink_to(os.path.relpath(replacement, link.parent))
    if not link.resolve(strict=True).is_relative_to(tree):
        raise SystemExit(f"source link escapes the build: {link.relative_to(tree)}")
PY
python3 "$stage/relocate.py" "$stage/source" "$parent/pgsrc-replay"

patch -d "$stage/source" -p1 --fuzz=0 < "$stage/$overlay_name"
"$make_bin" -C "$stage/source/src/backend" -j"${JOBS:-4}" CC="$compiler"
python3 "$stage/relocate.py" "$stage/source" "$parent/pgsrc-replay"
cp "$stage/source/src/backend/postgres" "$stage/install/bin/postgres"

python3 - "$stage" "$overlay" "$compiler" "$make_bin" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

stage, overlay, compiler, make = map(Path, sys.argv[1:])
manifest = stage / "replay-engine.json"
receipt = json.loads(manifest.read_bytes())

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

overlay_hash = receipt["patch_sha256"][overlay.name]
if digest(overlay) != overlay_hash or digest(stage / overlay.name) != overlay_hash:
    raise SystemExit("source patch changed during the build")
for name, path in (("compiler", compiler), ("make", make)):
    if digest(path) != receipt["build_attestation"][name]["sha256"]:
        raise SystemExit(f"{name} changed during the build")
postgres = digest(stage / "install/bin/postgres")
if postgres == receipt["sha256"]["bin/postgres"]:
    raise SystemExit("target backend was not rebuilt")
if digest(stage / "install/lib/postgresql/pg_hint_plan.so") != receipt["sha256"]["lib/postgresql/pg_hint_plan.so"]:
    raise SystemExit("replay overlay must preserve the pinned pg_hint_plan module")
receipt["sha256"]["bin/postgres"] = postgres
manifest.write_text(json.dumps(receipt, indent=2) + "\n")
PY
"$stage/install/bin/postgres" --version | grep -Fx 'postgres (PostgreSQL) 13.1'
mv "$stage/install" "$target/pg13-replay"
mv "$stage/source" "$target/pgsrc-replay"
mv "$stage/replay-engine.json" "$target/replay-engine.json"
printf 'Built PostgreSQL 13.1 replay v%s in %s\n' "$version" "$target"
