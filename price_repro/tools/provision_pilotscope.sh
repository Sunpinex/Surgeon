#!/usr/bin/env bash
# Provision a private PostgreSQL 13.1 + PilotScope kernel and start it on loopback.
# Usage: bash tools/provision_pilotscope.sh [state-directory] [port]
# Linux build prerequisites: git, tar, gcc, GNU make, bison >=2.3, flex >=2.5.31,
# Perl and standard libc development headers. No root or OS service is needed.
set -euo pipefail
umask 077
tools_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
source "$tools_dir/pg13_compiler.sh"

tag=3f119f5cf76f1121a434d658a87633c1b9eacc06
hint_sha=35e8ff6229272c040f417e5d607e5534542f7ff87447d72649b1c4762b90af02
state=$(realpath -m "${1:-./.cardest-pg13}")
port=${2:-55431}
[[ $port =~ ^[0-9]+$ && $port -ge 1024 && $port -le 65535 ]] || { echo 'Specify a TCP port in 1024..65535' >&2; exit 2; }
[[ $(id -u) -ne 0 ]] || { echo 'PostgreSQL initdb requires a non-root account' >&2; exit 2; }
mkdir -p "$state"
exec 9>"$state/provision.lock"
flock -x 9
prefix="$state/install"
source_dir="$state/pilotscope-postgresql"
data="$state/data"
if [[ ! -e "$state/build-complete" ]]; then
    if [[ ! -e "$source_dir/.git" ]]; then
        mkdir -p "$source_dir"
        git -C "$source_dir" init -q
    fi
    if ! git -C "$source_dir" cat-file -e "$tag^{commit}" 2>/dev/null; then
        git -C "$source_dir" fetch --depth=1 https://github.com/alibaba/pilotscope.git "$tag"
    fi
    git -C "$source_dir" checkout -q --detach "$tag"
    [[ $(git -C "$source_dir" rev-parse HEAD) == "$tag" ]]
    (cd "$source_dir" && ./configure --prefix="$prefix" --without-readline --without-zlib --disable-nls &&
        make -j"${JOBS:-4}" && make install)
    printf '%s  %s\n' "$hint_sha" "$source_dir/plugins/REL13_1_3_9.tar.gz" | sha256sum -c -
    mkdir -p "$state/plugins"
    tar -xzf "$source_dir/plugins/REL13_1_3_9.tar.gz" -C "$state/plugins"
    make -C "$state/plugins/pg_hint_plan-REL13_1_3_9" PG_CONFIG="$prefix/bin/pg_config" -j"${JOBS:-4}"
    make -C "$state/plugins/pg_hint_plan-REL13_1_3_9" PG_CONFIG="$prefix/bin/pg_config" install
    "$prefix/bin/postgres" --version | grep -F '13.1'
    printf '%s\n' "$tag" > "$state/build-complete"
fi
if [[ ! -f "$data/PG_VERSION" ]]; then
    # Random private credentials persist across retries. The cluster never
    # modifies a system service, a system pg_hba.conf or the user's .pgpass.
    if [[ ! -f "$state/admin-password" ]]; then
        python3 -c 'import secrets; print(secrets.token_hex(24))' > "$state/admin-password"
    fi
    "$prefix/bin/initdb" -D "$data" -U cardest --encoding=UTF8 --locale=C \
        --auth=scram-sha-256 --pwfile="$state/admin-password"
fi
if [[ ! -f "$state/admin-password" || $(cat "$data/PG_VERSION") != 13 ]]; then
    echo 'This state directory lacks its private credentials or contains another PG installation' >&2
    exit 1
fi
printf '127.0.0.1:%s:*:cardest:%s\n' "$port" "$(cat "$state/admin-password")" > "$state/pgpass"
export PGPASSFILE="$state/pgpass" PGUSER=cardest PGHOST=127.0.0.1 PGPORT="$port"
if [[ -f "$state/replay-engine.json" ]]; then
    # Release the provisioning lease; the lifecycle helper validates both replay
    # binaries and obtains the same lease while switching the engine.
    flock -u 9
    python3 "$tools_dir/postgres_job.py" --runtime "$state" start
    flock -x 9
elif ! "$prefix/bin/pg_ctl" -D "$data" status >/dev/null; then
    "$prefix/bin/pg_ctl" -D "$data" -l "$state/server.log" -w -o \
        "-p $port -c listen_addresses=127.0.0.1 -c unix_socket_directories='' -c shared_preload_libraries=pg_hint_plan" start 9>&-
fi
actual=$("$prefix/bin/psql" -XAtw -d postgres -c 'SHOW server_version_num')
[[ $actual == 130001 ]] || { echo 'Expected server_version_num=130001' >&2; exit 1; }
if [[ $( "$prefix/bin/psql" -XAtw -d postgres -c "SELECT 1 FROM pg_database WHERE datname='imdb'" ) != 1 ]]; then
    "$prefix/bin/createdb" -w imdb
fi
printf 'export PGHOST=127.0.0.1 PGPORT=%q PGUSER=cardest PGDATABASE=imdb PGPASSFILE=%q\n' \
    "$port" "$state/pgpass" > "$state/client.env"
printf 'PostgreSQL %s PilotScope ready. Load client settings with: source %q\n' "$actual" "$state/client.env"
