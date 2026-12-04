#!/usr/bin/env bash
# Run inside the local IMDB server's network namespace with libpq settings exported.
set -euo pipefail
umask 077
: "${DOCTOR_PYTHON:=python}"
: "${DOCTOR_THREADS:=2}"
if [[ $# -ne 5 ]]; then
    echo "usage: $0 RUN_DIR CANDIDATE_SHA RAW_EXPORT_DIR NUMERIC_CACHE_DIR PRIVATE_AUDIT_DIR" >&2
    exit 2
fi
run=$1
candidate=$2
export_dir=$3
counter_dir=$4
receipts=$5
if [[ ! $candidate =~ ^[[:xdigit:]]{64}$ ]]; then
    echo "expected an experiment candidate fingerprint" >&2
    exit 2
fi
snapshot=$(sha256sum "$export_dir/manifest.json" | cut -d' ' -f1)
mkdir -p "$receipts/requests"
request="$receipts/requests/$candidate-$snapshot.json"
if [[ ! -f $request ]]; then
    "$DOCTOR_PYTHON" -m cardest_doctor audit-request --threads "$DOCTOR_THREADS" \
        --run-dir "$run" --candidate "$candidate" --local-snapshot-id "$snapshot" --out "$request"
fi
"$DOCTOR_PYTHON" -m cardest_doctor.integration.live_audit --request "$request" \
    --snapshot "$snapshot" --allow-local-plan-truth --factorized-cache "$counter_dir" \
    --baseline artifacts/official/results/model_params.pth --stats cardest_doctor_assets/input/datas/statistics/finetune/imdb \
    --candidate-patches "$run/candidates/$candidate/patches.json" \
    --cache "$receipts/counts.sqlite" --audit-dir "$receipts" --threads "$DOCTOR_THREADS"
