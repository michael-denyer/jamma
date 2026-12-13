#!/usr/bin/env bash
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "usage: $0 <output-file>" >&2
    exit 2
fi
out=$1

JAMMA_FINGERPRINT_OUT="$out" uv run python -m pytest \
    tests/lmm_accel/ \
    -n0 \
    --randomly-seed=1234 \
    --hypothesis-seed=1234 \
    -p scripts.lmm_accel_fingerprint

if [ ! -s "$out" ]; then
    echo "ERROR: no fingerprint records written to $out" >&2
    exit 1
fi

echo "fingerprint: $(wc -l < "$out" | tr -d ' ') records -> $out"
