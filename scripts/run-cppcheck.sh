#!/usr/bin/env bash
set -euo pipefail

exec cppcheck \
    --std=c11 \
    --std=c++17 \
    --suppress=missingIncludeSystem \
    --enable=warning \
    --error-exitcode=1 \
    -DNPY_INTP_FMT='"ld"' \
    "$@"
