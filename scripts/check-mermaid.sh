#!/usr/bin/env bash

set -eu

MAID_VERSION="0.0.29"
EXCLUDE=".venv/**,.planning/**,.beads/**,.claude/**,.code-review-graph/**,node_modules/**,dist/**,build/**,target/**,LICENSE.md,CLAUDE.md,AGENTS.md"

if [ "$#" -eq 0 ]; then
    TARGETS=(".")
else
    TARGETS=("$@")
fi

TMP_JSON=$(mktemp)
trap 'rm -f "${TMP_JSON}"' EXIT

npx --yes "@probelabs/maid@${MAID_VERSION}" \
    --format json \
    --exclude "${EXCLUDE}" \
    "${TARGETS[@]}" \
    >"${TMP_JSON}" || true

python3 - "${TMP_JSON}" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    data = json.load(f)
files = data.get("files", [])
n_err = sum(f.get("errorCount", 0) for f in files)
n_warn = sum(f.get("warningCount", 0) for f in files)

print(f"maid: {n_err} error(s), {n_warn} warning(s)")

if n_err:
    for f in files:
        for err in f.get("errors", []):
            line = err.get("line", "?")
            code = err.get("code", "")
            msg = err.get("message", "").split("\n")[0]
            path = f["file"]
            print(f"  E {path}:{line} {code} {msg}")
    sys.exit(1)

if n_warn:
    # Advisory only — don't fail the hook. Show them at info level so
    # maintainers see the drift without getting blocked.
    for f in files:
        for w in f.get("warnings", []):
            line = w.get("line", "?")
            code = w.get("code", "")
            msg = w.get("message", "").split("\n")[0]
            path = f["file"]
            print(f"  W {path}:{line} {code} {msg}", file=sys.stderr)
PY
