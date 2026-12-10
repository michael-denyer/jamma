#!/bin/bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GEMMA_IMAGE="${GEMMA_IMAGE:-gemma}"
GEMMA_BIN="${GEMMA:-}"
OUT_ROOT="$PROJECT_ROOT"
ONLY="*"
DRY_RUN=false
LIST_ONLY=false

while [ $# -gt 0 ]; do
    case "$1" in
        --list) LIST_ONLY=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        --only) ONLY="$2"; shift 2 ;;
        --gemma-path) GEMMA_BIN="$2"; shift 2 ;;
        --outroot) OUT_ROOT="$(cd "$2" && pwd)"; shift 2 ;;
        -h|--help) sed -n '2,43p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

CELLS="$(uv run --project "$PROJECT_ROOT" python3 "$PROJECT_ROOT/scripts/_gemma_fixture_cells.py" "$PROJECT_ROOT/tests/fixtures/MANIFEST.toml")"

for CHR in 1 2 3; do
    CELLS+=$'\n'"gemma_loco_chr${CHR}|tests/fixtures/gemma_loco|gemma_loco_chr${CHR}|.|-bfile %ROOT%/tests/fixtures/gemma_loco/test -k %ROOT%/tests/fixtures/gemma_loco/loco_chr${CHR}_kinship.cXX.txt -snps %ROOT%/tests/fixtures/gemma_loco/chr${CHR}_snps.txt -lmm 1 -o gemma_loco_chr${CHR} -outdir %OUTDIR%"
done

selected_rows() {
    local name rest
    while IFS='|' read -r name rest; do
        [ -n "$name" ] || continue
        # shellcheck disable=SC2254  # ONLY is a glob pattern by design
        case "$name" in
            $ONLY) printf '%s|%s\n' "$name" "$rest" ;;
        esac
    done <<< "$CELLS"
}

if [ "$LIST_ONLY" = true ]; then
    printf '%-26s %-32s %s\n' NAME OUTDIR ARGS
    while IFS='|' read -r name outdir _prefix _workdir args; do
        printf '%-26s %-32s %s\n' "$name" "$outdir" "$args"
    done < <(selected_rows)
    exit 0
fi

if [ -z "$GEMMA_BIN" ] && command -v gemma &> /dev/null; then
    GEMMA_BIN="$(command -v gemma)"
fi

case "$GEMMA_BIN" in
    /*) ;;
    */*)
        GEMMA_DIR="$(cd "$(dirname "$GEMMA_BIN")" && pwd)"
        GEMMA_BIN="$GEMMA_DIR/$(basename "$GEMMA_BIN")"
        ;;
esac

if [ -n "$GEMMA_BIN" ]; then
    RUNNER="local"
    DATA_PREFIX=""
elif command -v docker &> /dev/null && docker image inspect "$GEMMA_IMAGE" &> /dev/null; then
    RUNNER="docker"
    DATA_PREFIX="/data/"
elif [ "$DRY_RUN" = true ]; then
    RUNNER="local"
    GEMMA_BIN="gemma"
    DATA_PREFIX=""
else
    echo "Error: no GEMMA available." >&2
    echo "" >&2
    echo "Provide one of:" >&2
    echo "  a local binary   : --gemma-path /path/to/gemma, GEMMA=/path/to/gemma," >&2
    echo "                     or 'gemma' on PATH (GEMMA 0.98.5)" >&2
    echo "  a docker image   : docker pull quay.io/biocontainers/gemma:0.98.5--ha36d3ea_0" >&2
    echo "                     docker tag quay.io/biocontainers/gemma:0.98.5--ha36d3ea_0 $GEMMA_IMAGE" >&2
    echo "" >&2
    echo "Source: https://github.com/genetics-statistics/GEMMA" >&2
    exit 1
fi

run_gemma() {
    local workdir="$1"
    shift
    if [ "$RUNNER" = "docker" ]; then
        docker run --rm --platform linux/amd64 -v "$OUT_ROOT:/data" -w "/data/$workdir" "$GEMMA_IMAGE" gemma "$@"
    else
        cd "$OUT_ROOT/$workdir"
        exec -a gemma "$GEMMA_BIN" "$@"
    fi
}

loco_selected() {
    selected_rows | grep '^gemma_loco_chr' > /dev/null
}

if loco_selected; then
    LOCO_DIR="$OUT_ROOT/tests/fixtures/gemma_loco"
    if [ "$DRY_RUN" = true ]; then
        echo "+ uv run python scripts/generate_loco_synthetic.py --loco-kinship" \
            "$LOCO_DIR/test $LOCO_DIR"
    else
        echo "=== LOCO kinship (JAMMA, subtraction formula) ==="
        (cd "$PROJECT_ROOT" && uv run python scripts/generate_loco_synthetic.py \
            --loco-kinship "$LOCO_DIR/test" "$LOCO_DIR")
    fi
fi

while IFS='|' read -r name outdir prefix workdir args; do
    echo ""
    echo "=== $name -> $outdir/$prefix ==="

    abs_outdir="$OUT_ROOT/$outdir"
    abs_workdir="$OUT_ROOT/$workdir"
    mkdir -p "$abs_outdir"

    expanded="${args//%ROOT%\//$DATA_PREFIX}"
    expanded="${expanded//%OUTDIR%/$DATA_PREFIX$outdir}"
    read -r -a cell_args <<< "$expanded"

    if [ "$DRY_RUN" = true ]; then
        if [ "$RUNNER" = "docker" ]; then
            echo "+ docker run --rm --platform linux/amd64 -v $OUT_ROOT:/data -w /data/$workdir $GEMMA_IMAGE gemma ${cell_args[*]}"
        else
            echo "+ (cd $abs_workdir && exec -a gemma $GEMMA_BIN ${cell_args[*]})"
        fi
        continue
    fi

    (run_gemma "$workdir" "${cell_args[@]}")

    if [ -f "$abs_workdir/output/$prefix.assoc.txt" ]; then
        mv "$abs_workdir/output/$prefix.assoc.txt" "$abs_outdir/"
        mv "$abs_workdir/output/$prefix.log.txt" "$abs_outdir/"
        rmdir "$abs_workdir/output" 2> /dev/null || true
    fi
done < <(selected_rows)

if [ "$DRY_RUN" = true ]; then
    exit 0
fi

if loco_selected; then
    rm -f "$OUT_ROOT/tests/fixtures/gemma_loco/loco_chr"*.cXX.txt
    rm -f "$OUT_ROOT/tests/fixtures/gemma_loco/chr"*"_snps.txt"
    echo ""
    echo "Removed LOCO kinship and SNP-list intermediates."
fi

echo ""
echo "Done. Refresh the fixture manifest before committing:"
echo "  uv run python scripts/check_fixture_manifest.py --write"
