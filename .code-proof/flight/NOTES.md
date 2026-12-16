# NOTES

This file gathers design notes, decisions by the human, TODOs, and findings. Consult it whenever a new work iteration starts.

## Brief

- **Code:** jamma `31ebfe5c` (`claude/modest-hawking-ezw5ut` = master "Release 8.3.3"),
  `src/jamma/lmm/_lmm_support.c`: `get_pab_index` (:248), `pab_entry_count` (:26),
  `pab_table_bytes` (:32), `build_pab_table` (:256), `free_pab_table` (:325).
- **Target chosen by the user:** "Pab index table (C)": that the indices are in bounds and
  distinct, and that the invariant/varying split fills each array exactly. Lane: flight.
  Mode: autonomous (the user's pick, 2026-12-15). Properties stay owner-approved (D4);
  autonomy does not pin them.
- **Approved properties:** none yet (D4).
- **Claim boundary so far:** nothing proved in flight. Translation is blocked (D2) and heavy
  builds are blocked (D1). The breeze scout's evidence is a lead, not a flight result.

## Preflight and environment (step 1)

- `bash scripts/preflight.sh --lane flight src/jamma/lmm/_lmm_support.c` (2026-12-15):
  Lean 4.35.0 via elan. The toolchain archive came from the official GitHub release, because
  `release.lean-lang.org` is not reachable from this container. C: **ready**
  (oracle.toml, frontend, FEATURES.md, conformance). Network: github.com reachable.
  Disk 56 GB. Pin tools not built (WARN). **STOP: memory guard: systemd user scope
  unavailable** → D1.
- Language status: C ready (the shipped C17 slice; "ready" says nothing about this file, see
  below).
- Repository lint adaptations (jamma's pre-commit hooks run over `.code-proof/`):
  - `check.sh` is the skill's `templates/project/check.sh` with its comments removed, because
    jamma bans new code comments. The step-by-step explanation stays in that template.
  - `check.sh` finds the skill at `$CODE_PROOF_SKILL`, defaulting to
    `~/facebookresearch/code-proof/skills/code-proof`.
  - The `LeanSemantics` path in `lakefile.toml` is relative. It assumes the skill checkout sits
    next to the repository (`../facebookresearch/code-proof`), as in this session. Tracked
    files may not name a home directory. A published `git`/`rev` pin replaces this before a
    milestone.

## Reference pin (step 2) — pending D3

- Production flags (wheel): `BASE_CFLAGS` in `src/jamma/_build_support/build_models.py:31`:
  `-O3 -ftree-vectorize -fno-math-errno -fno-trapping-math -funroll-loops
  -fno-finite-math-only -Wframe-larger-than=131072 -fPIC -std=c11`. Dev builds add
  `-march=native` (`build_models.py:117`), but not for this spec. The compiler is chosen at
  build time (`find_compiler.py`) and is not recorded in the repository.
- Semantics pin: clang 21.1.0, `-std=c17 -pedantic-errors ...`
  (`semantics/Languages/C/oracle.toml`). Installed here: clang 18.1.3 and gcc 13.3.0.
- **Mode confirmation from the human: not yet** (D3). `oracle/oracle.overlay.toml` is not written.

## Survey (step 3)

Call graph (`obligations.toml`): `build_pab_table` → `get_pab_index`, `pab_entry_count`,
`free_pab_table`, `malloc` / `memset` / `free` (libc), `PyErr_Format` / `PyErr_NoMemory`
(CPython). `pab_table_bytes` → `pab_entry_count`.

Consumers (`path:line` checked at `31ebfe5c`):

| reads | where |
|---|---|
| `entries[level_offsets[p] + e]`, `e < level_counts[p]` | `_lmm_kernels_general.c:37-40, 232-234` |
| `row0[invariant_indices[c]]`, `row0[varying_indices[c]]` | `_lmm_kernels_general.c:108-110, 142-144, 206, 218`; `_lmm_accel_general.c:467-501` |
| fused columns `var_a_cols[v]`, `var_b_cols[v]` | `_lmm_accel_general.c:621` |
| `pab[logdet_diag_rows[d]*ni + logdet_diag_cols[d]]` | `_lmm_kernels_general.c:73, 260`; `_lmm_kernels_general.h:115` |
| `level[idx_xx / idx_xy / idx_yy]` | `_lmm_stats.h:93-94`; `_lmm_kernels_general.c:79, 264, 343, 363` |
| `pab_table_bytes(n_cvt)` in the memory budget | `_lmm_accel_general.c:123` |

Construct classification:

| construct | status |
|---|---|
| `int` arithmetic, `?:`, `for` loops, `static` function | translatable in the C slice |
| `size_t` arithmetic and `(size_t)` / `(int)` casts | slice has `u64`; check FEATURES.md when D2 is ruled |
| pointer to struct (`t->field`), struct with pointer fields, compound literal `(pab_entry_t){...}` | **missing** (heap pointers) |
| `malloc`, `free`, `memset` | **missing** (no heap); environment contracts `libc_malloc`, `libc_free_memset` |
| `PyErr_Format`, `PyErr_NoMemory` | environment: contract `cpython_pyerr` (failure paths only) |
| `#include <Python.h>`, `<numpy/arrayobject.h>`, `"..."` headers; function-like macro `ALLOC_FIELD`; string literals; non-ASCII comments | **rejected by the raw-text gate** |

Shared state: none. The table is built once per workspace before any worker thread reads it
(`_lmm_accel_general.c:403`, then `init_fused_general_workspace`); no concurrency premise is
needed for these properties.

## Translation gap (step 4) — D2

| construct | function / line | rejection |
|---|---|---|
| non-ASCII text (em dash in comments) | file header `:2`, `:78` | `REJECT non-ASCII source text` (first gate hit; exit 3) |
| `#include "_lmm_support.h"` → `<Python.h>`, `<numpy/arrayobject.h>` | `:9` | only `<stdbool.h> <stdlib.h> <limits.h> <stdint.h> <stddef.h>` are accepted |
| `#include <math.h> <stdio.h> <string.h>` | `:12-16` | not in the accepted list |
| string literals (`PyErr_Format(..., "n_cvt must be 1..%d, got %d", ...)`) | `:260` and others | no string literals anywhere |
| function-like macro `ALLOC_FIELD` | `:274` | only object-like `#define` |
| `malloc` / `free` / `memset`, pointer fields | `:258, 274-287, 325-336` | no heap model |
| compiler | — | pinned clang 21.1.0 not installed (18.1.3 here): the frontend exits 1 for a non-pin compiler |

Cost of option (1): days. It needs a heap and pointer model in the shared semantics (a core
change, upstream PRs per `semantics/AGENTS.md`), plus the raw-text gate extensions, CPython
environment contracts, and the clang 21.1.0 pin (~2 GB archive from GitHub releases).

## Owner rulings
<!-- none yet -->

## Properties

| id | statement (short) | stage | safety / witness |
|---|---|---|---|
| FP1 | `get_pab_index` is a lexicographically increasing bijection onto `[0, n_index)` | draft (D4) | witness at `n_cvt = 1` (breeze); companion: no overflow |
| FP2 | `build_pab_table` success path: sizes, ranges, row-0 coverage, varying classification, level bounds, log-det diagonal, no uninitialised slot | draft (D4) | witness at `n_cvt = 1` (breeze); companion: no UB on the success path |
| FP3 | failure paths return `-1`, every pointer field NULL, no leak | draft (D4) | needs a heap model (D2) |
| FP4 | `pab_table_bytes` = sum of allocated bytes | draft (D4) | native lead: equal to the sum of the `ALLOC_FIELD` byte counts for `n_cvt` 1..100 (ASan+UBSan build) |

Drafts: `.code-proof/drafts/pab-properties.md`.

## Scout (breeze) — `.code-proof/breeze/pab-index-c/`

- Encoding of `get_pab_index` plus the index part of `build_pab_table` (sequential `wp`).
  The spec freezes S1-S7, the scout's version of FP2 with coverage reading R1. Final frozen
  hash `6ba40cdb5cad0758c7a494dfcdf96d244d6e274a980e51c10c6e824c60cf021b`.
  It was re-frozen twice before any proof attempt, for a checker form rule and then the
  compile error that followed (see the ledger).
- Outcome: **inconclusive**. No theorem; the scout time-boxed. There is no `_not_ok`, so no
  step 7 candidate.
- Native evidence (a lead for FP2, not a flight result): the frozen properties and
  exactly-once row-0 coverage hold on the real table for every `n_cvt` in 1..100, under
  gcc 13.3 ASan+UBSan `-O0`, gcc and clang with `BASE_CFLAGS -O3`, and valgrind. The
  encoding matches the C on all 33 paired cases (1..30, 0, 101, -1) under each build.
  Network-isolated (`unshare -n`).

## TODO

- [blocked D1] `lake update && memguard.sh lake build` in `.code-proof/flight`.
- [blocked D2] translate `get_pab_index` first (pure `int` code: the cheapest semantics extension
  is the raw-text gate on a mechanically extracted unit), then `build_pab_table` once the heap
  exists.
- [blocked D3] write `oracle/oracle.overlay.toml`.
- [blocked D4] author `Props/` and `pinned/Pinned/Challenge.lean` from the rulings.
- [unblocked, optional] a WP proof of the scout's frozen spec (tetrahedral and triangular
  closed forms and six loop invariants; well beyond the scout's time-box).

## Findings

None. The scout produced no counterexample, and the native check found no violation on any
legal input (`REPORT.md` there).

## Suggested boundaries or refactors

- A small pure header (`pab_layout.h`) holding `get_pab_index` and the loop arithmetic, ASCII
  only and without Python.h, would let the existing C frontend translate the layout logic
  without any semantics change. It is not applied and needs the owner's request.
