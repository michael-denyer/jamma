# PabVerify (jamma Pab index table) — flight lane: blocked at translation (0/5 functions)

Nothing here is proved in flight. The run stopped at three of the lane's STOP points, and the
remaining work waits on your rulings in `DECISIONS.md`:

| STOP | what | decision |
|---|---|---|
| preflight | memory guard: no systemd user scope in this container, so heavy Lean builds (Mathlib) may not run uncapped | D1 |
| step 4, translation gate | `c2lhl.py` rejects `src/jamma/lmm/_lmm_support.c` (first gate: `REJECT non-ASCII source text`; gap table in `NOTES.md`); the pinned clang 21.1.0 is not installed | D2 |
| step 2, reference pin | production compiler and mode not recorded in the repository (flags: `BASE_CFLAGS`, `-O3 … -std=c11`) | D3 |
| step 5, properties | four drafts with readings; nothing is pinned without your approval | D4 |

## What did run

- **Preflight** (`--lane flight`): C language ready; Lean 4.35.0. The one STOP is above.
- **Survey** (step 3): the call graph and environment calls are in `obligations.toml`, and
  every consumer of the table, with `path:line`, is in `NOTES.md`.
- **Scout** (breeze, `.code-proof/breeze/pab-index-c/`): an encoding of `get_pab_index` and
  the index part of `build_pab_table`, a frozen spec (S1-S7), concrete encoding checks, and a
  native check of the unchanged C over **every** legal `n_cvt` (1..100). See its `REPORT.md`.
  Nothing it proved counts toward flight. It produced no candidate for step 7.
- **Drafts** (step 5, text only): `.code-proof/drafts/pab-properties.md`, FP1-FP4.

## Findings

None. The scout's native check found no violation of the drafted layout properties on any
legal input, under gcc 13.3 and clang 18.1.3 with ASan, UBSan and valgrind (details in the
scout report). A draft-spec test is a lead, not a flight finding.

## Not claimed

No property of the translation, because there is none. Nothing about failure paths (FP3),
termination, other jamma code, or production binaries built with an unrecorded compiler.

## Trust base

`TRUST.md`: every row is `unreviewed`. Pinned statements, the reference pin and the
environment contracts are not yet written.
