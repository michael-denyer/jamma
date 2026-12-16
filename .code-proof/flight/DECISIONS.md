# DECISIONS

Matters awaiting a decision from the human belong here. An entry left open restricts only the obligations or steps it explicitly mentions, while all remaining work continues. `scripts/status.py` extracts open entries into STATUS.md.

Create one entry for each decision and append newer ones at the bottom. The heading syntax that the parser expects is `## D<n> [open] <question>`. Switch `[open]` over to `[ruled]` only once the human has responded; then log the actual ruling in NOTES.md and add a `[decision]` event to LOG.md. Neither agent review nor a recommendation qualifies as an owner ruling.

Each entry supplies:

- **Blocks:** obligations or steps affected;
- **Why now:** the proof goal, check, or scope choice demanding an answer, backed by evidence;
- **Options:** what follows from each path, with the favoured path identified;
- **Provisional:** interim work that can be reversed, leaving human-owned properties, pins, abstraction meaning, and policy untouched; or "none: blocked";
- **Ruling:** date, the human's actual answer, and where that decision came from.

## D1 [open] Where may flight's heavy Lean work run, given no capped memory backend here?

- **Blocks:** step 2 (`lake update` + `lake build` with Mathlib/FloatLib), step 4 conformance builds, step 6 proofs, `check.sh`.
- **Why now:** `preflight.sh --lane flight` printed `STOP memory guard: systemd user scope unavailable (probe exit 1: Failed to connect to bus: No medium found)`. This is a Claude Code cloud container: no systemd user session, so `memguard.sh` refuses to run uncapped (13 GiB effective, 4 CPUs).
- **Options:** (a, recommended) run the flight lane on a Linux host with a systemd user session and delegated cgroup v2 memory/swap controls, e.g. your own workstation through Remote Control, or a self-hosted runner; (b) approve a different containment for this container, for example a process-tree memory watchdog you specify. `memguard.sh` has no such mode, so that changes the skill's policy and is your call; (c) stay with breeze (no Mathlib build) for this code.
- **Provisional:** everything that is not heavy: survey, the translation gate (D2), drafts (D4), and the breeze scout (`.code-proof/breeze/pab-index-c/`). Its single-file compiles use the small `breeze/lean` package, not Mathlib.
- **Ruling:**

## D2 [open] The C frontend rejects `_lmm_support.c`: build the semantics, use breeze, or park?

- **Blocks:** step 4 (translation) for every surveyed function, and so steps 5-7 as flight evidence.
- **Why now:** `c2lhl.py --src src/jamma/lmm/_lmm_support.c` exits 3 with `REJECT non-ASCII source text`. That is the first gate; the gap table in NOTES.md lists the rest (Python/numpy headers, string literals, a function-like macro, heap allocation, CPython calls). Separately, the pinned reference compiler (clang 21.1.0) is not installed here (clang 18.1.3 is), and the frontend refuses any other compiler.
- **Options:** (1) build the semantics for the subset this file needs (days): a heap with failing `malloc`/`free`, pointers to struct fields, `memset`, environment contracts for the `PyErr_*` calls, and either extend the raw-text gate (non-ASCII comments, string literals, `#include "..."` of project headers, function-like macros) or translate a mechanically preprocessed form; (2, recommended for this code) breeze: the scout ran it (`.code-proof/breeze/pab-index-c/REPORT.md`); (3) park.
- **Provisional:** breeze scout done; drafts written as text only (no flight falsification).
- **Ruling:**

## D3 [open] Which compiler and mode does production ship `_lmm_support.c` with?

- **Blocks:** step 2's reference pin (`oracle/oracle.overlay.toml`).
- **Why now:** the build configuration (`src/jamma/_build_support/build_models.py:31`, `BASE_CFLAGS`) gives `-O3 -ftree-vectorize -fno-math-errno -fno-trapping-math -funroll-loops -fno-finite-math-only -Wframe-larger-than=131072 -fPIC -std=c11` for the wheel. The compiler is found at build time (`find_compiler.py`), so its version and vendor (gcc on manylinux? clang on macOS?) are not in the repository. The shared semantics pins clang 21.1.0, `-std=c17 -pedantic-errors`. `c11` vs `c17` and the `-O3`/math flags are deviations to resolve. There is no `compile_commands.json` to derive from.
- **Options:** (a, recommended) name the wheel-building compiler and version per platform (CI image), and accept `c17` as equivalent for this file (no C11/C17 difference reaches it); (b) pin the exact wheel toolchain, which means a new oracle profile.
- **Provisional:** none for the pin. The breeze scout built the unchanged source with gcc 13.3 (ASan/UBSan `-O0`, BASE_CFLAGS `-O3`, valgrind `-O0`) and clang 18.1.3 (BASE_CFLAGS `-O3`) as native evidence only.
- **Ruling:**

## D4 [open] Approve, amend or reject the drafted properties FP1-FP4 (one at a time)

- **Blocks:** step 5 (`Props/`, `pinned/Pinned/Challenge.lean`) and everything downstream.
- **Why now:** drafts with readings B1.. and recommendations are in `.code-proof/drafts/pab-properties.md`. Present FP1's readings first; FP2-FP4 after its ruling.
- **Options:** per draft: approve with the recommended readings, approve with other readings, amend, or reject.
- **Provisional:** none: the statements and pins are yours to author. The breeze scout's checks and the native results are leads.
- **Ruling:**
