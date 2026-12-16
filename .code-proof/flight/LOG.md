# LOG

Add events through `scripts/log.sh . KIND TEXT`: entries look like `YYYY-MM-DD HH:MM [kind] text` and must carry the real time from the clock. The permitted kinds are exactly start, milestone, finding, divergence, checkpoint, decision, blocked, end. Cite the relevant revision, command, and outcome, and mark checks clearly as passed, failed, skipped, or pending. Describe timeouts and resource kills as incomplete checks rather than successful evidence. For status information covering scoped counts, jobs, and recent events, invoke `<skill>/scripts/status.sh .`.
2026-12-15 23:42 [start] project PabVerify created by init-project.sh
2026-12-15 23:51 [milestone] preflight --lane flight src/jamma/lmm/_lmm_support.c: C ready; 1 STOP (memory guard: no systemd user scope in this container) -> D1
2026-12-15 23:51 [blocked] heavy work (lake update/build with Mathlib, check.sh) blocked on D1; light work continues
2026-12-15 23:51 [blocked] translation gate: c2lhl.py rejects _lmm_support.c (REJECT non-ASCII source text; also Python.h/numpy includes, string literals, function-like macro, malloc/memset/free, CPython calls); pinned clang 21.1.0 absent -> D2
2026-12-15 23:51 [checkpoint] survey: obligations.toml lists get_pab_index, pab_entry_count, pab_table_bytes, free_pab_table, build_pab_table and 3 environment assumptions; consumers in NOTES.md
2026-12-16 00:41 [checkpoint] scout pab-index-c: spec frozen 6ba40cdb5cad0758c7a494dfcdf96d244d6e274a980e51c10c6e824c60cf021b (re-frozen twice before any proof: checker form rule, then decider compile fix); encoding checks pass (compile 12)
2026-12-16 00:41 [checkpoint] scout native check passed: properties hold for n_cvt 1..100 on gcc ASan+UBSan -O0, gcc/clang BASE_CFLAGS -O3, valgrind; paired encoding/native 33/0/0 per build; unshare -n
2026-12-16 00:41 [milestone] scout outcome inconclusive (no theorem, time-boxed); no step 7 candidates; drafts FP1-FP4 written -> D4
2026-12-16 00:41 [blocked] waiting on human: D1 memory guard, D2 translation gate, D3 production compiler, D4 property approval
