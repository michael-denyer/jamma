# Development Guide

This guide covers local setup, build commands, code style, and the PR process for contributing to JAMMA.

## Local Setup

**Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/), [prek](https://prek.j178.dev), a C compiler (gcc or clang), and a C++17 compiler with floating-point `std::to_chars` support for the text formatter, such as GCC 11+ or Apple Clang on macOS 14+.

```bash
git clone https://github.com/michael-denyer/jamma.git
cd jamma
uv sync
prek install
```

`uv sync` installs all runtime and dev dependencies (including scipy, which is dev-only). `prek install` sets up the hooks listed in `.pre-commit-config.yaml`: ruff lint and format, ty, clang-format, cppcheck, markdownlint, `maid` (mermaid syntax), lychee, typos, actionlint, zizmor, shellcheck, vulture, refurb, and the JAMMA-specific gates, `check_doc_anchors.py` among them. Two more run at pre-push, because prek only inspects staged files and would miss them. Those are a repo-wide `ruff format --check` and the C-extension freshness check.

`check_doc_anchors.py` verifies that every `path#Lnnn` link in the docs still lands on the symbol it names, which neither lychee nor markdownlint can do because the *file* resolves and only the line is wrong. Read its guarantee narrowly: for CODEMAP's tables it has to guess which symbol a row means, so a green run says no anchor is provably wrong rather than every anchor is provably right. The module docstring has the details under "What a passing run does not prove". The same script checks the code citations in the formal models, whose form is in [Citing code](TESTING.md#45-citing-code).

### Compile C Extensions

Build or refresh the native extensions before running tests:

```bash
uv run python -m jamma.lmm._compile_accel
uv run python -m jamma.jlinalg._compile_jlinalg
uv run python -m jamma.io._compile_matrix_text
```

JAMMA falls back to pure Python if extensions are absent, but compiled extensions are required for meaningful test coverage and performance.

The text formatter uses `CXX` for compiler selection and `CXXFLAGS` for wheel build flags. It needs no OpenMP runtime or NumPy C API. On failure, the existing process writer remains available for `%.10g` output, and custom formats always use the Python paths. `python scripts/smoke_test_matrix_text.py` checks installed native formatting against 603,803 adversarial values.

**Important:** Native build policy is centralised in `src/jamma/_build_support/build_models.py`; toolchain execution lives in `build_execution.py`; and `compile_and_link.py` composes both behind `run_build` / `compile_extension`. `hatch_build.py` (wheel builds) calls `run_build` directly; `_compile_jlinalg.py`, `_compile_accel.py`, and `_compile_matrix_text.py` (manual dev-mode compiles) are thin shims that bind `compile_extension` to their `BuildSpec` and, in their `__main__` block, prove the freshly compiled `.so` imports in a fresh subprocess rather than in-process. Add new sources or flags to `build_models.py`, not the entry points. LAPACK sources inside `jlinalg/src/` are compiled with strict IEEE 754 flags (`-O2 -fno-fast-math`); a pre-commit hook (`scripts/check_compile_flag_literals.py`) rejects bare flag literals (`-O3`, `-fno-fast-math`, etc.) outside `_build_support/`.

After modifying C source, recompile in place:

```bash
uv run python -c "from jamma.jlinalg._compile_jlinalg import compile_extension; compile_extension()"
```

## Build Commands

| Command | Description |
|---------|-------------|
| `uv sync` | Install all dependencies (runtime + dev) |
| `uv run jamma` | Run the CLI |
| `uv run pytest tests/ -x` | Run the test suite (stops on first failure) |
| `uv run pytest tests/ -x -k lmm` | Run only tests matching `lmm` |
| `uv run ruff check .` | Lint all Python source |
| `uv run ruff format .` | Format all Python source |
| `uv run ty check` | Static type check (gate is zero diagnostics) |
| `prek run --all-files` | Run all pre-commit hooks across all files |
| `uv build` | Build sdist and wheel |
| `uv run python -m jamma.lmm._compile_accel` | Compile the LMM C extension |
| `uv run python -m jamma.jlinalg._compile_jlinalg` | Compile the jlinalg BLAS extension |
| `uv run python -m jamma.io._compile_matrix_text` | Compile the C++17 text formatter |
| `uv run python scripts/bench_matrix_text.py --cli --json /tmp/text-bench.json` | Compare native and process text writing |
| `uv run python scripts/bench_all_backends.py` | End-to-end backend comparison benchmark |
| `uv run pytest tests/lmm_accel/ -v -n0 --benchmark-only -m benchmark` | Microbenchmarks (no parallelism) |

## Code Style

**Linter and formatter:** [ruff](https://docs.astral.sh/ruff/) — configured in `pyproject.toml`.

```toml
[tool.ruff]
line-length = 88
target-version = "py311"

[tool.ruff.lint]
select = [
    "E", "F", "I", "UP", "B",
    "SIM", "RUF", "C4", "PIE", "PERF", "NPY", "PT", "PTH", "BLE",
]
```

This covers pyflakes (`F`), pycodestyle (`E`), isort import sorting (`I`), pyupgrade (`UP`), flake8-bugbear (`B`), flake8-simplify (`SIM`), ruff-specific checks (`RUF`), flake8-comprehensions (`C4`), flake8-pie (`PIE`), perflint (`PERF`), numpy-specific rules (`NPY`), flake8-pytest-style (`PT`), flake8-use-pathlib (`PTH`), and flake8-blind-except (`BLE`). See `pyproject.toml` for the per-rule `ignore` list.

Pre-commit hooks run ruff on staged files automatically. A pre-push hook runs `ruff format --check .` across all files to catch drift in unstaged files. To fix locally before pushing:

```bash
uv run ruff check .        # Lint (shows violations)
uv run ruff format .       # Format in place
uv run ty check            # Static types (must be zero diagnostics)
prek run --all-files       # Every hook, over every file
```

**Type checking:** [ty](https://docs.astral.sh/ty/) is pinned exactly in `pyproject.toml`, because the gate is "zero diagnostics" and a minor bump that adds a check turns green into red with no code change. It type-checks `src`, `tests`, and `scripts` against Python 3.11, the floor of `requires-python`, so 3.12-only syntax is caught. There is no baseline file. Group work by root cause rather than by file, since one loose declaration scatters errors across every caller. Suppress with `# ty: ignore[rule]`: ty does not read a mypy-style code such as `# type: ignore[arg-type]`, and an unused `ty: ignore` fails the run.

**C code style:** prek runs clang-format (v19.1.7) over `.c` files under `src/jamma/jlinalg/src/`, and cppcheck over both C trees, `src/jamma/jlinalg/src/` and `src/jamma/lmm/`.

**Code comments are banned.** A function's purpose and contract go in its docstring, and in C and C++ in a `/** ... */` doc comment, which the ban treats as a docstring when it starts in column 0 directly above a file-scope declaration. A lasting design decision goes in a tracked doc, and numerical and GEMMA-parity decisions go in `docs/GEMMA_DIVERGENCES.md` or `docs/GEMMA_EQUIVALENCE.md`. A known shortcut goes in a GitHub issue. A test's intent goes in its name, docstring and assertion messages. The `check-no-comments` pre-commit hook (`scripts/check_no_comments.py`) checks every comment line in tracked Python, C, C++ and shell files against `scripts/comment_baseline.json`, a multiset of hashes of the comment lines still allowed. The baseline is keyed by a line's text, not its file, so a rename needs no change. The hook fails on any comment line whose text is not in the baseline, which covers both a new comment and a reworded one. It also fails when you delete comments, until you commit the lower baseline:

```bash
python3 scripts/check_no_comments.py --update-baseline
```

`--update-baseline` only ever removes entries. Comments that a tool reads are exempt: `# type: ignore`, `# noqa`, `# pragma:`, `# ty:`, `# fmt:`, `# ruff:`, shebangs, `shellcheck` directives, and the lint markers `allow-compile-flag-literal`, `allow-home-path`, `allow-patch`, `allow-quiet` and `# justified:`. A marker's reason may continue on up to three comment lines directly below it. `--extract OUT` writes every remaining comment block, with its context, as JSON lines, and `--delete IDS` removes blocks by id.

**Conventions:**

- Docstrings: Google style, required on all public functions
- Type hints: Required on all public function signatures
- Line length: 88 characters
- Imports: sorted by ruff (isort rules, `I` ruleset)

## Branch Conventions

Branch from `master`. Use the following prefixes:

| Prefix | Use case |
|--------|----------|
| `feat/` | New features |
| `fix/` | Bug fixes |
| `perf/` | Performance improvements |
| `refactor/` | Refactoring without behaviour change |

Commit messages follow conventional commits:

```text
feat: add multi-pass LOCO kinship batching
fix: streaming runner chunk boundary handling
perf: skip impute_and_center when no target chromosomes in chunk
refactor: extract _yield_loco_matrices helper
```

## PR Process

1. Ensure all tests pass and hooks are clean:

   ```bash
   uv run pytest tests/ -x
   prek run --all-files
   ```

2. Open a pull request against `master`.

3. PR description must include:
   - **Summary**: What changed and why
   - **Test plan**: How to verify the changes

4. CI runs the following checks automatically (`.github/workflows/ci.yml`):
   - **lint** job: `uv sync --locked`, `ruff check --no-fix`, `ruff format --check`, `uv run ty check`, then `prek run --all-files` on Python 3.12 (Ubuntu)
   - **test** job: pytest on Linux (3.11, 3.12, 3.13, 3.14) and on Linux with MKL ILP64 numpy
   - **package-smoke** job: checks build inputs in the sdist and wheel, then installs the wheel in a clean venv. The install checks the local wheel’s SHA-256 and verifies runtime dependencies against hashes from `uv.lock`. It compares the native extensions with the wheel before import, checks that the loaded modules came from that installation, and tests runtime recompilation on a disposable copy.
   - **coverage** job: slipcover over the suite with `-n 3 -m "not tier2 and not slow and not benchmark"`, with whole-package and per-subsystem floors from `scripts/check_subsystem_coverage.py`
   - **link-check** job: lychee in `--offline` mode over every `.md`

5. Other workflows catch what a local run never exercises. Only `fingerprint.yml`, `codeql.yml`, `security.yml`, and `zizmor.yml` among them run on a PR:

   | Workflow | What it catches |
   |----------|-----------------|
   | `test-slow.yml` | `tier2 or slow`, which the default `addopts` filter skips (push to master) |
   | `test-macos.yml` | The default test suite on ARM macOS (3.12) with Accelerate, on push to master and weekly. Test a branch with `gh workflow run test-macos.yml --ref <branch>` |
   | `fingerprint.yml` | Bit-level drift in the C accelerator, on any PR touching `_lmm_*.c`, `_lmm_*.h`, or `_build_support/` |
   | `sanitizers.yml` | ASAN and UBSAN over the C extensions, weekly |
   | `flaky-detect.yml` | Repeated runs under ten random seeds, to surface flaky tests and new property-test inputs |
   | `codeql.yml`, `security.yml` | Static analysis and dependency scanning |
   | `zizmor.yml` | Security and correctness problems in the workflows, with zizmor and arbitre. Run arbitre locally with `uv run --isolated --only-group workflow-lint arbitre`, and add `--online` for the checks that ask GitHub. When the ruleset on master changes, update `required-checks` in `.github/arbitre.yaml` |
   | `link-check-external.yml` | Online link check, weekly; opens an issue instead of blocking merge |

## Benchmarks

After any change that could affect performance (runner logic, chunk sizing, BLAS threading, C extension, likelihood computation), run the full backend comparison benchmark **without parallelism** to avoid timing contamination:

```bash
uv run python scripts/bench_all_backends.py
```

Use `--runs N` for best-of-N timing and `--gemma-path` to specify a custom GEMMA binary (auto-detects `~/.local/bin/gemma`). Update the README performance table if numbers change significantly.

For per-stage microbenchmarks, always use `-n0` to disable pytest-xdist:

```bash
uv run pytest tests/lmm_accel/ -v -n0 --benchmark-only -m benchmark
```

To compare large-N performance changes, use the drift-aware stage benchmark.
It creates a fresh pair of workers for every ABBA/BAAB block, reverses both
run and worker-creation order, hashes each stage result, and reports kinship,
eigendecomposition, rotation, and end-to-end association timings separately.
The association stage runs `run_lmm_association_numpy` on a prebuilt
eigenbasis, so it is the one to compare for chunk-plan or pipeline changes. Start with a
small same-tree smoke run, then use dimensions that fit the target machine:

```bash
uv run python scripts/bench_large_n_stages.py \
  --a-root . --b-root . --samples 256 --snps 128 --blocks 1

uv run python scripts/bench_large_n_stages.py \
  --a-root /path/to/base --b-root /path/to/candidate \
  --samples 10000 --snps 1000 --blocks 4
```

Treat a result as inconclusive when paired block deltas change sign. The
eigendecomposition stage grows rapidly with sample count, so choose dimensions
from the memory budget rather than copying the example blindly.

Four more stages time a whole run from a kinship matrix to its eigenpairs and
results, with every twentieth phenotype missing. Compare them for a change to
how a run restricts, centres or decomposes a kinship matrix:

| Stage | Run |
|-------|-----|
| `lmm` | `-lmm 4` with `-k` |
| `loco` | `-lmm 4 -loco`, saving every kinship matrix |
| `runner` | `run_lmm_association_numpy` with `kinship=` |
| `gk-eigen` | `-gk 1 -eigen` |

A stage stops when one revision's output changes between runs. MKL's eigensolver
can change the last bits, so on MKL set `MKL_CBWR=COMPATIBLE` to compare results.

They run only when `--stages` names them, because they write their output to the
temporary directory. Each `loco` run writes three N x N matrices, 2.4 GB at
10,000 samples, and two workers can hold a set each.

```bash
uv run python scripts/bench_large_n_stages.py \
  --a-root /path/to/base --b-root /path/to/candidate \
  --samples 10000 --snps 1000 --blocks 5 --stages lmm,loco,runner,gk-eigen
```

Every stage also reports the peak memory of one run in a fresh process, once per
block and revision. `peak_traced_bytes` counts the arrays that the run allocates
but not LAPACK or C workspace, and repeats to within a few kilobytes.
`peak_rss_bytes` counts the whole process and varies more. When it equals
`inputs_rss_bytes`, the inputs set the peak and it says nothing about the run.

The eigendecomposition time estimate in `src/jamma/estimates.py` has one
power-law model per calibrated backend. To calibrate a backend, run the sweep
alone on an idle machine and copy the printed coefficient and exponent:

```bash
uv run python scripts/bench_eigendecomp_scaling.py --rounds 3
```

The default sizes run from 4,000 to 20,000 samples and take about 40 minutes
on one Apple M5 Pro core. The 20,000-sample solve needs about 13 GB.

## Publishing

PyPI publishing uses GitHub trusted publishing (no API tokens needed locally).

1. Bump `version` in `pyproject.toml`
2. Run `uv lock` and commit the updated `uv.lock`
3. Update `CHANGELOG.md` (move Unreleased items to the new version section), set `version` and `date-released` in `CITATION.cff` to the new release, and set `version` in `docs/biotools.json`. `tests/test_release_metadata.py` fails while either file names another version
4. Commit on a branch, open a PR, and merge it once CI is green; the ruleset rejects direct pushes to `master`. Wait for `ci.yml` and `test-macos.yml` to pass on the merge commit, because `build-wheels.yml` publishes nothing without both. If GitHub cancelled the macOS job because no runner was free, run `gh run rerun <run-id> --failed`
5. Create a GitHub release: `gh release create v<X.Y.Z> --title "v<X.Y.Z>" --notes "..."`
6. The `.github/workflows/build-wheels.yml` workflow builds wheels for Linux x86_64 and macOS arm64 (CPython 3.11–3.14) and uploads them to PyPI automatically on release
7. After the PyPI upload, the same workflow calls `.github/workflows/biotools.yml`, which sends `docs/biotools.json` to [bio.tools](https://bio.tools/jamma) with `scripts/update_biotools.py`. The script needs the `BIOTOOLS_TOKEN` repository secret. To update the entry between releases, run `gh workflow run biotools.yml`; it builds and publishes no wheels

AVX2-optimised wheels are also built and attached to the GitHub release as assets (not uploaded to PyPI — they share platform tags with baseline wheels and would conflict).

### The PyPI long description

`README.md` is written for GitHub: live mermaid, relative links. PyPI renders
the long description with `readme_renderer` and the `nh3` sanitizer, which has
no mermaid support and resolves relative links against
`pypi.org/project/jamma/<version>/`. The `fancy-pypi-readme` metadata hook in
`pyproject.toml` rewrites both at build time, so nothing in `README.md` needs
to be written twice.

Editing the architecture diagram means regenerating the PNG that PyPI shows in
its place:

```bash
scripts/render_readme_diagram.py
```

The `config:` frontmatter at the top of the fence carries the theme, and both
renderers read it — GitHub and mermaid-cli alike. Do not move it into a CLI
config file: mermaid's default theme is built for a light page, so without
those variables the diagram's dark fills get dark arrows and white edge-label
boxes **on GitHub too**, and a config file would fix only the PNG.

Two traps. `primaryTextColor` is what colours the edge labels — `textColor`,
`tertiaryTextColor` and `labelTextColor` all leave them dark on dark. And the
theme must be frontmatter, not the older `%%{init: ...}%%` directive, which
mermaid renders but `maid` 0.0.29 fails to parse, breaking the maid-mermaid
hook.

The `check-pypi-readme` and `readme-diagram-sync` hooks gate both — the first
renders the transformed description through the exact renderer PyPI uses and
fails on any surviving mermaid fence or relative link, the second fails when
`docs/architecture.png` is stale.
