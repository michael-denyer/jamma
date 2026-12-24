# JAMMA Deployment

JAMMA is a Python CLI tool distributed as a PyPI package and a Docker image. This document
covers the two primary deployment targets — Docker and PyPI — along with the CI/CD pipeline
that builds and publishes release artifacts.

## Deployment Targets

| Target | Config file | Purpose |
|---|---|---|
| Docker (ILP64) | `Dockerfile` | Containerised large-scale GWAS with MKL ILP64 numpy pre-installed |
| PyPI | `.github/workflows/build-wheels.yml` | Standard package distribution via `pip install jamma` |

### Docker

The `Dockerfile` uses a pinned Python 3.12 Bookworm build stage and a pinned
slim-Bookworm runtime stage. The builder installs MKL-backed ILP64 NumPy and
compiles its native extensions from the current checkout; only `/usr/local`
is copied into the non-root runtime image. MKL is x86_64-only — always build
and run with `--platform linux/amd64`.

**Build:**

```bash
docker build --platform linux/amd64 -t jamma .
```

The build installs packages in strict order to preserve the ILP64 NumPy build:

1. Exact runtime and MKL packages from `docker/requirements-container.txt`,
   without dependency resolution
2. Exact `numpy` and `mkl-service` wheels from the custom ILP64 index, pinned in
   `docker/requirements-numpy-mkl.txt`
3. The build backend from `docker/requirements-build.txt`, into a separate
   directory that never reaches the runtime image
4. This checkout, built into a wheel without build isolation and installed with
   `--no-deps`, which compiles its native extensions and cannot be replaced by a
   separately published JAMMA release

ILP64 is verified at build time with an assertion on the BLAS name; the build
fails if LP64 NumPy is active. Base-image digests and every installed Python
package version are pinned so rebuilding the same revision does not silently
adopt a new runtime. Every requirements file also carries a sha256 for every pin,
and pip installs them with `--require-hashes`, so a download that does not match
its hash fails the build. pip refuses `--require-hashes` for a directory, so step
4 builds and installs with `--no-index` instead: it cannot download anything, and
it builds without isolation so the backend from step 3 is the one it uses.

**Refreshing the pins.** A pin with no refresh path accumulates unpatched CVEs, so
each kind has one:

| Pin | Refresh path |
|-----|--------------|
| The two `FROM` digests | Dependabot, `docker` ecosystem, weekly |
| Runtime pins and hashes in `docker/requirements-container.txt` | `uv run python docker/generate-requirements.py` after any `uv.lock` change |
| MKL pins in the same file | Dependabot, `pip` ecosystem on `/docker`, then copy the version and wheel hash into `MKL_PINS` in the generator; the versions must exist on the ILP64 index |
| Build backend in `docker/requirements-build.txt` | Bump `[build-system].requires` and the `docker-build` dependency group in `pyproject.toml` together, run `uv lock`, then regenerate; a test asserts the three agree |
| `numpy` and `mkl-service` in `docker/requirements-numpy-mkl.txt` | Bump `[build-system].requires` in `pyproject.toml` and `NUMPY_MKL_PINS` in the generator together, with the wheel hash from the ILP64 index, then regenerate; a test asserts the numpy versions match. `mkl-service` is pinned by the URL of one numpy-mkl release's cp312 wheel, because the index's weekly build republishes the newest version with new bytes under a new tag |

The requirements files are generated, so they are not hand-edited: the runtime half of
`requirements-container.txt` and all of `requirements-build.txt` from `uv.lock`, and the
rest from the pins declared in `docker/generate-requirements.py`.
`docker/generate-requirements.py --check` fails when any file is stale, and `tests/test_dockerfile_provenance.py` asserts the shared versions
match the lockfile, every entry has a sha256 hash, and every download is hash-checked.
`.github/workflows/docker.yml` builds the image and smoke-runs it on any change to the
Dockerfile, `docker/`, `pyproject.toml`, `uv.lock`, or the two jlinalg smoke scripts. It
fails unless jlinalg resolves `MKL-ILP64` and wires every vendor routine.

**Run:**

```bash
# Kinship matrix computation
docker run --platform linux/amd64 -v $(pwd)/data:/data jamma \
  -gk 1 -bfile /data/study -o kinship -outdir /data/output

# LMM association analysis (Wald test)
docker run --platform linux/amd64 -v $(pwd)/data:/data jamma \
  -lmm 1 -bfile /data/study -k /data/output/kinship.cXX.npy -o results -outdir /data/output
```

Mount your data directory to `/data` and use `/data/...` paths inside the container.
The container runs as a non-root `jamma` user (uid 1000); `/data` is pre-created and
owned by that user.

**Note:** Databricks-specific notebooks and a Databricks-targeted Dockerfile live in
`../jamma-databricks/` (a separate repository, not part of this repo).

### PyPI

JAMMA is published to PyPI as both platform wheels and a source distribution. See the
[Build pipeline](#build-pipeline) section for how artifacts are produced.

**Standard install (macOS, ARM Linux, small datasets on Linux/Windows):**

```bash
pip install jamma
```

**ILP64 install (Linux/Windows, >46k samples):**

The install order is critical. Installing jamma before its deps, or after numpy without
`--no-deps`, will overwrite the ILP64 numpy build with LP64 and silently break
large-scale eigendecomposition.

```bash
pip install psutil loguru threadpoolctl click progressbar2 bed-reader
pip install numpy \
  --index-url https://michael-denyer.github.io/numpy-mkl \
  --force-reinstall --upgrade
pip install jamma --no-deps
# zstd-compressed BGEN on Python < 3.14 also needs: pip install 'backports-zstd>=1.7.0'
```

## Build Pipeline

The `build-wheels.yml` workflow triggers on every GitHub Release (published event) and
on manual dispatch.

### Baseline wheels (`build_wheels` job)

Runs on `ubuntu-latest` and `macos-latest`.

| Setting | Value |
|---|---|
| Python versions | CPython 3.11, 3.12, 3.13, 3.14 |
| Linux arch | x86_64 (manylinux, not musllinux or 32-bit) |
| macOS arch | arm64 only (`MACOSX_DEPLOYMENT_TARGET=14.0`) |
| Wheel repair (Linux) | `auditwheel repair` |
| Wheel repair (macOS) | `delocate-wheel` |
| Smoke tests | `smoke_test_c_extension.py`, `smoke_test_eigen_extension.py`, `smoke_test_jlinalg.py`, `smoke_test_matrix_text.py` |
| Required BLAS backend | `OpenBLAS-ILP64` on Linux, `Accelerate-ILP64` on macOS, with DGEMM, DSYRK, DSYEVD and DSYEVR all wired |

### AVX2-optimised wheels (`build_avx2_wheels` job)

Linux x86_64 only, compiled with `-march=x86-64-v3 -mavx2`. These wheels carry the
same platform tags as baseline wheels and are **not uploaded to PyPI** — they would
conflict. Instead they are attached to the GitHub Release as additional assets. Users
who want AVX2 can download the `.whl` directly and install with:

```bash
pip install jamma-<version>-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl --force-reinstall
```

### Source distribution (`build_sdist` job)

Built with `uv build --sdist` on `ubuntu-latest`.

### PyPI upload (`upload_pypi` job)

Uploads baseline wheels (Linux + macOS) plus the sdist to PyPI using GitHub trusted
publishing (OIDC — no API tokens required). The `pypi` environment gate must approve
the deployment.

**Steps to cut a release:**

1. Bump `version` in `pyproject.toml`.
2. Run `uv lock` and stage `uv.lock` alongside `pyproject.toml`. The lock file does
   not update itself, and CI's `uv sync --locked` step fails on a stale one.
3. Update `CHANGELOG.md`, moving Unreleased items into a new version section, set
   `version` and `date-released` in `CITATION.cff` to the new release, and set
   `version` in `docs/biotools.json`. `tests/test_release_metadata.py` fails while
   either file names another version.
4. Commit on a branch and merge it through a pull request (the `master` ruleset
   rejects direct pushes), then wait for `ci.yml` and `test-macos.yml` to pass on
   the merge commit. `build-wheels.yml` publishes nothing without both:

   ```bash
   git fetch origin && gh run list --event push --commit "$(git rev-parse origin/master)"
   ```

   If GitHub cancelled the macOS job because no runner was free, run
   `gh run rerun <run-id> --failed`.

5. Create a GitHub release from `master`:

   ```bash
   gh release create v<X.Y.Z> --title "v<X.Y.Z>" --notes "..."
   ```

   Do not pass `dist/*`. `build-wheels.yml` builds the artifacts itself across
   platforms on the `release: published` event.

6. The `build-wheels.yml` workflow fires automatically on that event and
   uploads to PyPI. `publish.yml` is TestPyPI-only, on `workflow_dispatch`.

7. After the PyPI upload, `build-wheels.yml` calls `biotools.yml`, which sends
   `docs/biotools.json` to [bio.tools](https://bio.tools/jamma) with
   `scripts/update_biotools.py`. The script needs the `BIOTOOLS_TOKEN` repository
   secret. To update the entry between releases, run
   `gh workflow run biotools.yml`; it builds and publishes no wheels.

## Environment Setup

JAMMA has no required environment variables. Optional variables that affect runtime
behaviour are documented in [CONFIGURATION.md](CONFIGURATION.md#environment-variables).

For production Docker runs, the variables most likely to need tuning are:

| Variable | Recommendation |
|---|---|
| `JAMMA_BLAS_THREADS` | Set to the number of physical cores available to the container |
| `JAMMA_LOCO_WORKERS` | Increase only if RAM budget allows (each worker holds a full K_loco matrix) |
| `OMP_NUM_THREADS` | Match to container CPU limit to avoid oversubscription |

## Rollback Procedure

**PyPI:** PyPI does not support deleting or replacing a published version. To roll back:

1. Yank the bad version via the PyPI web UI (project settings > releases > yank).
2. Publish a patch release with the fix as `v<X.Y.Z+1>`.

**Docker:** JAMMA publishes no image registry, and the image is built from a checkout.
Roll back by rebuilding from the previous git tag:

```bash
git checkout v<previous-tag>
docker build --platform linux/amd64 -t jamma:<previous-tag> .
docker run --platform linux/amd64 jamma:<previous-tag> ...
```

Both `FROM` lines are digest-pinned, so rebuilding an older tag reproduces that tag's
base images rather than today's.

## Monitoring

No monitoring libraries (`@sentry/*`, `dd-trace`, `newrelic`, `@opentelemetry/*`) are
included as dependencies. JAMMA logs to stderr via `loguru`. For production deployments,
capture stderr and route it to your preferred log aggregation platform.
