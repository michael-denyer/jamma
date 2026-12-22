"""Internal build + runtime-recompile helpers for JAMMA.

Ships inside the installed package (``jamma._build_support``). Consumed by:

  * ``hatch_build.py`` — PEP 517 wheel build backend. Runs before jamma
    is installed in an isolated env, so it cannot do a normal
    ``from jamma._build_support import ...`` (which would trigger
    ``src/jamma/__init__.py`` and pull in loguru/numpy/jamma.lmm, none of
    which are in the build env). Instead it loads each helper module by
    file path with ``importlib.util.spec_from_file_location`` and
    registers the helper modules on ``sys.modules`` under a distinct
    ``jamma_build_support.*`` namespace so there's no collision with the
    real ``jamma.*`` package at runtime.
  * ``src/jamma/jlinalg/_compile_jlinalg.py``,
    ``src/jamma/lmm/_compile_accel.py`` and
    ``src/jamma/io/_compile_matrix_text.py`` — manual compile entry points,
    one per extension, building with the dev flags (``dev_mode=True``). They
    import from ``jamma._build_support`` normally (jamma is installed at
    runtime).
  * ``src/jamma/_native.py`` — the only runtime recompile.
    ``auto_recompile_c_extension`` calls
    ``compile_and_link.compile_extension`` with the target's ``BuildSpec``
    and the portable wheel flags (``dev_mode=False``).

The underscore prefix marks this as internal/unstable API — third-party
code must not import from ``jamma._build_support``.
"""
