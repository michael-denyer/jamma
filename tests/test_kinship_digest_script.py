"""Behaviour tests for ``scripts/kinship_digest.py``."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.fixture_paths import SYNTHETIC
from tests.support import require_fixture

pytestmark = pytest.mark.tier1

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "kinship_digest.py"


@pytest.fixture
def digest_module(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT_PATH.parent))
    spec = importlib.util.spec_from_file_location("kinship_digest", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["kinship_digest"] = module
    monkeypatch.setenv("MKL_CBWR", "COMPATIBLE")
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "FIXTURES", {"gemma_synthetic": SYNTHETIC.bfile})
    monkeypatch.setattr(module, "LOCO_FIXTURES", set())
    yield module
    del sys.modules["kinship_digest"]


_FRESH_PROCESS_DRIVER = """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import kinship_digest

kinship_digest.FIXTURES = {"gemma_synthetic": Path(sys.argv[2])}
kinship_digest.LOCO_FIXTURES = set()
sys.exit(kinship_digest.main(["--out", sys.argv[3]]))
"""


def _digest_in_a_fresh_process(out: Path) -> None:
    env = {key: value for key, value in os.environ.items() if key != "MKL_CBWR"}
    subprocess.run(
        [
            sys.executable,
            "-c",
            _FRESH_PROCESS_DRIVER,
            str(SCRIPT_PATH.parent),
            str(SYNTHETIC.bfile),
            str(out),
        ],
        env=env,
        check=True,
    )


def test_two_runs_in_separate_processes_agree_exactly(digest_module, tmp_path):
    """A base run and a head run are separate processes, as in kinship-digest.yml.

    Unset, MKL_CBWR lets MKL's eigensolver return different last bits for one
    matrix at different addresses, so on Intel CPUs the eigen keys of two runs
    differed (#608). The script pins it before NumPy loads MKL.
    """
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)

    out_a = tmp_path / "a.json"
    out_b = tmp_path / "b.json"
    _digest_in_a_fresh_process(out_a)
    _digest_in_a_fresh_process(out_b)

    assert json.loads(out_a.read_text())["header"]["mkl_cbwr"] == "COMPATIBLE"
    assert digest_module.main(["--diff", str(out_a), str(out_b)]) == 0


def test_diff_of_a_file_against_itself_reports_zero_and_exits_zero(
    digest_module, capsys, tmp_path
):
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)

    out = tmp_path / "k.json"
    digest_module.main(["--out", str(out)])
    capsys.readouterr()

    assert digest_module.main(["--diff", str(out), str(out)]) == 0
    assert "0 keys differ" in capsys.readouterr().out


def test_a_perturbed_matrix_names_a_gemma_synthetic_key(
    digest_module, monkeypatch, capsys, tmp_path
):
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)

    baseline = tmp_path / "baseline.json"
    assert digest_module.main(["--out", str(baseline)]) == 0
    capsys.readouterr()

    real_loader = digest_module.read_plink_genotypes

    def _perturbed_loader(bfile):
        genotypes = real_loader(bfile)
        genotypes[0, 0] = (genotypes[0, 0] + 1.0) % 3.0
        return genotypes

    monkeypatch.setattr(digest_module, "read_plink_genotypes", _perturbed_loader)

    perturbed = tmp_path / "perturbed.json"
    assert digest_module.main(["--out", str(perturbed)]) == 0

    exit_code = digest_module.main(["--diff", str(baseline), str(perturbed)])
    err = capsys.readouterr().err

    assert exit_code == 1
    assert "gemma_synthetic" in err
    assert "differ" in err


@pytest.mark.parametrize(
    ("field", "other_value"),
    [("blas_backend", "SomeOtherBackend"), ("mkl_cbwr", "AUTO")],
)
def test_header_mismatch_refuses_to_compare(
    digest_module, tmp_path, field, other_value
):
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)

    out = tmp_path / "k.json"
    digest_module.main(["--out", str(out)])

    data = json.loads(out.read_text())
    data["header"][field] = other_value
    tampered = tmp_path / "k_tampered.json"
    tampered.write_text(json.dumps(data))

    assert digest_module.main(["--diff", str(out), str(tampered)]) == 2


def test_files_with_no_shared_key_refuse_to_compare(digest_module, capsys, tmp_path):
    """Renaming every key would otherwise read as zero drift."""
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"header": {}, "digests": {"base/K": "00"}}))
    head = tmp_path / "head.json"
    head.write_text(json.dumps({"header": {}, "digests": {"head/K": "00"}}))

    assert digest_module.main(["--diff", str(base), str(head)]) == 2
    assert "no shared keys" in capsys.readouterr().err


def test_every_streaming_key_has_a_small_chunk_twin(digest_module):
    """A one-chunk build updates its accumulator once, so it cannot show a
    difference in how several updates combine. The 64-SNP twin can.
    """
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)

    digests = digest_module.compute_all_digests()

    streaming = {key for key in digests if key.endswith("/streaming")}
    assert len(streaming) == 8
    assert {f"{key}-chunk64" for key in streaming} <= set(digests)


@pytest.mark.parametrize("lost", ["cXX", "eigenD", "eigenU"])
def test_a_gk_eigen_run_that_writes_no_matrix_file_stops_the_digest(
    digest_module, monkeypatch, lost
):
    """``--diff`` skips a key that one side lacks, so the loss must stop here."""
    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)
    compute = digest_module.compute_kinship

    def without_one_file(config, mode):
        compute(config, mode)
        (path,) = config.output_dir.glob(f"*{lost}*.npy")
        path.unlink()

    monkeypatch.setattr(digest_module, "compute_kinship", without_one_file)

    wrote = sorted({"cXX", "eigenD", "eigenU"} - {lost})
    with pytest.raises(RuntimeError, match=re.escape(f"wrote {wrote}")):
        digest_module.compute_all_digests()


def test_digest_array_shape_prefix_prevents_reshape_collision(digest_module):
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    b = np.arange(6, dtype=np.float64).reshape(3, 2)
    assert digest_module.digest_array(a) != digest_module.digest_array(b)
