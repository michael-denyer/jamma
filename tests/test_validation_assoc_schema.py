"""Comparison distinguishes schema absence from numeric values."""

from dataclasses import replace

import pytest

from jamma.lmm.schema import MODE_SPECS
from jamma.validation.compare import compare_assoc_results
from tests.assoc_test_helpers import make_assoc

_HEADER = {spec.test_type: spec.header for spec in MODE_SPECS.values()}

pytestmark = pytest.mark.tier0


def test_zero_likelihood_is_compared():
    expected = make_assoc(logl_H1=0.0)
    actual = replace(expected, logl_H1=100.0)
    result = compare_assoc_results([actual], [expected])
    assert not result.passed
    assert not result["logl_H1"].passed


def test_inconsistent_rows_after_initial_sample_are_rejected():
    rows = [make_assoc(rs=f"rs{i}") for i in range(6)]
    rows[-1] = replace(rows[-1], p_wald=None, p_score=0.01)
    with pytest.raises(ValueError, match="schema"):
        compare_assoc_results(rows, rows)


@pytest.mark.parametrize("test_type", ["wald", "lrt", "score", "all"])
def test_empty_file_compares_as_zero_snps(tmp_path, test_type):
    from jamma.validation.compare import load_gemma_assoc

    path = tmp_path / "empty.assoc.txt"
    path.write_text(_HEADER[test_type] + "\n")
    rows = load_gemma_assoc(path)
    assert len(rows) == 0
    result = compare_assoc_results(rows, rows)
    assert result.passed
    assert result.n_snps == 0


def test_mode_mismatch_between_actual_and_reference_is_rejected():
    reference = make_assoc()
    actual = replace(reference, p_lrt=0.02, p_score=0.03, l_mle=0.6)
    with pytest.raises(ValueError, match="actual mode 4 but reference mode 1"):
        compare_assoc_results([actual], [reference])


def test_absent_likelihood_does_not_match_present_nan():
    expected = make_assoc(logl_H1=float("nan"))
    actual = replace(expected, logl_H1=None)
    assert not compare_assoc_results([actual], [expected]).passed


@pytest.mark.parametrize("actual_type", ["wald", "lrt", "score", "all"])
@pytest.mark.parametrize("expected_type", ["wald", "lrt", "score", "all"])
def test_empty_files_keep_their_modes(tmp_path, actual_type, expected_type):
    from jamma.validation.compare import load_gemma_assoc

    actual_path, expected_path = tmp_path / "actual.txt", tmp_path / "expected.txt"
    actual_path.write_text(_HEADER[actual_type] + "\n")
    expected_path.write_text(_HEADER[expected_type] + "\n")
    actual, expected = load_gemma_assoc(actual_path), load_gemma_assoc(expected_path)
    if actual_type == expected_type:
        assert compare_assoc_results(actual, expected).passed
    else:
        with pytest.raises(ValueError, match="Association schemas differ"):
            compare_assoc_results(actual, expected)


@pytest.mark.parametrize(
    "row",
    [
        make_assoc(),
        make_assoc(
            beta=float("nan"),
            se=float("nan"),
            p_wald=None,
            p_lrt=0.02,
            l_mle=0.8,
            l_remle=None,
        ),
        make_assoc(p_wald=None, p_score=0.05, logl_H1=None, l_remle=None),
        make_assoc(p_lrt=0.02, p_score=0.05, l_mle=0.8),
    ],
)
def test_empty_in_memory_rows_report_count_mismatch(row):
    result = compare_assoc_results([], [row])
    assert not result.passed
    assert "SNP count mismatch" in result["n_snps"].message


def test_empty_slice_preserves_the_parsed_mode(tmp_path):
    from jamma.validation.compare import load_gemma_assoc

    path = tmp_path / "score.txt"
    path.write_text(_HEADER["score"] + "\n")
    rows = load_gemma_assoc(path)
    assert rows[:0].mode == 3


def test_dataset_rejects_rows_with_a_different_mode():
    from jamma.validation import AssocDataset

    with pytest.raises(ValueError, match="Rows carry mode 1, expected mode 3"):
        AssocDataset(3, (make_assoc(),))


@pytest.fixture
def loaded_wald_pair(tmp_path):
    from jamma.validation import load_gemma_assoc
    from tests.fakes.assoc_files import WALD_FULL_COLS, write_assoc

    path = tmp_path / "wald.txt"
    write_assoc(
        path,
        WALD_FULL_COLS,
        [
            ["1", f"rs{i}", i, 0, "A", "G", 0.2, 0.1, 0.2, -10, 0.8, 0.05]
            for i in range(2)
        ],
    )
    return load_gemma_assoc(path), load_gemma_assoc(path)


@pytest.mark.parametrize("sides", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize("row_indices", [(1,), (0, 1)])
def test_comparison_rejects_mutated_loaded_schema(loaded_wald_pair, sides, row_indices):
    for side in sides:
        for index in row_indices:
            row = loaded_wald_pair[side][index]
            row.p_wald = None
            row.l_remle = None
            row.logl_H1 = None
            row.p_score = 0.01 if side == 0 else 0.9

    with pytest.raises(ValueError, match=r"schema|Rows carry mode"):
        compare_assoc_results(*loaded_wald_pair)


def test_comparison_still_compares_mutated_numeric_values(loaded_wald_pair):
    actual, expected = loaded_wald_pair
    actual[0].p_wald = 0.9
    result = compare_assoc_results(actual, expected)
    assert not result.passed
    assert not result["p_wald"].passed


def test_lrt_rows_with_finite_beta_are_rejected():
    row = make_assoc(p_wald=None, p_lrt=0.02, l_mle=0.8, l_remle=None)
    with pytest.raises(ValueError, match="Mode 2 rows carry beta or se"):
        compare_assoc_results([row], [row])


def _write_assoc(path, header, rs_ids):

    cols = _HEADER[header].split("\t")
    values = {"chr": "1", "ps": "1", "n_miss": "0", "allele1": "A", "allele0": "G"}
    lines = ["\t".join(cols)]
    lines += [
        "\t".join(values.get(c, rs if c == "rs" else "0.5") for c in cols)
        for rs in rs_ids
    ]
    path.write_text("\n".join(lines) + "\n")
    return cols


def test_loader_rejects_a_header_for_another_mode(tmp_path):
    from jamma.validation.compare import load_gemma_assoc

    path = tmp_path / "wald.assoc.txt"
    _write_assoc(path, "wald", ["rs1"])
    assert load_gemma_assoc(path, mode=1).mode == 1
    with pytest.raises(ValueError, match="Expected a mode 4 header, got mode 1"):
        load_gemma_assoc(path, mode=4)


def test_loader_requires_logl_only_when_asked(tmp_path):
    from jamma.validation.compare import load_gemma_assoc

    path = tmp_path / "all.assoc.txt"
    cols = _write_assoc(path, "all", ["rs1"])
    keep = [i for i, c in enumerate(cols) if c != "logl_H1"]
    lines = path.read_text().splitlines()
    path.write_text(
        "\n".join("\t".join(line.split("\t")[i] for i in keep) for line in lines) + "\n"
    )
    assert load_gemma_assoc(path, mode=4)[0].logl_H1 is None
    with pytest.raises(ValueError, match="Mode 4 header omits logl_H1"):
        load_gemma_assoc(path, mode=4, require_logl=True)


def test_loader_rejects_duplicate_snp_ids(tmp_path):
    from jamma.validation.compare import load_gemma_assoc

    path = tmp_path / "dup.assoc.txt"
    _write_assoc(path, "wald", ["rs1", "rs1"])
    with pytest.raises(ValueError, match="Duplicate SNP IDs"):
        load_gemma_assoc(path)


@pytest.mark.parametrize(
    "field,value", [("l_mle", 9.0), ("l_remle", None), ("logl_H1", None)]
)
@pytest.mark.parametrize("both", [False, True])
def test_full_layout_validated_even_when_p_columns_match(
    loaded_wald_pair, field, value, both
):
    actual, expected = loaded_wald_pair
    for row in expected:
        row.l_remle = float("nan")
    for dataset in [actual, expected] if both else [actual]:
        for row in dataset:
            setattr(row, field, value)
    with pytest.raises(ValueError, match="schema"):
        compare_assoc_results(actual, expected)


def test_ordered_reader_retains_repeated_labels(tmp_path):
    from jamma.validation import load_assoc

    path = tmp_path / "repeated.assoc.txt"
    _write_assoc(path, "wald", ["dup", "rs2", "dup"])
    path.write_text(path.read_text().replace("dup\t1", "dup\t2", 1))
    rows = load_assoc(path)
    assert [(r.rs, r.ps) for r in rows] == [("dup", 2), ("rs2", 1), ("dup", 1)]
    assert rows.mode == 1


@pytest.mark.parametrize("field", ["beta", "se"])
def test_required_effect_cannot_be_absent_on_both_sides(loaded_wald_pair, field):
    for data in loaded_wald_pair:
        for row in data:
            setattr(row, field, None)
    with pytest.raises(ValueError, match="schema"):
        compare_assoc_results(*loaded_wald_pair)
