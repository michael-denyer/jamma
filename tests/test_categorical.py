"""Tests for categorical covariate encoding."""

import numpy as np
import pytest

from jamma.io.covariate import encode_categorical_covariates

pytestmark = pytest.mark.tier0


class TestEncodeCategoricalBasic:
    """Tests for basic categorical encoding behavior."""

    def test_encode_basic(self) -> None:
        """Three-level categorical produces 2 dummy columns with reference dropped."""
        covariates = np.array(
            [
                [1.0, 0.5, 1.0],
                [1.0, 1.2, 2.0],
                [1.0, 0.8, 3.0],
                [1.0, 1.5, 1.0],
                [1.0, 0.3, 2.0],
            ]
        )

        result = encode_categorical_covariates(covariates, cat_columns=[3])

        assert result.shape == (5, 4)

        np.testing.assert_array_equal(result[:, 0], [1.0, 1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(result[:, 1], [0.5, 1.2, 0.8, 1.5, 0.3])
        np.testing.assert_array_equal(result[:, 2], [0.0, 1.0, 0.0, 0.0, 1.0])
        np.testing.assert_array_equal(result[:, 3], [0.0, 0.0, 1.0, 0.0, 0.0])

    def test_encode_binary(self) -> None:
        """Binary categorical produces 1 dummy column."""
        covariates = np.array(
            [
                [1.0, 0.0],
                [1.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ]
        )

        result = encode_categorical_covariates(covariates, cat_columns=[2])

        assert result.shape == (4, 2)
        np.testing.assert_array_equal(result[:, 0], [1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(result[:, 1], [0.0, 1.0, 0.0, 1.0])

    def test_encode_multiple_columns(self) -> None:
        """Encoding columns 1 and 3 expands both correctly."""
        covariates = np.array(
            [
                [1.0, 5.0, 10.0],
                [2.0, 6.0, 20.0],
                [1.0, 7.0, 30.0],
                [2.0, 8.0, 10.0],
            ]
        )

        result = encode_categorical_covariates(covariates, cat_columns=[1, 3])

        assert result.shape == (4, 4)

        np.testing.assert_array_equal(result[:, 1], [5.0, 6.0, 7.0, 8.0])

    def test_encode_preserves_nan(self) -> None:
        """NaN in categorical column propagated to all dummy columns."""
        covariates = np.array(
            [
                [1.0, 1.0],
                [1.0, 2.0],
                [1.0, np.nan],
                [1.0, 3.0],
            ]
        )

        result = encode_categorical_covariates(covariates, cat_columns=[2])

        assert result.shape == (4, 3)
        assert np.isnan(result[2, 1])
        assert np.isnan(result[2, 2])
        np.testing.assert_array_equal(result[0, 1:], [0.0, 0.0])
        np.testing.assert_array_equal(result[1, 1:], [1.0, 0.0])
        np.testing.assert_array_equal(result[3, 1:], [0.0, 1.0])

    def test_encode_single_level_warns_and_drops(self) -> None:
        """Single-level categorical with no NaN is removed entirely."""
        covariates = np.array(
            [
                [1.0, 5.0, 7.0],
                [1.0, 5.0, 7.0],
                [1.0, 5.0, 7.0],
            ]
        )

        result = encode_categorical_covariates(covariates, cat_columns=[3])

        assert result.shape == (3, 2)
        np.testing.assert_array_equal(result[:, 0], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(result[:, 1], [5.0, 5.0, 5.0])

    def test_encode_single_level_with_nan_preserves_missingness(self) -> None:
        """Single-level categorical with NaN keeps a NaN marker column.

        Regression test: previously the column was deleted entirely, removing
        the NaN signal. Pipeline valid-mask (np.all(~np.isnan(covariates), axis=1))
        would then include rows that should be excluded.
        """
        covariates = np.array(
            [
                [1.0, 1.0],
                [1.0, np.nan],
                [1.0, 1.0],
            ]
        )

        result = encode_categorical_covariates(covariates, cat_columns=[2])

        assert result.shape == (3, 2)
        assert np.isnan(result[1, 1])
        assert result[0, 1] == 0.0
        assert result[2, 1] == 0.0
        valid_mask = np.all(~np.isnan(result), axis=1)
        np.testing.assert_array_equal(valid_mask, [True, False, True])

    def test_encode_invalid_column_index_too_high(self) -> None:
        """Column index > n_cvt raises ValueError."""
        covariates = np.array([[1.0, 2.0], [1.0, 3.0]])

        with pytest.raises(ValueError, match="out of range"):
            encode_categorical_covariates(covariates, cat_columns=[3])

    def test_encode_invalid_column_index_zero(self) -> None:
        """Column index 0 raises ValueError (must be 1-indexed)."""
        covariates = np.array([[1.0, 2.0], [1.0, 3.0]])

        with pytest.raises(ValueError, match="out of range"):
            encode_categorical_covariates(covariates, cat_columns=[0])

    def test_encode_intercept_preserved(self) -> None:
        """First column (intercept) is not altered by encoding other columns."""
        covariates = np.array(
            [
                [1.0, 0.5, 1.0],
                [1.0, 1.2, 2.0],
                [1.0, 0.8, 1.0],
                [1.0, 1.5, 2.0],
            ]
        )

        result = encode_categorical_covariates(covariates, cat_columns=[3])

        np.testing.assert_array_equal(result[:, 0], [1.0, 1.0, 1.0, 1.0])

    def test_encode_two_columns_non_adjacent(self) -> None:
        """Two categorical columns at non-adjacent positions encode correctly.

        Regression test for the in-place splice rewrite (F-F11): columns
        1 and 3 in a 5-column array are not adjacent, so a bug in either
        the index bookkeeping or the output ordering would show up as a
        column permutation rather than a shape mismatch.
        """
        covariates = np.array(
            [
                [1.0, 1.0, 5.0, 10.0, 100.0],
                [1.0, 2.0, 6.0, 20.0, 200.0],
                [1.0, 3.0, 7.0, 10.0, 300.0],
                [1.0, 1.0, 8.0, 20.0, 400.0],
                [1.0, 2.0, 9.0, 10.0, 500.0],
            ]
        )

        result = encode_categorical_covariates(covariates, cat_columns=[2, 4])

        expected = np.array(
            [
                [1.0, 0.0, 0.0, 5.0, 0.0, 100.0],
                [1.0, 1.0, 0.0, 6.0, 1.0, 200.0],
                [1.0, 0.0, 1.0, 7.0, 0.0, 300.0],
                [1.0, 0.0, 0.0, 8.0, 1.0, 400.0],
                [1.0, 1.0, 0.0, 9.0, 0.0, 500.0],
            ]
        )
        np.testing.assert_array_equal(result, expected)

    def test_encode_all_columns_constant_categorical_returns_empty(self) -> None:
        """All columns categorical and constant with no NaN rows drops every column.

        Regression test: the ascending-order block-list rewrite builds
        `result` from a list of per-column blocks. When every column is
        categorical, constant, and has no NaN rows, no block is ever
        appended, and naively calling np.hstack on an empty list raises
        ValueError. The prior in-place np.delete implementation returned
        an (n_samples, 0) array for this input; the rewrite must match.
        """
        covariates = np.array([[1.0], [1.0], [1.0]])

        result = encode_categorical_covariates(covariates, cat_columns=[1])

        assert result.shape == (3, 0)
        assert result.dtype == np.float64

    def test_encode_duplicate_cat_columns_deduplicated(self) -> None:
        """Duplicate -cat indices are deduplicated, not double-encoded.

        Regression test: passing [2, 2] would encode column 2 twice,
        second pass operating on dummies from the first pass.
        """
        covariates = np.array(
            [
                [1.0, 1.0],
                [1.0, 2.0],
                [1.0, 3.0],
            ]
        )

        result_dedup = encode_categorical_covariates(covariates, cat_columns=[2, 2])
        result_single = encode_categorical_covariates(covariates, cat_columns=[2])

        np.testing.assert_array_equal(result_dedup, result_single)


@pytest.mark.tier0
@pytest.mark.parametrize("excluded_level", ["1", "2"])
def test_single_observed_category_after_masking(tmp_path, excluded_level):
    from jamma.pipeline_config import PipelineConfig
    from jamma.pipeline_samples import load_analysed_samples
    from tests.fixture_paths import SYNTHETIC

    cov = tmp_path / "cov.txt"
    cov.write_text(f"1\n1\n{excluded_level}\nNA\n")
    pheno = tmp_path / "p.txt"
    pheno.write_text("1\n2\nNA\n3\n")
    config = PipelineConfig(
        bfile=SYNTHETIC.bfile, phenotype_file=pheno, covariate_file=cov, cat_columns=[1]
    )
    samples = load_analysed_samples(config, 4)
    np.testing.assert_array_equal(samples.valid_mask, [True, True, False, False])
    assert samples.covariates is not None
    np.testing.assert_array_equal(samples.covariates[samples.valid_mask], [[1], [1]])


@pytest.mark.tier0
def test_single_level_categorical_with_nan_survives_runner_covariate_prep():
    """NaN-marker column from encode_categorical_covariates survives prep."""
    from jamma.lmm.prepare_common import AnalysedPhenotype, _build_covariate_matrix

    cov = np.array([[0.5, 1.0], [1.2, np.nan], [0.8, 1.0], [2.1, 1.0], [-0.4, 1.0]])
    encoded = encode_categorical_covariates(cov, cat_columns=[2])
    pheno = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    analysed = AnalysedPhenotype.from_inputs(pheno, encoded)
    assert analysed.n_samples == 4
    W, n_cvt = _build_covariate_matrix(analysed.covariates, analysed.n_samples)
    assert n_cvt == 2
    assert W.shape == (4, 2)


@pytest.mark.tier0
def test_read_covariate_and_weight_reject_non_finite_values(tmp_path):
    from jamma.io.covariate import read_covariate_file
    from jamma.io.weight import read_weight_file

    cov_path = tmp_path / "cov_nan.txt"
    cov_path.write_text("1.0 nan\n1.0 2.0\n")
    covariates, indicator = read_covariate_file(cov_path)
    assert np.isnan(covariates[0, 1])
    assert indicator.tolist() == [0, 1]

    cov_inf = tmp_path / "cov_inf.txt"
    cov_inf.write_text("1.0 inf\n1.0 2.0\n")
    with pytest.raises(ValueError, match="cannot parse"):
        read_covariate_file(cov_inf)

    wt_inf = tmp_path / "wt_inf.txt"
    wt_inf.write_text("1.0\ninf\n")
    with pytest.raises(ValueError, match=r"infinite|non-finite"):
        read_weight_file(wt_inf)
