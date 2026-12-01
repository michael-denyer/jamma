"""Cache provenance for custom and canonical kinship filenames."""

import os

import numpy as np
import pytest

from jamma.kinship.io import read_kinship_matrix, write_kinship_matrix

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("stem", ["study.kin", "study.cXX"])
@pytest.mark.parametrize("requested_suffix", ["", ".txt"])
def test_ambiguous_legacy_binary_names_the_explicit_input(
    tmp_path, stem, requested_suffix
):
    for name in (stem, f"{stem}.txt"):
        source = tmp_path / name
        np.savetxt(source, np.eye(2))
        os.utime(source, (1000, 1000))
    binary = tmp_path / f"{stem}.npy"
    np.save(binary, 2 * np.eye(2))
    with pytest.raises(ValueError, match="Ambiguous legacy binary"):
        read_kinship_matrix(tmp_path / f"{stem}{requested_suffix}")
    np.testing.assert_array_equal(read_kinship_matrix(binary), 2 * np.eye(2))


@pytest.mark.parametrize("stem", ["study.cXX", "study.sXX", "study.loco.cXX.chr1"])
@pytest.mark.parametrize("canonical_first", [False, True])
def test_generated_binary_does_not_shadow_named_custom_text(
    tmp_path, stem, canonical_first
):
    custom = tmp_path / stem
    canonical = tmp_path / f"{stem}.txt"
    np.savetxt(custom, 2 * np.eye(2))
    os.utime(custom, (1000, 1000))
    binary = write_kinship_matrix(np.eye(2), canonical)
    binary_bytes = binary.read_bytes()
    paths = [(custom, 2 * np.eye(2)), (canonical, np.eye(2))]
    if canonical_first:
        paths.reverse()
    for _ in range(2):
        for path, expected in paths:
            np.testing.assert_array_equal(read_kinship_matrix(path), expected)
    assert binary.read_bytes() == binary_bytes


@pytest.mark.parametrize("cache_timestamp", [1000, 2000])
@pytest.mark.parametrize("canonical_first", [False, True])
def test_colliding_gemma_cache_is_preserved_and_reads_stay_disjoint(
    tmp_path, cache_timestamp, canonical_first
):
    custom = tmp_path / "study.cXX"
    canonical = tmp_path / "study.cXX.txt"
    for path, scale, timestamp in [(custom, 1, 1000), (canonical, 2, 2000)]:
        np.savetxt(path, scale * np.eye(2))
        os.utime(path, (timestamp, timestamp))
    binary = tmp_path / "study.cXX.npy"
    np.save(binary, (cache_timestamp / 1000) * np.eye(2))
    os.utime(binary, (cache_timestamp, cache_timestamp))
    binary_bytes = binary.read_bytes()
    paths = [(custom, np.eye(2)), (canonical, 2 * np.eye(2))]
    if canonical_first:
        paths.reverse()
    for _ in range(2):
        for path, expected in paths:
            np.testing.assert_array_equal(read_kinship_matrix(path), expected)
    assert binary.read_bytes() == binary_bytes
    assert binary.stat().st_mtime_ns == cache_timestamp * 10**9


@pytest.mark.parametrize("canonical_first", [False, True])
def test_custom_and_canonical_binary_writes_stay_disjoint(tmp_path, canonical_first):
    paths = [
        (tmp_path / "study.cXX", np.eye(2)),
        (tmp_path / "study.cXX.txt", 2 * np.eye(2)),
    ]
    if canonical_first:
        paths.reverse()
    binaries = [write_kinship_matrix(matrix, path) for path, matrix in paths]
    assert binaries[0] != binaries[1]
    for path, matrix in paths:
        np.testing.assert_array_equal(read_kinship_matrix(path), matrix)


def test_new_ambiguous_binary_is_not_hidden_by_disjoint_text_caches(tmp_path):
    custom = tmp_path / "study.cXX"
    canonical = tmp_path / "study.cXX.txt"
    for path, scale in [(custom, 1), (canonical, 2)]:
        np.savetxt(path, scale * np.eye(2))
        os.utime(path, (1000, 1000))
        np.testing.assert_array_equal(read_kinship_matrix(path), scale * np.eye(2))
    binary = write_kinship_matrix(3 * np.eye(2), canonical)
    for path in (custom, canonical):
        with pytest.raises(ValueError, match="Ambiguous legacy binary") as error:
            read_kinship_matrix(path)
        assert str(binary) in str(error.value)
    np.testing.assert_array_equal(read_kinship_matrix(binary), 3 * np.eye(2))


def test_missing_canonical_text_does_not_read_a_stamped_custom_cache(tmp_path):
    custom = tmp_path / "study.cXX"
    canonical = tmp_path / "study.cXX.txt"
    binary = tmp_path / "study.cXX.npy"
    np.savetxt(custom, 2 * np.eye(2))
    os.utime(custom, (1000, 1000))
    np.save(binary, 2 * np.eye(2))
    os.utime(binary, (1000, 1000))
    with pytest.raises(ValueError, match="Ambiguous legacy binary") as error:
        read_kinship_matrix(canonical)
    assert str(binary) in str(error.value)
    np.testing.assert_array_equal(read_kinship_matrix(binary), 2 * np.eye(2))
    np.testing.assert_array_equal(read_kinship_matrix(custom), 2 * np.eye(2))
    written = write_kinship_matrix(np.eye(2), canonical)
    assert written == binary
    np.testing.assert_array_equal(read_kinship_matrix(canonical), np.eye(2))
