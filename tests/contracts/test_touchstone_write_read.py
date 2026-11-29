"""Touchstone aliases preserve port orientation and refused calls preserve files."""

import sys

import numpy as np
import pytest

from rfx.io import read_touchstone, write_touchstone


@pytest.mark.parametrize("layout", ["legacy", "column-major"])
def test_legacy_alias_preserves_single_off_diagonal(tmp_path, layout):
    """A unit S12 must not become S21 when the header names an alias."""
    original = np.zeros((3, 3, 1), dtype=complex)
    original[0, 1, 0] = 1
    path = tmp_path / "single.s3p"
    write_touchstone(path, original, np.array([1e9]), layout=layout)
    restored, freqs, z0 = read_touchstone(path)
    print(f"layout={layout} input_S12=1 output_S12={restored[0, 1, 0]} "
          f"output_S21={restored[1, 0, 0]}", file=sys.stderr)
    np.testing.assert_array_equal(restored, original)
    np.testing.assert_array_equal(freqs, [1e9])
    assert z0 == 50.0


def test_invalid_format_preserves_destination(tmp_path):
    """An invalid numeric format must be refused before truncating the file."""
    path = tmp_path / "existing.s3p"
    sentinel = b"existing network data\n"
    path.write_bytes(sentinel)
    with pytest.raises(ValueError, match="Unknown format"):
        write_touchstone(path, np.zeros((3, 3, 1), dtype=complex),
                         np.array([1e9]), fmt="invalid")
    actual = path.read_bytes()
    print(f"invalid_fmt original_bytes={len(sentinel)} remaining_bytes={len(actual)} "
          f"unchanged={actual == sentinel}", file=sys.stderr)
    assert actual == sentinel
