"""Touchstone aliases preserve port orientation and refused calls preserve files."""

import sys

import numpy as np
import pytest

from rfx.io import read_touchstone, read_touchstone_full, write_touchstone


LAYOUTS = ("legacy-rfx", "legacy", "column-major", "standard", "touchstone", "row-major")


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


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("n_ports", (2, 3, 4))
@pytest.mark.parametrize("version", ("1.0", "2.0"))
def test_every_layout_round_trip(tmp_path, layout, n_ports, version):
    """Each accepted name preserves independent receiver and driven indices."""
    values = np.arange(n_ports * n_ports * 2).reshape(n_ports, n_ports, 2)
    expected = values / 16 + 1j * (values + 100) / 32
    path = tmp_path / f"network.s{n_ports}p"
    write_touchstone(path, expected, np.array([1e9, 2e9]), layout=layout, version=version)
    assert f"! rfx layout: {layout}\n" in path.read_text()
    np.testing.assert_array_equal(read_touchstone(path)[0], expected)
    data = read_touchstone_full(path)
    np.testing.assert_array_equal(data.s_params, expected)
    assert data.layout == ("legacy-rfx" if layout in LAYOUTS[:3] else "standard")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("n_ports", (2, 3, 4))
@pytest.mark.parametrize("version", ("1.0", "2.0"))
def test_historical_alias_header_without_writer(tmp_path, layout, n_ports, version):
    """Literal alias headers remain readable independently of today's writer."""
    expected = np.arange(n_ports * n_ports).reshape(n_ports, n_ports, 1) + 1j
    indices = ([(i, j) for j in range(n_ports) for i in range(n_ports)]
               if n_ports == 2 or layout in LAYOUTS[:3]
               else [(i, j) for i in range(n_ports) for j in range(n_ports)])
    tokens = ["1"]
    for i, j in indices:
        tokens.extend((str(expected[i, j, 0].real), str(expected[i, j, 0].imag)))
    metadata = (f"[Version] 2.0\n[Number of Ports] {n_ports}\n"
                "[Number of Frequencies] 1\n" if version == "2.0" else "")
    path = tmp_path / f"historical.s{n_ports}p"
    path.write_text(f"! rfx layout: {layout}\n{metadata}# GHz S RI R 50\n"
                    + ("[Network Data]\n" if version == "2.0" else "")
                    + " ".join(tokens) + "\n"
                    + ("[End]\n" if version == "2.0" else ""))
    np.testing.assert_array_equal(read_touchstone(path)[0], expected)


@pytest.mark.parametrize("markers,match", (
    (("standard", "legacy"), "Conflicting rfx layout"),
    (("column-major", "row-major"), "Conflicting rfx layout"),
    (("typo", "standard"), "Unknown rfx layout"),
))
def test_ambiguous_markers_require_explicit_order(tmp_path, markers, match):
    path = tmp_path / "ambiguous.s3p"
    header = "".join(f"! rfx layout: {marker}\n" for marker in markers)
    path.write_text(header + "# GHz S RI R 50\n1 0 0 1 0 0 0\n  0 0 0 0 0 0\n  0 0 0 0 0 0\n")
    for reader in (read_touchstone, read_touchstone_full):
        with pytest.raises(ValueError, match=match):
            reader(path)
    expected = np.zeros((3, 3, 1), dtype=complex)
    expected[0, 1, 0] = 1
    np.testing.assert_array_equal(read_touchstone(path, layout="standard")[0], expected)
    np.testing.assert_array_equal(read_touchstone_full(path, layout="standard").s_params, expected)


def test_compatible_layout_comments_preserve_alias_and_information(tmp_path):
    path = tmp_path / "compatible.s3p"
    values = np.arange(9).reshape(3, 3, 1) + 1j
    comment = "  RFX layout:  LEGACY  "
    info = "! rfx layout: standard"
    write_touchstone(path, values, np.array([1e9]), version="2.0", layout="column-major",
                     comments=[comment], information=[info])
    text = path.read_text()
    assert "! rfx layout: column-major\n" in text
    assert f"! {comment}\n" in text
    data = read_touchstone_full(path)
    assert data.layout == "legacy-rfx"
    assert data.information == (info,)
    np.testing.assert_array_equal(data.s_params, values)


@pytest.mark.parametrize("n_freqs", (0, 1))
@pytest.mark.parametrize("existing", (False, True))
@pytest.mark.parametrize("kwargs,match", (
    ({"fmt": "invalid"}, "Unknown format"),
    ({"layout": "invalid"}, "layout must"),
    ({"comments": ["rfx layout: legacy"]}, "Conflicting rfx layout"),
    ({"comments": ["note\n  !  RFX layout:  legacy "]}, "Conflicting rfx layout"),
    ({"comments": ["note\r! rfx layout: typo"]}, "Unknown rfx layout"),
    ({"two_port_order": "invalid"}, "two_port_order must"),
    ({"matrix_format": "Lower"}, "matrix_format"),
    ({"version": "3.0"}, "version must"),
    ({"freq_unit": "invalid"}, "freq_unit must"),
    ({"port_z0": [50]}, "one value per port"),
    ({"port_z0": [50, np.nan]}, "finite"),
    ({"information": ["information requires v2"]}, "information blocks require"),
))
def test_refused_arguments_never_open_destination(tmp_path, n_freqs, existing, kwargs, match):
    """Validation covers empty exports as well as populated existing files."""
    path = tmp_path / "destination.s2p"
    sentinel = b"original bytes must survive\n"
    if existing:
        path.write_bytes(sentinel)
    with pytest.raises(ValueError, match=match):
        write_touchstone(path, np.zeros((2, 2, n_freqs), dtype=complex),
                         np.full(n_freqs, 1e9), **kwargs)
    if existing:
        assert path.read_bytes() == sentinel
    else:
        assert not path.exists()


@pytest.mark.parametrize("n_ports", (1, 3, 4))
def test_layout_validation_precedes_open_for_other_port_counts(tmp_path, n_ports):
    """A layout name is checked even without a frequency block to format."""
    path = tmp_path / f"destination.s{n_ports}p"
    sentinel = b"untouched\n"
    path.write_bytes(sentinel)
    with pytest.raises(ValueError, match="layout must"):
        write_touchstone(path, np.zeros((n_ports, n_ports, 0)), np.array([]), layout="invalid")
    assert path.read_bytes() == sentinel


def test_invalid_comment_sequence_precedes_open(tmp_path):
    """A non-iterable comments argument must not truncate an existing file."""
    path = tmp_path / "comments.s2p"
    sentinel = b"untouched\n"
    path.write_bytes(sentinel)
    with pytest.raises(TypeError):
        write_touchstone(path, np.zeros((2, 2, 1)), np.array([1e9]), comments=1)
    assert path.read_bytes() == sentinel


@pytest.mark.parametrize("version,order", (
    ("1.0", "21_12"), ("1.0", "S21_S12"),
    ("2.0", "21_12"), ("2.0", "S21_S12"),
    ("2.0", "12_21"), ("2.0", "S12_S21"),
))
def test_two_port_order_round_trip(tmp_path, version, order):
    """Every supported version/order pair retains nonsymmetric port entries."""
    expected = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], complex) / 16
    expected += 1j * np.array([[[8, 7], [6, 5]], [[4, 3], [2, 1]]]) / 32
    path = tmp_path / "ordered.s2p"
    write_touchstone(path, expected, np.array([1e9, 2e9]),
                     version=version, two_port_order=order)
    np.testing.assert_array_equal(read_touchstone(path)[0], expected)


@pytest.mark.parametrize("order", ("12_21", "S12_S21"))
@pytest.mark.parametrize("n_freqs", (0, 1))
@pytest.mark.parametrize("existing", (False, True))
def test_v1_reverse_two_port_order_is_refused_before_open(tmp_path, order, n_freqs, existing):
    """V1 cannot describe reverse two-port order, even in an empty export."""
    path = tmp_path / "reverse.s2p"
    sentinel = b"existing network must survive\n"
    if existing:
        path.write_bytes(sentinel)
    with pytest.raises(ValueError, match="Touchstone 1.0 two-port order"):
        write_touchstone(path, np.zeros((2, 2, n_freqs), complex),
                         np.full(n_freqs, 1e9), version="1.0", two_port_order=order)
    if existing:
        assert path.read_bytes() == sentinel
    else:
        assert not path.exists()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("auto", ("auto", "AUTO", "AuTo"))
def test_auto_layout_is_case_insensitive(tmp_path, layout, auto):
    """Auto case variants recognize the same literal column/row alias header."""
    expected = np.arange(9, dtype=float).reshape(3, 3, 1) / 16
    path = tmp_path / "auto.s3p"
    write_touchstone(path, expected, np.array([1e9]), layout=layout)
    data = read_touchstone_full(path, layout=auto)
    np.testing.assert_array_equal(data.s_params, expected)
    assert data.layout == ("legacy-rfx" if layout in LAYOUTS[:3] else "standard")


@pytest.mark.parametrize("n_ports", (1, 2))
def test_invalid_explicit_reader_layout_lists_accepted_names(tmp_path, n_ports):
    """Explicit layout validation applies at small port counts as well."""
    path = tmp_path / f"invalid.s{n_ports}p"
    write_touchstone(path, np.zeros((n_ports, n_ports, 1)), np.array([1e9]))
    with pytest.raises(ValueError, match="layout must") as error:
        read_touchstone_full(path, layout="invalid")
    for name in (*LAYOUTS, "auto"):
        assert repr(name) in str(error.value)


@pytest.mark.parametrize("reader", [read_touchstone, read_touchstone_full])
@pytest.mark.parametrize("version_two", [False, True])
@pytest.mark.parametrize("options, token", [("THz S RI R 75", "THz"), ("Hz S RX R 75", "RX")])
def test_unknown_option_cannot_select_a_default(tmp_path, reader, version_two, options, token):
    path = tmp_path / "input.s1p"
    lines = ["[Version] 2.0"] if version_two else []
    lines.append(f"# {options}")
    if version_two:
        lines.extend(["[Number of Ports] 1", "[Number of Frequencies] 1", "[Network Data]"])
    lines.append("1 0.3 0.4")
    if version_two:
        lines.append("[End]")
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(ValueError, match=token):
        reader(path)


def test_omitted_unit_and_commented_tokens_keep_defaults(tmp_path):
    path = tmp_path / "input.s1p"
    path.write_text("# s rI R 75 ! THz RX\n1 0.3 0.4\n")
    s, freqs, z0 = read_touchstone(path)
    np.testing.assert_array_equal(freqs, [1e9])
    np.testing.assert_array_equal(s, [[[0.3 + 0.4j]]])
    assert z0 == 75
