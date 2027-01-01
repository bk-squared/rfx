"""Three rules of the Touchstone standard: option lines, split reference lists, and noise blocks."""
import itertools

import numpy as np
import pytest

from rfx import read_touchstone, read_touchstone_full

NETWORK = "# GHz S MA R 50\n1 .2 15 2 -30 .03 15 .1 5\n3 .2 15 2 -60 .03 15 .1 5\n"


def _polar(magnitude, degrees):
    return magnitude * np.exp(1j * np.radians(degrees))


def _read_both(path):
    s, freqs, z0 = read_touchstone(path)
    full = read_touchstone_full(path)
    np.testing.assert_array_equal(full.s_params, s)
    np.testing.assert_array_equal(full.freqs, freqs)
    return s, freqs, z0


def test_the_standards_own_noise_example(tmp_path):
    """Example 19 of the Touchstone 2.1 specification."""
    path = tmp_path / "example19.s2p"
    path.write_text(
        "! 2-port network, S-parameter and noise data\n#\n! NETWORK PARAMETERS\n"
        "2 0.95 -26 3.57 157 0.04 76 0.66 -14\n22 0.60 -144 1.30 40 0.14 40 0.56 -85\n"
        "! NOISE PARAMETERS\n4 0.7 0.64 69 0.38\n18 2.7 0.46 -33 0.40\n")
    s, freqs, _ = _read_both(path)
    np.testing.assert_allclose(freqs, [2e9, 22e9])
    np.testing.assert_allclose(s[:, :, 0], [[_polar(.95, -26), _polar(.04, 76)], [_polar(3.57, 157), _polar(.66, -14)]])
    np.testing.assert_allclose(s[:, :, 1], [[_polar(.60, -144), _polar(.14, 40)], [_polar(1.30, 40), _polar(.56, -85)]])


@pytest.mark.parametrize("lines", [0, 1, 2, 8, 9, 10, 18, 27])
def test_noise_lines_never_become_s_parameters(tmp_path, lines):
    path = tmp_path / "amplifier.s2p"
    path.write_text(NETWORK + "".join(f"{.5 + .25 * i} 1.1 .2 30 .25\n" for i in range(lines)))
    s, freqs, z0 = _read_both(path)
    np.testing.assert_allclose(freqs, [1e9, 3e9])
    np.testing.assert_allclose(s[1, 0], [_polar(2, -30), _polar(2, -60)])
    assert z0 == 50.0


def test_a_matrix_wrapped_after_five_numbers_is_not_noise(tmp_path):
    path = tmp_path / "wrapped.s2p"
    path.write_text("# GHz S MA R 50\n1 .2 15 2 -30\n .03 15 .1 5\n3 .2 15 2 -60\n .03 15 .1 5\n")
    s, freqs, _ = _read_both(path)
    np.testing.assert_allclose(freqs, [1e9, 3e9])
    np.testing.assert_allclose(s[1, 0], [_polar(2, -30), _polar(2, -60)])


@pytest.mark.parametrize("text, message", [
    (NETWORK + ".5 1 .2 30 .25\n1 1 .2 30 .25\n1.5 1 .2 30\n", "noise data must be lines of five"),
    (NETWORK + ".5 1 .2 30 .25\n1 1 .2 30 .25\n.7 1 .2 30 .25\n", "noise data must be lines of five"),
    ("# GHz S MA R 50\n" + "".join(f"{i + 1} 1 .2 30 .25\n" for i in range(9)), "no S-parameters"),
    (NETWORK + "4 .2 15 2 -60\n", "not a multiple"),
])
def test_what_is_neither_network_nor_noise_is_refused(tmp_path, text, message):
    path = tmp_path / "broken.s2p"
    path.write_text(text)
    for reader in (read_touchstone, read_touchstone_full):
        with pytest.raises(ValueError, match=message):
            reader(path)


@pytest.mark.parametrize("later", ["# MHz S MA R 50", "# Hz Z DB R 1", "#", "# nonsense"])
@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_only_the_first_option_line_counts(tmp_path, version, later):
    path = tmp_path / "inductor.s1p"
    head, data = "# GHz S RI R 75\n", "1 0 .5\n"
    path.write_text(head + later + "\n" + data if version == "1.0" else
                    f"[Version] 2.0\n{head}{later}\n[Number of Ports] 1\n[Number of Frequencies] 1\n[Network Data]\n{data}[End]\n")
    s, freqs, z0 = _read_both(path)
    assert (freqs[0], z0, s[0, 0, 0]) == (1e9, 75.0, 0.5j)
    np.testing.assert_allclose(z0 * (1 + s[0, 0, 0]) / (1 - s[0, 0, 0]), 45 + 60j)


def test_an_invalid_first_option_line_is_still_refused(tmp_path):
    path = tmp_path / "invalid.s1p"
    path.write_text("# GHz Z RI R 75\n# GHz S RI R 75\n1 0 .5\n")
    with pytest.raises(ValueError, match="Only Touchstone S-parameter"):
        read_touchstone_full(path)


def _junction(path, references, ports):
    """Ports joined at one node: a common voltage, and currents that sum to zero."""
    v = 1 / np.sqrt(np.arange(1, ports + 1) * 25.0)
    s = 2 * np.outer(v, v) / (v @ v) - np.eye(ports)
    order = s.T if ports == 2 else s
    path.write_text(
        f"[Version] 2.0\n# GHz S RI R 50\n[Number of Ports] {ports}\n"
        + ("[Two-Port Data Order] 21_12\n" if ports == 2 else "")
        + f"[Number of Frequencies] 1\n[Reference] {references}\n[Network Data]\n1 "
        + " ".join(f"{x!r} 0" for x in order.ravel().tolist()) + "\n[End]\n")
    return s


@pytest.mark.parametrize("ports", [2, 3, 4])
def test_a_reference_list_may_break_anywhere(tmp_path, ports):
    path = tmp_path / f"junction.s{ports}p"
    values = [f"{25 * (k + 1)}" for k in range(ports)]
    for breaks in itertools.product(" \n", repeat=ports):
        s = _junction(path, "".join(b + x for b, x in zip(breaks, values)), ports)
        data = read_touchstone_full(path)
        np.testing.assert_array_equal(data.reference, 25.0 * np.arange(1, ports + 1))
        np.testing.assert_allclose(data.s_params[:, :, 0], s, atol=1e-15)


@pytest.mark.parametrize("references", ["50", "\n50", "50 75 100", "50\n75 100"])
def test_a_reference_list_of_the_wrong_length_is_refused(tmp_path, references):
    path = tmp_path / "junction.s2p"
    _junction(path, references, 2)
    with pytest.raises(ValueError, match="must contain 2 values"):
        read_touchstone_full(path)
