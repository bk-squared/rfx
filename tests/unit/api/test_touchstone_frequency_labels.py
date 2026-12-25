"""Every frequency label that enters a Touchstone file comes back as its own label."""
import numpy as np
import pytest

from rfx import read_touchstone, write_touchstone

SWEEPS = {
    "adjacent float32": np.nextafter(np.float32(2.1e9), np.float32(np.inf)) * np.ones(1, np.float32),
    "float32, 128 Hz apart": (2_100_000_000 + 128 * np.arange(64)).astype(np.float32),
    "float64, 1 Hz apart": 10.3e9 + np.arange(31.0),
    "float64, 0.01 Hz apart": 1e6 + 0.01 * np.arange(31.0),
}
SWEEPS["adjacent float32"] = np.array([2.1e9, SWEEPS["adjacent float32"][0]], dtype=np.float32)


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("unit", ["Hz", "kHz", "MHz", "GHz"])
@pytest.mark.parametrize("ports", [1, 3])
@pytest.mark.parametrize("name", list(SWEEPS))
def test_close_labels_stay_distinct(tmp_path, name, ports, unit, version):
    freqs = SWEEPS[name]
    s = np.exp(-2j * np.pi * np.arange(freqs.size) / 7) * 0.5 * np.eye(ports)[:, :, None]
    path = tmp_path / f"sweep.s{ports}p"
    write_touchstone(path, s, freqs, freq_unit=unit, version=version)
    back, labels, _ = read_touchstone(path)
    assert (np.diff(labels) > 0).all()
    np.testing.assert_allclose(labels, freqs.astype(np.float64), rtol=5e-16)
    np.testing.assert_allclose(back, s, atol=1e-8)
