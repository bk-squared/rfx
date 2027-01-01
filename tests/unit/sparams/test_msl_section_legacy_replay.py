"""V/I dumps written before the mode reader replay to the same bits and name the reader they carry."""

import numpy as np
import pytest

from rfx.validation import load_port_vi_dump_npz, replay_smatrix_from_port_vi_dump


@pytest.mark.parametrize('version', [3, 4, 5])
def test_a4_legacy_replay_bit_identity(tmp_path, version):
    from tests.unit.sparams.test_msl_dump_power_replay import _write
    from rfx.measurement.msl_planes import feed_plane_factors
    path, _ = _write(tmp_path, min(version, 4))
    dump = load_port_vi_dump_npz(path)
    z = dump.port_impedances[None, :, None]
    a, b = (dump.voltages + z * dump.currents) / 2, (dump.voltages - z * dump.currents) / 2
    if version != 3:
        a, b = a / np.sqrt(z.real), b / np.sqrt(z.real)
    expected = np.stack([np.linalg.solve(a[:, :, k], b[:, :, k]).T for k in range(a.shape[-1])], axis=-1)
    if version == 5:
        offsets, beta = np.array([.003, -.002]), np.array([[121.], [147.]])
        dump.metadata.update(schema_version=5, feed_plane_shift=dict(
            reference_plane_offsets_m=offsets.tolist(), shift_beta_rad_per_m=beta.tolist()))
        d = feed_plane_factors(offsets, beta)
        expected = d[:, None, :] * expected * d[None, :, :]
    replayed = replay_smatrix_from_port_vi_dump(dump)
    np.testing.assert_array_equal(replayed.s_params, expected)
    assert replayed.wave_reader == "voltage_current"
    assert "lacks transverse fields" in replayed.wave_reader_reason
