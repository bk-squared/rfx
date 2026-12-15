"""An early impulse gives a passing zero tail only on delivered matrix entries."""

import numpy as np
import pytest

from rfx.measurement import waveguide_s as ws
from rfx.measurement.waveguide_power import WaveguideCutoffWarning
from rfx.stepping import uniform_loop
from tests.unit.sparams import test_waveguide_power_wave_domain as domain


matrix_ports = domain.manufactured


@pytest.mark.parametrize("extract, paired, multimode", [
    (ws.extract_waveguide_s_matrix, False, False),
    (ws.extract_waveguide_s_params_normalized, True, False),
    (ws.extract_waveguide_s_matrix_flux, True, False),
    (ws.extract_multimode_s_matrix, False, True),
    (ws.extract_multimode_s_matrix_flux, True, True),
])
def test_matrix_settling_uses_each_drive_and_only_its_reference(
    extract, paired, multimode, matrix_ports, monkeypatch,
):
    stub = uniform_loop.run

    def impulse_run(grid, materials, n_steps, **kw):
        result = stub(grid, materials, n_steps, **kw)
        impulse = (np.arange(n_steps) == 0).astype(float)
        result.waveguide_ports = [cfg._replace(
            dt=1e-12, e_inc_table=impulse, source_x_m=0., reference_x_m=0., probe_x_m=0.,
            v_ref_t=impulse * float(cfg.v_ref_t[0]), v_probe_t=impulse,
            i_ref_t=impulse / 1000, i_probe_t=impulse / 1000, n_steps_recorded=n_steps,
        ) for cfg in result.waveguide_ports]
        return result

    monkeypatch.setattr(uniform_loop, "run", impulse_run)
    monkeypatch.setattr(ws, "_s_matrix_port_waves", ws.extract_waveguide_port_waves)
    monkeypatch.setattr(ws, "echo_delay_bound", lambda *a, **kw: {"tau_max": 1e-12})
    grid = domain.Record(shape=(5, 4, 4))
    ports = [*matrix_ports, domain.record(9e9)]
    if multimode:
        ports[1] = ports[1]._replace(mode_indices=(2, 0))
        ports = [ports[:2], ports[2:]]
    details: list[dict] = []
    args = ("device", "reference") if paired else ("device",)
    options = {} if multimode else {"return_settling": True}
    with pytest.warns(WaveguideCutoffWarning):
        matrix, db_or_modes = extract(
            grid, *args, ports, 64, cpml_axes="x", settling_details=details, **options)

    assert len(details) == 3
    if not multimode:
        np.testing.assert_array_equal(np.isfinite(db_or_modes), [True, True, False])
    bins = np.asarray(matrix_ports[0].freqs)
    first = [float(bins[2]), float(bins[3]), None]
    for drive, row in enumerate(details):
        assert row["status"] == ("pass" if drive < 2 else "absent")
        assert row["worst_freq_hz"] == first[drive]
        delivered = np.isfinite(matrix[:, drive, :])
        device, *reference = row["runs"] if paired else [row]
        np.testing.assert_array_equal(device["eligible_per_bin"], delivered.any(axis=0))
        for recv, mask in enumerate(delivered):
            np.testing.assert_array_equal(row["eligible_per_port"][f"port{recv}"], mask)
            np.testing.assert_array_equal(device["eligible_per_port"][f"port{recv}"], mask)
            if paired:
                np.testing.assert_array_equal(
                    reference[0]["eligible_per_port"][f"port{recv}"], mask & (recv == drive))


def test_traced_record_with_concrete_grid_has_no_host_verdict():
    import jax
    import jax.numpy as jnp

    cfg = domain.record(dt=1e-12, e_inc_table=np.array([1., 0.]),
                        source_x_m=0., reference_x_m=0., probe_x_m=0.)

    @jax.jit
    def verdict(samples):
        port = cfg._replace(v_probe_t=samples, i_probe_t=samples, v_ref_t=samples,
                            i_ref_t=samples, n_steps_recorded=len(samples))
        db, detail = ws.settling_db_from_port_records([port], freq_max=12e9, return_detail=True)
        return db, detail["status"] == "undetermined"

    db, unknown = verdict(jnp.ones(64))
    assert unknown and np.isnan(db)
