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
def test_matrix_settling_reads_all_reflections_at_the_driven_physical_port(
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
                reflected = recv == drive or (multimode and recv < 2 and drive < 2)
                np.testing.assert_array_equal(
                    reference[0]["eligible_per_port"][f"port{recv}"], mask & reflected)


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


def _reference_verdict(undriven, *, cutoff=4e9, freqs=(7e9, 8e9, 9e9), requested=None, scale=1., driven=None,
                       current=None):
    """The verdict on a reference guide beside ``undriven``, and the records it left out.

    The driven mode rings down in 60 ps unless ``driven`` gives its record. ``current`` replaces ``scale`` for I.
    """
    import jax.numpy as jnp
    from rfx.measurement.settling import settling_db_from_port_records

    steps, dt = 3000, 1e-12
    time = np.arange(steps) * dt
    tone = np.sin(2 * np.pi * 8e9 * time)
    modes = []
    first = np.exp(-time / 60e-12) * tone if driven is None else driven(time)
    for wave, own in ((first, 4e9), (undriven(time) * tone, cutoff)):
        flow = jnp.asarray((scale if current is None else current) * wave / 400, jnp.float32)
        wave = jnp.asarray(scale * wave, jnp.float32)
        modes.append(domain.record(
            own, port_name="left", freqs=jnp.asarray(freqs, jnp.float32), dt=dt,
            e_inc_table=(np.arange(steps) == 0).astype(float), source_x_m=0., reference_x_m=0., probe_x_m=0.,
            v_ref_t=wave, i_ref_t=flow, v_probe_t=wave, i_probe_t=flow, n_steps_recorded=steps))
    _, detail = settling_db_from_port_records(
        modes, drive_index=0, reference_only=True, names=ws.S_MATRIX_RECORDS, freqs=requested,
        echo_bound={"tau_max": dt}, return_detail=True)
    return detail["status"], [row["name"] for row in detail["skipped_records"]]


@pytest.mark.parametrize("level, decays, passes", [
    (1e-7, [1.5e-9], True), (1e-6, [1.5e-9], None), (2e-4, [10e-9], False), (1e-2, [1.5e-9], False),
    (5.5e-5, [60e-9, 30e-9], False), (4.5e-4, [60e-9, 30e-9, 30e-9, 20e-9], False)])
def test_reference_mode_at_rounding_level_does_not_hold_the_verdict(level, decays, passes):
    """An undriven mode of the reference guide is left out only while it is the rounding of the driven one.

    At 2e-4 of the driven peak and 10 ns the rest after the record is 2.5 % of the driven spectrum.
    Decays that cancel at first grow to a few per cent of it later. A mode in between is judged, so it may pass.
    """
    signs = {1: [1], 2: [1, -1], 4: [1, -1, -1, 1]}[len(decays)]
    status, left_out = _reference_verdict(
        lambda t: level * sum(s * np.exp(-t / d) for s, d in zip(signs, decays)))
    assert left_out == (["port1/v_ref_t", "port1/i_ref_t"] if passes else [])
    assert passes is None or (status == "pass") == passes


@pytest.mark.parametrize("requested", [None, [8e9], [8e9 + 250.]])
def test_reference_mode_is_measured_at_the_delivered_frequency(requested):
    """Two opposite pulses 1 ns apart leave the driven spectrum almost empty at 8 GHz, not 250 Hz beside it."""
    status, left_out = _reference_verdict(
        lambda t: np.full(t.shape, 4.8e-14), freqs=(8e9,), requested=requested,
        driven=lambda t: (np.arange(t.size) == 0) - (1 - 2.**-22) * (np.arange(t.size) == 1000))
    assert status != "pass" and not left_out


def test_reference_mode_of_a_weak_drive_is_measured_as_that_of_a_strong_one():
    """The bound is a ratio to the drive, whatever the smallest number of the record's precision."""
    for scale in (1., 1e-28):
        status, left_out = _reference_verdict(
            lambda t: np.full(t.shape, 4.5e-7), cutoff=6.9999e9, freqs=(7.001e9,), scale=scale)
        assert status != "pass" and not left_out


@pytest.mark.parametrize("drive", [
    dict(scale=1e-28), dict(scale=1e-28, current=1.), dict(scale=1., current=1e-28), dict(scale=1., current=0.),
    dict(driven=lambda t: 1024. * (t == t[0]) + 2.**-15 * (t == t[125]) - 1024. * (t == t[250]))])
def test_reference_mode_of_a_drive_without_power_is_judged(drive):
    """S divides by the power of the driven mode, so no record is left out where that power is lost.

    The three pulses are one period of 8 GHz apart, where they leave 1e-8 of what they add up to.
    """
    faint = lambda t: 4.8e-13 * np.exp(-t / 1.5e-9)
    _, ordinary = _reference_verdict(faint, freqs=(8e9,))
    _, left_out = _reference_verdict(faint, freqs=(8e9,), **drive)
    assert ordinary == ["port1/v_ref_t", "port1/i_ref_t"] and left_out == []


@pytest.mark.parametrize("requested, passes", [
    (None, False), ([5e9, 7.001e9, 8e9, 9e9], False), ([9e9, 8e9, 7.001e9, 5e9], False), ([7.001e9], False),
    ([8e9, 9e9], True)])
def test_reference_mode_near_its_cutoff_is_judged_at_its_own_bins(requested, passes):
    """Near cutoff a TE mode turns a small current into a large power wave, whatever the order of the bins."""
    status, _ = _reference_verdict(lambda t: 2.5e-7 * np.exp(-t / 60e-9), cutoff=6.9999e9,
                                   freqs=(5e9, 7.001e9, 8e9, 9e9), requested=requested)
    assert (status == "pass") == passes
