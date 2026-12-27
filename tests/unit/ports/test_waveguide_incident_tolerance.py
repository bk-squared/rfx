"""Incident-source accuracy includes the part after the cut, with zero drive there."""
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.errors import RfxRefusal
from rfx.interop import design_to_dict, simulation_from_design
from rfx.model import waveguide_modes as wm

A, B = 0.02286, 0.01016
FC = 299792458.0 / (2 * A)
FREQS = np.linspace(1.3 * FC, 1.8 * FC, 5)


def guide(*, dz_profile=None, **kwargs):
    sim = Simulation(freq_max=1.3 * 1.53 * FC, domain=(0.08, A, B), dx=A / 12,
                     boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=8, snap="declared",
                     dz_profile=dz_profile)
    sim.add_waveguide_port(0.02, direction="+x", y_range=(0.0, A), z_range=(0.0, B),
                           freqs=FREQS, f0=1.53 * FC, bandwidth=0.40759, name="p", **kwargs)
    return sim


def config(sim):
    return sim._build_waveguide_port_config(sim._waveguide_ports[0], sim._build_grid(),
                                            jnp.asarray(FREQS), 10000)


def params(cfg):
    return dict(f_c=cfg.f_cutoff, medium=cfg.medium, dt=cfg.dt, dx=cfg.dx, t0=cfg.src_t0,
                tau=cfg.src_tau, f0=cfg.src_fcen, waveform=cfg.waveform,
                mode_profile=cfg.mode_profile, mode_type=cfg.mode_type)


def test_default_and_explicit_dc_correction():
    for tol in (None, 1e-5, 1e-6):
        cfg = config(guide(**({} if tol is None else dict(incident_table_tol=tol))))
        t = perf_counter()
        e, h = wm.incident_tables_uncut(cfg)
        print("tol", tol, "kept", len(h), "seconds", perf_counter() - t, "DC", cfg.incident_dc)
        if tol is None:
            assert cfg.incident_dc is None
            old_e, old_h = wm._incident_table_build(length=16384, **params(cfg))
            np.testing.assert_array_equal(e, old_e[:8192])
            np.testing.assert_array_equal(h, old_h[:8192])
            continue
        tt = np.arange(len(e)) * cfg.dt - cfg.src_t0
        g = np.where(abs(tt) <= cfg.src_t0, np.exp(-(tt / cfg.src_tau)**2), 0.)
        raw = np.cos(2 * np.pi * cfg.src_fcen * tt) * g
        pulse = raw - raw.sum() / g.sum() * g
        assert abs(e.sum()) < 1e-14 * abs(e).sum()
        np.testing.assert_allclose(e, pulse, atol=2e-15, rtol=0)
        dc = cfg.incident_dc
        assert dc.area_s == pytest.approx(cfg.dt * raw.sum(), rel=1e-7, abs=1e-25)
        assert dc.fraction_l1 == pytest.approx(abs(raw.sum()) / abs(raw).sum())
        assert dc.peak_shift == pytest.approx(abs(e - raw).max() / abs(raw).max())
        assert 0 < dc.peak_shift <= np.exp(-12.5)
        filled = wm.with_port_medium(cfg, wm.PortMedium(eps_r=1.1))
        assert filled.incident_dc == dc
        assert wm.incident_tables_uncut(filled)


def sampled_te10(bandwidth):
    f0, dx = 10.0563e9, .001
    width = 1 / (f0 * bandwidth)
    return dict(f_c=6.5563e9, medium=wm.PortMedium(), dt=.99 * dx / (299792458 * np.sqrt(3)),
                dx=dx, t0=5 * width, tau=np.sqrt(2) * width, f0=f0,
                waveform="modulated_gaussian", mode_profile="discrete", mode_type="TE")


def test_sampled_te10_switch_off():
    p = sampled_te10(.40759)
    for tol in (None, 1e-5, 1e-6):
        start = perf_counter()
        e, h, dc = wm._converged_incident_tables(**p, tol=tol)
        print("TE10", tol, "length", len(h), "seconds", perf_counter() - start, "DC", dc)
        assert (dc is None) == (tol is None)
    for factor in (2, 4):
        length = 2 * len(h) * factor
        tt = np.arange(length) * p["dt"] - p["t0"]
        g = np.where(abs(tt) <= p["t0"], np.exp(-(tt / p["tau"])**2), 0.)
        raw = np.cos(2 * np.pi * p["f0"] * tt) * g
        eb, hb = wm._incident_table_build(**p, length=length, pulse=raw - raw.sum() / g.sum() * g)
        for table, rebuilt in ((e, eb), (h, hb)):
            diff = abs(rebuilt[:length // 2] - np.pad(table, (0, length // 2 - len(table))))
            print("TE10", factor, "relative error", diff.max() / abs(table).max())
            assert diff.max() <= 1e-6 * abs(table).max()


@pytest.mark.parametrize("bandwidth,tol", [(.40759, 1e-7), (.41, 1e-6)])
def test_unreachable_tolerance(bandwidth, tol):
    start = perf_counter()
    with pytest.raises(ValueError, match=rf"L=2\^24.*incident_table_tol={tol:g}.*discarded") as exc:
        wm._converged_incident_tables(**sampled_te10(bandwidth), tol=tol)
    print(str(exc.value), "seconds", perf_counter() - start)


def test_broad_te10_refuses_excessive_dc_correction():
    """At the second build H passes all three checks despite a 42-fold excess in E."""
    f0, bandwidth, c = 10e9, 1.5, 299792458.
    dx = c / (20 * f0)
    dt = .99 * dx / (np.sqrt(3) * c)
    tau, t0 = np.sqrt(2) / (f0 * bandwidth), 5 / (f0 * bandwidth)
    with pytest.raises(RfxRefusal, match="cut level") as exc:
        wm._converged_incident_tables(
            f_c=f0 / 5, dt=dt, dx=dx, t0=t0, tau=tau, f0=f0, medium=wm.PortMedium(),
            waveform="modulated_gaussian", mode_profile="discrete", mode_type="TE", tol=1e-6)
    message = str(exc.value)
    assert "incident_table_tol=1e-06" in message and "f0=1e+10 Hz" in message
    assert "bandwidth=1.5" in message
    shift = float(message.split("max|ΔE|/max|E|=")[1].split(",")[0])
    assert shift == pytest.approx(1.55591657e-4)
    assert "Narrow the bandwidth" in message and "omit incident_table_tol" in message


def test_invalid_correction():
    with pytest.raises(ValueError, match="dt"):
        wm._corrected_pulse(0, 1., 1., 1., tol=1e-6)


@pytest.mark.parametrize("tol", [True, False, 0., -1., 1.1e-5, np.nan, np.inf])
def test_invalid_tolerance(tol):
    with pytest.raises(ValueError, match="incident_table_tol"):
        guide(incident_table_tol=tol)


def test_port_round_trip_and_results():
    doc = design_to_dict(guide(incident_table_tol=1e-6))
    sim = simulation_from_design(doc)
    doc["excitations"]["waveguide_ports"][0].pop("incident_table_tol")
    assert simulation_from_design(doc)._waveguide_ports[0].incident_table_tol is None
    args = dict(n_steps=768, skip_preflight=True)
    run = sim.run(**args, compute_s_params=False)
    forward = sim.forward(**args)
    a, b = (result.waveguide_ports["p"] for result in (run, forward))
    assert a.incident_table_tol == b.incident_table_tol == 1e-6
    assert a.incident_dc is not None and a.incident_dc == b.incident_dc
    assert run.waveguide_sparams["p"].incident_dc == a.incident_dc
    assert wm.incident_tables_uncut(a)
    np.testing.assert_array_equal(a.e_inc_table, b.e_inc_table)
    np.testing.assert_array_equal(a.h_inc_table, b.h_inc_table)
    np.testing.assert_array_equal(run.waveguide_sparams["p"].s11, forward.waveguide_sparams["p"].s11)
    sim.add_waveguide_port(0.06, direction="-x", y_range=(0.0, A), z_range=(0.0, B),
                           freqs=FREQS, f0=1.53 * FC, bandwidth=0.41, name="q")
    matrix = sim.compute_waveguide_s_matrix(**args, normalize=False)
    assert matrix.incident_dc == (a.incident_dc, None)


def test_graded_incident_correction_survives_normalization():
    profile = B * np.array([.19, .20, .22, .20, .19])
    sim = guide(dz_profile=profile, incident_table_tol=1e-6)
    args = dict(n_steps=768, skip_preflight=True)
    run = sim.run(**args, compute_s_params=False)
    forward = sim.forward(**args)
    sim.add_waveguide_port(0.06, direction="-x", y_range=(0.0, A), z_range=(0.0, B),
                           freqs=FREQS, f0=1.53 * FC, bandwidth=0.41, name="q")
    matrix = sim.compute_waveguide_s_matrix(**args, normalize=True)
    correction = run.waveguide_ports["p"].incident_dc
    assert correction is not None
    assert forward.waveguide_ports["p"].incident_dc == correction
    assert matrix.port_names == ("p", "q")
    assert matrix.incident_dc == (correction, None)


def test_default_scattering_and_material_derivative(monkeypatch):
    from rfx.preflight.realization import _CampaignStaticsContext

    sim = guide()
    context = _CampaignStaticsContext(sim)
    base = jnp.asarray(context.realized(strict=True).materials.eps_r)
    mask = jnp.zeros_like(base).at[29:32, :, :].set(1.)

    def response(model):
        def reflection(x):
            result = model.forward(eps_override=base + x * mask, n_steps=768,
                                   checkpoint=False, skip_preflight=True)
            return result.waveguide_sparams["p"].s11
        x = jnp.asarray(.2, dtype=base.dtype)
        return jax.jvp(reflection, (x,), (jnp.ones_like(x),))

    actual = response(sim)
    for values in (actual, response(guide(incident_table_tol=1e-6))):
        assert np.isfinite(values).all() and np.any(abs(values[1]) > 0)

    def original(**kwargs):
        kwargs.pop("tol", None)
        e, h = wm._incident_table_build(length=16384, **kwargs)
        return e[:8192], h[:8192], None

    monkeypatch.setattr(wm, "_converged_incident_tables", original)
    np.testing.assert_array_equal(actual, response(guide()))
