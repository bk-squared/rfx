"""An S matrix of waveguide ports is read at the reference planes, with the cells and the medium found there."""

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.measurement.sparam_advisories import _warn_junction_probe_clearance
from rfx.measurement.waveguide_modal import modal_current

FREQS = np.array([5., 5.5, 6.]) * 1e9


def guide(**mesh):
    sim = Simulation(freq_max=6e9, domain=(.120, .042, .021), dx=.003, cpml_layers=8,
                     boundary=dict(x="cpml", y="pec", z="pec"), **mesh)
    for x, way in ((.012, "+x"), (.108, "-x")):
        sim.add_waveguide_port(x, direction=way, name=way, f0=5.5e9, bandwidth=.45, freqs=FREQS,
                               ref_offset=3, probe_offset=8)
    return sim


def test_the_mode_current_is_that_of_the_reference_plane_between_unequal_cells():
    """H grows linearly along the guide, so its value at the plane is known."""
    from rfx.runners.nonuniform import _build_waveguide_port_config_nu

    widths = np.full(40, .003)
    widths[6:8] = [.00275, .00325]
    sim = guide(dx_profile=widths)
    grid = sim._build_nonuniform_grid()
    cfg = _build_waveguide_port_config_nu(sim, sim._waveguide_ports[0], grid, jnp.asarray(FREQS), 10)
    cells = np.asarray(grid.dx_arr, dtype=float)
    nodes = np.insert(np.cumsum(cells), 0, 0.)[:len(cells)]

    def current(along):
        field = jnp.asarray(np.broadcast_to(along[:, None, None], grid.shape))
        return float(modal_current(SimpleNamespace(**{cfg.h_u_component: field, cfg.h_v_component: field}),
                                   cfg, cfg.ref_x, cfg.dx))

    here = nodes[cfg.ref_x]
    np.testing.assert_allclose(cells[cfg.ref_x - 1:cfg.ref_x + 1], [.00275, .00325], rtol=1e-6)
    offset = current(nodes + cells / 2 - here) / current(np.ones(len(cells)))
    assert abs(offset) < 1e-3 * .003


@pytest.mark.parametrize("graded", [False, True])
def test_a_medium_at_the_unused_probe_plane_does_not_stop_a_gradient(graded):
    sim = guide(**({"dx_profile": np.full(40, .003)} if graded else {}))
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    node = round((.012 + 8 * .003) / .003) + (grid.shape[0] - 41) // 2
    where = jnp.zeros(grid.shape).at[node].set(1.)

    def s21(t):
        return jnp.sum(jnp.abs(sim.compute_waveguide_s_matrix(
            normalize="flux", n_steps=300, eps_override=1. + t * where).s_params[1, 0]))

    value, slope = jax.jvp(s21, (.5,), (1.,))
    assert np.isfinite(value) and np.isfinite(slope)


def test_the_settling_verdict_of_a_matrix_reads_the_reference_planes_only():
    """The run with the structure is read at both ports, the empty guide at the driven one, whose incident wave it gives."""
    result = guide().compute_waveguide_s_matrix(normalize="flux", n_steps=2000)
    for driven, drive in enumerate(result.settling_witness):
        for run, ports in zip(drive["runs"], ((0, 1), (driven,)), strict=True):
            assert set(run["per_record_db"]) == {f"port{k}/{name}" for k in ports for name in ("v_ref_t", "i_ref_t")}


def test_the_clearance_message_knows_the_medium_and_sees_a_dielectric():
    shape = (30, 2, 2)
    air, filled = np.zeros(shape), np.full(shape, 2.3)
    changed = filled.copy()
    changed[10:] = 4.
    cfg = SimpleNamespace(a=.0229, normal_axis="x", ref_x=3, probe_x=7, medium=SimpleNamespace(eps_r=2.3, mu_r=1.))
    grid = SimpleNamespace(is_constant=lambda axis: True, boundary_cell=lambda axis, side: .001)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_junction_probe_clearance(grid, [cfg], air, [air], np.array([7e9, 8e9]),
                                       device_media=(changed,), ref_media=[(filled,)])
    assert len(caught) == 1
    speed = 299792458. / np.sqrt(2.3)
    depth = speed / (2 * np.pi * np.sqrt((speed / .0229) ** 2 - 7.5e9 ** 2))
    assert f"below {3e3 * depth:.1f} mm" in str(caught[0].message)


def test_unused_probe_cannot_move_the_matrix_settling_window():
    from rfx.measurement.settling import S_MATRIX_RECORDS, settling_db_from_port_records

    n = np.arange(512)
    drive = (n == 409).astype(float)
    wave = np.cos(.2*n) * np.exp(-.01*n)

    def score(probe):
        ports = [SimpleNamespace(dt=1e-12, e_inc_table=drive, src_amp=1., source_x_m=x,
                                 reference_x_m=x+.002, v_ref_t=wave, i_ref_t=wave/50,
                                 **({} if p is None else dict(probe_x_m=p)))
                 for x, p in ((.010, probe), (.030, .036))]
        return settling_db_from_port_records(ports, names=S_MATRIX_RECORDS, return_detail=True, freqs=[10e9])

    db, detail = score(.015)
    assert detail["status"] == "fail" and np.isfinite(db)
    assert detail["window_starts"][512][0] == 410 + int(np.ceil(.022 / (299792458. * 1e-12)))
    for probe in (.040, None):
        moved_db, moved = score(probe)
        assert moved["status"] == detail["status"]
        assert moved["window_starts"] == detail["window_starts"]
        assert moved_db == db
