"""User contracts for the shared phase-referenced scattering measurement."""

from dataclasses import replace
from types import SimpleNamespace
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation, Sphere, scattering_response
from rfx.errors import RfxUnsupported
from rfx.measurement.dft import transform
from rfx.measurement.incident import measure_normal_incident_spectrum
from rfx.sources.tfsf import tfsf_from_declaration

STEPS = 160
FREQ = 15e9


def scene(theta=0., pol='s', body=True):
    sim = Simulation(freq_max=30e9, domain=(.012, .012, .012), dx=.001,
                     boundary='cpml', cpml_layers=2)
    if body:
        sim.add_material('sphere', eps_r=4.)
        sim.add(Sphere((.006, .006, .006), .0018), material='sphere')
    sim.add_tfsf_source(f0=FREQ, bandwidth=.8, margin=3, closed_box=True,
                        theta_deg=theta, phi_deg=20., polarization=pol,
                        direction_tol_deg=1., max_component=16)
    sim.add_ntff_box((.001, .001, .001), (.011, .011, .011), freqs=[FREQ])
    grid = sim._build_grid()
    x0 = tuple(grid.node_of(a, grid.index_of(a, .006)) for a in 'xyz')
    return sim, x0


def response(sim, result, x0, **kwargs):
    return scattering_response(sim, result, [0.5, 1.2, 2.], [.3, 2.3], x0, **kwargs)


def test_scattering_transforms_only_requested_bins():
    """One bin from an eight-bin record costs as much as storing just that bin."""
    from rfx.measurement.farfield import NTFFBox, NTFFData

    with jax.default_device(jax.devices("cpu")[0]):
        sim, x0 = scene(theta=30., body=False)
        grid = sim._build_grid()
        bins = jnp.arange(12, 20, dtype=jnp.float32) * 1e9
        box = NTFFBox.from_grid(grid, i_lo=3, i_hi=13, j_lo=3, j_hi=13,
                                k_lo=3, k_hi=13, freqs=bins)
        rng = np.random.default_rng(3558)
        shape = (len(bins), 10, 10, 4)
        data = NTFFData(*(jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape),
                                     jnp.complex64) for _ in range(6)))
        phi = np.radians(np.arange(360.))

        def measure(records, surface, requested=None):
            def fields(values):
                result = SimpleNamespace(grid=grid, ntff_box=surface, ntff_data=values,
                                         time_series=jnp.empty((STEPS, 0)))
                r = scattering_response(sim, result, [1.1], phi, x0, freqs=requested)
                return r.F_theta, r.F_phi, r.rcs.rcs_linear, r.incident_spectrum

            compiled = jax.jit(fields).lower(records).compile()
            return compiled.memory_analysis().temp_size_in_bytes, compiled(records)

        full_temp, full = measure(data, box)
        one_temp, _ = measure(jax.tree.map(lambda x: x[3:4], data), box._replace(freqs=bins[3:4]))
        for selection in ([3], [6, 2, 6]):
            temp, partial = measure(data, box, np.asarray(bins)[selection])
            if len(selection) == 1:
                assert abs(temp - one_temp) <= max(4096, 0.05 * one_temp)
                assert temp < full_temp / 2
            for all_bins, actual in zip(full, partial):
                expected = np.asarray(all_bins)[selection]
                tolerance = 1e-4 * np.max(np.abs(expected))
                np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)



def test_selected_bin_refuses_a_face_short_of_the_box_bins():
    """Selecting one bin never hides a face that lacks the box's last bin."""
    from rfx.measurement.farfield import NTFFBox, NTFFData

    sim, x0 = scene(theta=30., body=False)
    grid = sim._build_grid()
    bins = jnp.arange(12, 20, dtype=jnp.float32) * 1e9
    box = NTFFBox.from_grid(grid, i_lo=3, i_hi=13, j_lo=3, j_hi=13,
                            k_lo=3, k_hi=13, freqs=bins)
    faces = [jnp.ones((len(bins), 10, 10, 4), jnp.complex64) for _ in range(6)]
    faces[1] = faces[1][:-1]
    result = SimpleNamespace(grid=grid, ntff_box=box, ntff_data=NTFFData(*faces),
                             time_series=jnp.empty((STEPS, 0)))
    with pytest.raises(ValueError, match="frequency records"):
        scattering_response(sim, result, [1.1], [0.3], x0, freqs=np.asarray(bins)[[3]])


def test_selected_bin_keeps_main_accepted_records():
    """A face with no cells and no records, and Kahan residuals of any length,
    which the transform never reads, give the fields of well-formed records."""
    from rfx.measurement.farfield import NTFFBox, NTFFData

    sim, x0 = scene(theta=30., body=False)
    grid = sim._build_grid()
    bins = jnp.arange(12, 20, dtype=jnp.float32) * 1e9
    box = NTFFBox.from_grid(grid, i_lo=3, i_hi=13, j_lo=3, j_hi=13,
                            k_lo=3, k_hi=13, freqs=bins)
    rng = np.random.default_rng(3852)
    faces = [jnp.asarray(rng.normal(size=(len(bins), 10, 10, 4)), jnp.complex64) for _ in range(6)]
    faces[1] = jnp.zeros((len(bins), 0, 10, 4), jnp.complex64)

    def fields(data):
        result = SimpleNamespace(grid=grid, ntff_box=box, ntff_data=data,
                                 time_series=jnp.empty((STEPS, 0)))
        r = scattering_response(sim, result, [1.1], [0.3, 2.3], x0, freqs=np.asarray(bins)[[3]])
        return np.asarray(r.F_theta), np.asarray(r.F_phi)

    expected = fields(NTFFData(*faces))
    empty = list(faces)
    empty[1] = jnp.zeros((0, 0, 10, 4), jnp.complex64)
    residuals = [jnp.zeros((n, 10, 10, 4), jnp.complex64) for n in (0, 4, 9, 8, 8, 8)]
    for data in (NTFFData(*empty), NTFFData(*faces, *residuals)):
        for want, got in zip(expected, fields(data)):
            np.testing.assert_array_equal(got, want)

def test_run_forward_and_jvp_central_difference_plateau():
    sim, x0 = scene(theta=30.)
    run = response(sim, sim.run(n_steps=STEPS, skip_preflight=True), x0)
    forward = response(sim, sim.forward(n_steps=STEPS, skip_preflight=True), x0)
    a, b = (np.asarray([r.F_theta, r.F_phi]) for r in (run, forward))
    assert np.max(abs(a - b)) <= 1e-4 * np.max(abs(a))
    for field in ('k_hat', 'e_hat', 'h_hat', 'requested_k_hat', 'incident_vector', 'cross_polar_residual'):
        np.testing.assert_array_equal(getattr(run, field), getattr(forward, field))
    grid = sim._build_grid()
    materials = sim._assemble_materials(grid, pec_sheets=[], pec_wires=[])[0]
    mask = jnp.asarray(materials.eps_r > 1)

    def fields(scale):
        eps = 1 + (materials.eps_r - 1) * scale * mask
        result = sim.forward(n_steps=STEPS, eps_override=eps, skip_preflight=True)
        r = response(sim, result, x0)
        return jnp.stack((r.F_theta, r.F_phi))

    _, tangent = jax.jvp(fields, (jnp.asarray(1.),), (jnp.asarray(1.),))
    tangent = np.asarray(tangent)
    assert np.max(abs(tangent)) > 1e-8
    for h in (.02, .01):
        cd = np.asarray((fields(1 + h) - fields(1 - h)) / (2 * h))
        assert np.max(abs(cd - tangent)) <= .01 * np.max(abs(tangent))


@pytest.mark.parametrize('theta,pol', [(0., 's'), (30., 's'), (30., 'p')])
def test_realized_incident_vector_matches_vacuum_yee_probes(theta, pol):
    """9 ULP stepping plus 1e-4 replay DFT bar allows 2e-4 of vector peak.

    Undo the measured Yee-to-primal phase to compare each physical probe.
    This checks an independent 3D vacuum record, including zero components.
    """
    sim, x0 = scene(theta, pol, body=False)
    for component in ('ex', 'ey', 'ez'):
        sim.add_probe(x0, component=component)
    result = sim.run(n_steps=STEPS, skip_preflight=True)
    r = response(sim, result, x0)
    grid = result.grid
    cfg, state = tfsf_from_declaration(sim._tfsf, grid, sim._freq_max, n_steps=STEPS, dtype='float32')
    from rfx.stepping.incident_line import record_incident_components
    node = grid.position_to_index(x0)
    base = np.floor(np.dot(cfg.m, node) + np.array(cfg.projections[:3])).astype(int) - cfg.origin
    record = record_incident_components(cfg, state, STEPS, grid.dt, np.stack((base, base + 1), axis=1))
    dft = np.asarray(transform(record, np.asarray(result.ntff_box.freqs), grid.dt))
    active = np.asarray(cfg.incidence['e_hat']) != 0
    ratio = np.ones(3, complex)
    ratio[active] = dft[0, active, 1] / dft[0, active, 0]
    yee_vector = np.asarray(r.incident_vector) * ratio ** np.array(cfg.projections[:3])
    probes = np.asarray(transform(result.time_series, np.asarray(result.ntff_box.freqs), grid.dt))
    assert np.max(abs(probes - yee_vector)) <= 2e-4 * np.max(abs(yee_vector))
    if theta == 0:
        expected = measure_normal_incident_spectrum(cfg, state, STEPS, np.asarray(result.ntff_box.freqs), grid.dt,
                                                     reference_index=node[0])
        assert np.max(abs(np.asarray(r.incident_spectrum) - expected)) <= 1e-4 * np.max(abs(expected))


@pytest.mark.parametrize('theta,pol', [(30., 's'), (30., 'p'), (50., 'p')])
def test_incident_vector_sits_between_the_two_yee_samples_bracketing_x0(theta, pol):
    """The shift to x0 puts each component's phase at the mean of its two bracketing Yee probes.

    A wrong shift sign or exponent moves the phase by 0.05-0.27 rad here; the
    two-sample mean differs from the value at x0 by cos(k dx/2), at most 1.5 %.
    """
    sim, x0 = scene(theta, pol, body=False)
    for axis, component in enumerate(('ex', 'ey', 'ez')):
        sim.add_probe(tuple(x - .001 * (a == axis) for a, x in enumerate(x0)), component=component)
        sim.add_probe(x0, component=component)
    result = sim.run(n_steps=200, skip_preflight=True)
    vector = np.asarray(response(sim, result, x0).incident_vector)[0]
    probes = np.asarray(transform(result.time_series, np.asarray(result.ntff_box.freqs), result.grid.dt))[0]
    mean = .5 * (probes[0::2] + probes[1::2])
    active = abs(vector) > 1e-3 * np.max(abs(vector))
    assert active.sum() >= 2
    assert np.max(abs(np.angle(vector[active] / mean[active]))) < 1e-3
    assert np.max(abs(abs(vector[active]) / abs(mean[active]) - 1)) < 1.5e-2


@pytest.mark.parametrize('m', [(2, 1, 3), (-2, 1, 3), (1, 1, 3), (3, 1, 2)], ids=str)
@jax.enable_x64()
def test_a_component_without_launch_weight_is_read_at_x0(m):
    """Ex of an s wave lies half a cell off x0; its partner m_x cells back along y lies as far on the other side."""
    dx, freqs = .004, np.array([4., 6.]) * 1e9
    sim = Simulation(domain=(.080,) * 3, dx=dx, boundary='cpml', cpml_layers=8, freq_max=6e9, precision='float64')
    sim.add_tfsf_source(f0=5e9, bandwidth=.8, closed_box=True, margin=4, polarization='s', max_component=5,
                        direction='+x' if m[0] > 0 else '-x',
                        theta_deg=np.degrees(np.arccos(abs(m[0]) / np.linalg.norm(m))),
                        phi_deg=np.degrees(np.arctan2(m[2], m[1])))
    sim.add_ntff_box((.008,) * 3, (.072,) * 3, freqs=freqs)
    grid = sim._build_grid()
    x0 = tuple(grid.node_of(a, grid.index_of(a, .040)) for a in 'xyz')
    for y in (x0[1], x0[1] - m[0] * dx):
        sim.add_probe((x0[0], y, x0[2]), 'ex')
    cfg, _ = tfsf_from_declaration(sim._tfsf, grid, sim._freq_max, n_steps=2, dtype='float64')
    assert tuple(cfg.m) == m and cfg.incidence['e_hat'][0] == 0
    result = sim.run(n_steps=700, compute_s_params=False, skip_preflight=True)
    ex = np.asarray(response(sim, result, x0).incident_vector)[:, 0]
    near, partner = np.asarray(transform(result.time_series, freqs, result.grid.dt)).T
    assert np.all(abs(ex) > 1e-5 * np.max(abs(ex)))
    np.testing.assert_allclose(abs(ex), abs(near), rtol=1e-4)
    assert np.max(abs(np.angle(near / ex))) > .01
    assert np.max(abs(np.angle(near * partner / ex ** 2))) < 1e-4


@pytest.mark.parametrize('reason', ['source', 'second', 'closed_box', 'ntff', 'placement', 'graded', 'refinement',
                                    '2d', 'multi-device', 'kerr', 'node', 'inside', 'frequency', 'zero', 'nonfinite'])
def test_scattering_refuses_unsupported_requests_by_name(reason):
    sim, x0 = scene(body=False)
    grid = sim._build_grid()
    from rfx.measurement.farfield import NTFFBox, init_ntff_data
    box = NTFFBox.from_grid(grid, i_lo=3, i_hi=13, j_lo=3, j_hi=13, k_lo=3, k_hi=13, freqs=jnp.array([FREQ]))
    result = SimpleNamespace(grid=grid, ntff_box=box, ntff_data=init_ntff_data(box), time_series=jnp.empty((STEPS, 0)))
    kwargs = {}
    match = {'source': 'TF/SF', 'second': 'second source',
             'closed_box': 'closed_box', 'ntff': 'NTFF', 'placement': 'NTFF',
             'graded': 'graded', 'refinement': 'refinement', '2d': '2-D', 'multi-device': 'multi-device', 'kerr': 'Kerr',
             'node': 'primal grid node', 'inside': 'strictly inside', 'frequency': 'NTFF bin',
             'zero': 'incident spectrum', 'nonfinite': 'incident spectrum'}[reason]
    if reason == 'source': sim._tfsf = None
    elif reason == 'second': sim.add_source(x0, 'ez')
    elif reason == 'closed_box': sim._tfsf = replace(sim._tfsf, closed_box=False)
    elif reason == 'ntff': result.ntff_box = None
    elif reason == 'placement': result.ntff_box = box._replace(i_lo=7)
    elif reason == 'graded': sim = SimpleNamespace(_tfsf=sim._tfsf, _uses_nonuniform_mesh=True)
    elif reason == 'refinement': sim._refinement = object()
    elif reason == '2d': sim._mode = '2d_tmz'
    elif reason == 'multi-device':
        result.ntff_data = SimpleNamespace(sharding=SimpleNamespace(device_set={0, 1}))
    elif reason == 'kerr':
        sim.add_material('kerr', eps_r=2., chi3=1e-18)
        sim.add(Sphere((.006, .006, .006), .0015), material='kerr')
    elif reason == 'node': x0 = (x0[0] + 1e-12, x0[1], x0[2])
    elif reason == 'inside': x0 = tuple(grid.node_of(a, 5) for a in 'xyz')
    elif reason == 'frequency': kwargs['freqs'] = [FREQ + 1e6]
    elif reason == 'zero': sim._tfsf = replace(sim._tfsf, amplitude=0.)
    elif reason == 'nonfinite': sim._tfsf = replace(sim._tfsf, amplitude=float('nan'))
    with pytest.raises((ValueError, RfxUnsupported), match=match):
        response(sim, result, x0, **kwargs)


def test_dielectric_mie_oracle_independent_checks():
    path = Path(__file__).parents[2] / 'fixtures/rcs_sphere_mie/dielectric_oracle.py'
    spec = importlib.util.spec_from_file_location('dielectric_oracle', path)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    oracle.validate_oracle()
