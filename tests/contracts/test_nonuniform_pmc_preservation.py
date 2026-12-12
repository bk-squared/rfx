from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.depths import Kind, grid_face_depths, resolve_face_depths
from rfx.boundaries.pec import resolve_wall_faces, wall_edge_masks
from rfx.boundaries.setup import nonuniform_boundaries
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.grid import Grid, axis_kinds
from rfx.materials.thin_conductor import ThinConductor, apply_thin_conductor
from rfx.measurement.flux_weights import build_flux_monitor_cfgs
from rfx.model.graded_grid import NonUniformGrid, host_nominal_grid, make_nonuniform_grid
from rfx.model.thin_conductors import DCFilmAdmissionError, admit_dc_plane
from rfx.model.waveguide_aperture import validate_graded_waveguide_ports


H = 1e-3
ALL = frozenset(f'{a}_{s}' for a in 'xyz' for s in ('lo', 'hi'))


def grid(**kwargs):
    return make_nonuniform_grid((6*H, 6*H), np.full(6, H), H, 0, **kwargs)


def test_dc_film_on_magnetic_face_is_refused():
    conductor = ThinConductor(Box((0, H, H), (0, 5*H, 5*H)), 100, H/20)
    with pytest.raises(DCFilmAdmissionError) as exc:
        admit_dc_plane(conductor, grid(pmc_faces={'x_lo'}))
    assert exc.value.code == 'dc_film_pmc'


def test_f0_sheet_on_magnetic_face_is_admitted():
    conductor = ThinConductor(Box((H, H, 0), (5*H, 5*H, 0)), 100, H/20,
                              surface_impedance_f0=1e9)
    assert apply_thin_conductor(grid(pmc_faces={'z_lo'}), conductor, None) == (None, None)


def test_flux_monitor_on_magnetic_face():
    from rfx.measurement.plan import build_measurement_plan

    sim = Simulation(freq_max=10e9, domain=(6*H,)*3, dx=H, cpml_layers=0,
                     dz_profile=np.full(6, H),
                     boundary=BoundarySpec(x=Boundary('pmc', 'pec'), y='pec', z='pec'))
    sim.add_flux_monitor(axis='x', coordinate=0, freqs=jnp.array([1e9]))
    g = sim._build_nonuniform_grid()
    monitor, = build_flux_monitor_cfgs(sim, g, 4)
    assert monitor.normal_h_zero
    plan = build_measurement_plan(sim, g, n_steps=4)
    owner, = (o for o in plan.owners if o.kind == 'flux')
    assert owner.normal_h[0]
    for channel, area in zip(owner.channels, (monitor.dA, monitor.dA2, monitor.dA2, monitor.dA), strict=True):
        np.testing.assert_array_equal(channel.nodes.area, np.asarray(area).ravel())


def test_magnetic_face_does_not_make_electric_wall_edges():
    g = grid(pmc_faces={'x_lo'})
    pec, pmc = resolve_wall_faces(g, (False, False, False))
    assert pec == ALL - {'x_lo'}
    assert pmc == {'x_lo'}
    masks = wall_edge_masks(g.shape, pec)
    assert not masks[1][0, 3, 3]
    assert not masks[2][0, 3, 3]


def test_sheet_between_magnetic_and_electric_walls_has_no_backed_gap():
    sim = Simulation(freq_max=10e9, domain=(6*H,)*3, dx=H, cpml_layers=0,
                     dz_profile=np.full(6, H),
                     boundary=BoundarySpec(x=Boundary('pmc', 'pec'), y='pec', z='pec'))
    sim.add_thin_conductor(Box((3*H, H, H), (3*H, 5*H, 5*H)),
                           sigma_bulk=5.8e5, thickness=H/20, surface_impedance_f0=1e9)
    assert sim.preflight().by_code('f0_sheet_backed_gap') == []


def test_zero_depth_wall_keeps_wall_kind():
    g = grid(pec_faces={'x_hi'}, pmc_faces={'x_lo'})
    depths = grid_face_depths(g)
    assert [d.kind for d in depths[:2]] == [Kind.PMC, Kind.PEC]
    assert axis_kinds(depths)['x'] == 'wall'


def test_omitted_boundary_faces_use_grid_declaration():
    g = grid(pmc_faces={'x_lo'})
    result = nonuniform_boundaries(g, '', None, None)
    assert result[6] == ALL - {'x_lo'}
    assert result[7] == {'x_lo'}
    assert result[8]
    port = SimpleNamespace(normal_axis='z', u_lo=0, u_hi=g.nx,
                           v_lo=0, v_hi=g.ny - 1, direction='+z')
    with pytest.raises(ValueError, match='x_hi'):
        validate_graded_waveguide_ports(g, [port])
    g2 = grid(pmc_faces={'x_hi'})
    validate_graded_waveguide_ports(g2, [port])


@pytest.mark.parametrize('kwargs', [
    {'pec_faces': {'bad'}}, {'pmc_faces': {'bad'}},
    {'pec_faces': {'x_lo'}, 'pmc_faces': {'x_lo'}},
    {'pec_faces': {'x_lo'}, 'periodic_axes': 'x'},
    {'pmc_faces': {'x_hi'}, 'periodic_axes': 'x'},
    {'pec_faces': set(), 'boundary_depths': resolve_face_depths(budget=0, pec_faces={'x_lo'})},
    {'pmc_faces': set(), 'boundary_depths': resolve_face_depths(budget=0, pmc_faces={'x_lo'})},
])
def test_inconsistent_declarations_refused(kwargs):
    with pytest.raises(ValueError):
        grid(**kwargs)


@pytest.mark.parametrize('pec,pmc,periodic', [
    (set(), set(), ''), ({'x_lo'}, {'y_hi'}, ''),
    ({'z_lo', 'z_hi'}, set(), 'x'), (set(), {'x_lo'}, ''),
])
def test_uniform_and_graded_declarations_agree(pec, pmc, periodic):
    g = grid(pec_faces=pec, pmc_faces=pmc, periodic_axes=periodic)
    u = Grid(10e9, (6*H,)*3, H, 0, pec_faces=pec, pmc_faces=pmc,
             periodic_axes=periodic)
    flags = tuple(a in periodic for a in 'xyz')
    assert g.pec_faces == u.pec_faces and g.pmc_faces == u.pmc_faces
    assert grid_face_depths(g) == grid_face_depths(u)
    assert resolve_wall_faces(g, flags) == resolve_wall_faces(u, flags)
    assert host_nominal_grid(g)._replace(dt=g.dt).boundary_depths == g.boundary_depths


def test_wrapped_direct_constructor_legacy_boundaries():
    built = grid()
    g = NonUniformGrid(*built[:16])
    assert resolve_wall_faces(g, (False, False, False)) == (ALL, frozenset())
    result = nonuniform_boundaries(g, '', None, None)
    assert result[:5] == (False, None, None, None, '')
    assert result[6:] == (ALL, frozenset(), False)


def test_wrapped_direct_constructor_legacy_cpml():
    from rfx.boundaries.cpml import init_cpml

    built = grid()
    g = NonUniformGrid(*built[:16])._replace(cpml_layers=2)

    class LegacyGrid:
        def __getattr__(self, name):
            if name in ('pec_faces', 'pmc_faces', 'boundary_depths'):
                raise AttributeError(name)
            return getattr(g, name)

    actual = jax.tree_util.tree_leaves(init_cpml(g))
    legacy = jax.tree_util.tree_leaves(init_cpml(LegacyGrid()))
    assert len(actual) == len(legacy)
    for a, b in zip(actual, legacy, strict=True):
        np.testing.assert_array_equal(a, b)


def test_wrapped_setup_refuses_magnetic_face():
    from rfx.errors import RfxUnsupported
    from rfx.stepping.slab_setup import build_setup

    with pytest.raises(RfxUnsupported, match='PMC'):
        build_setup(grid(pmc_faces={'x_lo'}), None, None, None, 1, (), ())


def test_traced_profile_keeps_magnetic_face():
    def value(dz):
        g = make_nonuniform_grid((6*H, 6*H), dz, H, 0, pmc_faces={'x_lo'})
        assert g.pmc_faces == {'x_lo'}
        assert grid_face_depths(g)[0].kind == Kind.PMC
        return jnp.sum(g.dz)
    assert np.all(np.isfinite(np.asarray(jax.grad(value)(jnp.full(6, H)))))


def test_distributed_graded_runner_keeps_grid_pmc_when_omitted():
    """``run_nonuniform_distributed_pec`` without ``pmc_faces`` steps the grid's declared PMC face, as when it is passed."""
    if len(jax.devices("cpu")) < 2:
        pytest.skip("requires 2 devices")
    from jax.sharding import Mesh
    from rfx.core.yee import MaterialArrays
    from rfx.model.electric_metrics import stage_forward_materials
    from rfx.nonuniform import make_current_source
    from rfx.runners.distributed_nu import build_sharded_nu_grid, run_nonuniform_distributed_pec
    from rfx.simulation import ProbeSpec, SourceSpec
    from tests._stated_plan import stated_plan

    sim = Simulation(freq_max=15e9, domain=(.022, .016, .012), dx=.001, cpml_layers=0,
                     boundary=BoundarySpec(x=Boundary("pmc", "pec"), y="pec", z="pec"),
                     dy_profile=np.array([.001] + [.0009, .0011] * 7 + [.001]))
    grid = sim._build_nonuniform_grid()
    mat = MaterialArrays(jnp.ones(grid.shape), jnp.zeros(grid.shape), jnp.ones(grid.shape))
    steps = 20
    sim.add_source((.003, .007, .005), "ez", amplitude_kind="current")
    src = make_current_source(grid, (3, 7, 5), "ez", sim._ports[0].waveform, steps, mat,
                              amplitude_kind="current")
    probes = [ProbeSpec(*p) for p in [(1, 7, 5, "ez"), (0, 7, 5, "ey"), (10, 7, 5, "ez")]]
    devices = jax.devices("cpu")[:2]
    mesh = Mesh(np.asarray(devices), ("x",))
    sharded = build_sharded_nu_grid(grid, 2)

    def run(**faces):
        return np.asarray(run_nonuniform_distributed_pec(
            sharded, stage_forward_materials(mat, sharded.layout, mesh), None, steps,
            sources=[SourceSpec(*src)], probes=probes, n_devices=2, devices=devices,
            measurement=stated_plan(sharded, probes, n_steps=steps), **faces)["time_series"])

    np.testing.assert_array_equal(run(), run(pmc_faces=frozenset({"x_lo"})))
