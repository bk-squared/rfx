"""Diagonal cell inputs through both one-device paths."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import CellComponents as Cells
from rfx.core.yee import EPS_0, init_materials
from rfx.lumped import edge_update_denominator
from rfx.measurement.echo_bound import realized_echo_bound
from rfx.model.lumped_stamp import stamp_lumped_eps, stamp_lumped_sigma
from rfx.model.materials import (e_update_material_at, kernel_materials, realize_components,
                                 validate_components, with_components)
from rfx.model.overrides import apply_material_overrides
from rfx.sources.port_drive import PortSourceQueue, port_drive_waveform
from tests.unit.materials.test_dual_volume_edges import MetricGrid, reference
from tests.unit.materials.test_override_routes import _components, _model

CLOSED = (False,)*3
POINT = (2, 2, 2)


def scene(graded=False, boundary="pec", **kwargs):
    if graded:
        kwargs["dz_profile"] = np.array([1., 1., .9, 1.1, 1., 1., 1., 1.])*.001
    return rfx.Simulation(freq_max=10e9, domain=(.008,)*3, dx=.001,
                          boundary=boundary, **kwargs)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("active", ["eps", "sigma", "both"])
def test_four_cells_and_jacobian(graded, active):
    widths = [np.array([1., 1.2, 1.5, 1.8, 2.]) if graded else np.ones(5) for _ in range(3)]
    grid = MetricGrid(widths)
    vacuum = init_materials(grid.shape)
    ramp = jnp.arange(125, dtype=jnp.float32).reshape(grid.shape)/125
    values = jnp.stack([ramp*(c+1) + c+1 for c in range(6)])
    values = values.at[:, 1:3, 1:3, 1:3].set(1.).at[:, 2, 2, 2].set(jnp.arange(2., 8.))

    def edges(inputs, periodic, wall):
        m = apply_material_overrides(
            vacuum, eps_override=Cells(*inputs[:3]) if active != "sigma" else None,
            sigma_override=Cells(*inputs[3:]) if active != "eps" else None)
        realized = realize_components(m, grid, periodic=periodic, high_wall=wall)
        return (*realized.eps_update, *realized.sigma_update)

    for periodic, wall, location in [(CLOSED, CLOSED, POINT), ((True,)*3, CLOSED, (0, 0, 0)),
                                     (CLOSED, (True,)*3, (4, 4, 4))]:
        for c, actual in enumerate(edges(values, periodic, wall)):
            cells = np.asarray(values[c])
            if (c < 3 and active == "sigma") or (c >= 3 and active == "eps"):
                cells = np.full(grid.shape, float(c < 3))
            if any(wall):
                cells = np.pad(cells[:-1, :-1, :-1], 1, mode="edge")[1:, 1:, 1:]
            expected, _ = reference(cells, widths, c % 3, location, periodic)
            np.testing.assert_allclose(actual[location], expected, rtol=4e-7)
    if active == "both":
        def selected(v):
            return jnp.stack([a[POINT] for a in edges(v, CLOSED, CLOSED)])
        jac = jax.jacrev(selected)(values)
        for c, block in enumerate(jac):
            _, weights = reference(np.asarray(values[c]), widths, c % 3, POINT, CLOSED)
            expected = np.zeros_like(block)
            expected[c] = weights
            np.testing.assert_allclose(block, expected, rtol=4e-7, atol=1e-8)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("stamps", ["none", "lumped", "wire"])
def test_identical_fields_and_jvp(graded, stamps):
    if stamps == "none":
        sim = scene(graded)
        pos = (.004,)*3
        sim.add_source(pos, "ez", amplitude_kind="current")
        sim.add_probe(pos, "ez")
        grid = sim._build_realized_grid()
    else:
        sim, grid = _model("graded" if graded else "uniform", wire=stamps == "wire")
    index = jnp.arange(np.prod(grid.shape), dtype=jnp.float32).reshape(grid.shape)
    ramp = index / (np.prod(grid.shape) if stamps == "none" else 2048)

    def solve(x, diagonal):
        eps = x + ramp
        sigma = x*.03 + ramp*.001 if stamps == "none" else eps/32
        return sim.forward(n_steps=8, skip_preflight=True,
                           eps_override=Cells(eps, eps, eps) if diagonal else eps,
                           sigma_override=Cells(sigma, sigma, sigma) if diagonal else sigma).time_series

    def records(diagonal):
        def run(x):
            return solve(x, diagonal)
        return run(2.), *jax.jvp(run, (2.,), (1.,))

    for a, b in zip(records(False), records(True)):
        assert np.any(np.asarray(a) != 0)
        np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))


@pytest.mark.parametrize("lane", ["uniform", "graded"])
@pytest.mark.parametrize("wire", [False, True])
def test_port_stamps_preserve_unrounded_component_volumes(lane, wire):
    sim, grid = _model(lane, wire=wire)
    ramp = jnp.arange(np.prod(grid.shape), dtype=jnp.float32).reshape(grid.shape)/np.prod(grid.shape)
    eps, sigma = 2. + ramp, .06 + ramp*.001
    stamped = _components(sim, dict(eps_override=Cells(eps, eps, eps),
                                    sigma_override=Cells(sigma, sigma, sigma)))
    bare = apply_material_overrides(init_materials(grid.shape), eps_override=eps, sigma_override=sigma)
    reference_edges = realize_components(bare, grid, periodic=CLOSED)
    for volume, expected in [(stamped.eps, reference_edges.eps), (stamped.sigma, reference_edges.sigma)]:
        np.testing.assert_array_equal(volume, expected)


@pytest.mark.parametrize("graded", [False, True])
def test_forward_transforms(graded):
    sim = scene(graded)
    pos = (.004,)*3
    sim.add_source(pos, "ez", waveform=lambda t: 1e-9 + 0*t, amplitude_kind="current")
    sim.add_probe(pos, "ez")
    grid = sim._build_realized_grid()
    one = jnp.ones(grid.shape)

    def solve(params):
        eps, sigma = (Cells(*(one*v for v in values)) for values in (params[:3], params[3:]))
        return sim.forward(n_steps=2, skip_preflight=True, eps_override=eps,
                           sigma_override=sigma).time_series[0, 0]

    p = jnp.array([1., 2.5, 4., .01, .02, .03])
    d = EPS_0*4/grid.dt + .03/2
    expected = 1/d
    np.testing.assert_allclose(solve(p), expected, rtol=1e-6)
    np.testing.assert_allclose(jax.grad(solve)(p),
                               np.array([0, 0, -EPS_0/grid.dt, 0, 0, -.5])/d**2, rtol=2e-6)
    np.testing.assert_allclose(jax.vmap(solve)(jnp.stack((p, 2*p))),
                               [expected, expected/2], rtol=1e-6)


@pytest.mark.parametrize("graded", [False, True])
def test_stamps_radius_drive_and_rlc(graded):
    from rfx.sources.wire_radius import stamp_wire_radius
    grid = scene(graded)._build_realized_grid()
    point = (4, 4, 4)
    a = jnp.ones(grid.shape)
    m = apply_material_overrides(init_materials(grid.shape),
                                 eps_override=Cells(a, 4*a, 10*a),
                                 sigma_override=Cells(.01*a, .02*a, .03*a))
    m = stamp_wire_radius(grid, m, "ez", .00005, [point])
    m = stamp_lumped_eps(m, point, 1., "ey")
    m = stamp_lumped_sigma(m, point, .5, "ex")
    m = m._replace(sigma_film=(None, None, jnp.zeros_like(a).at[point].set(.2)))
    queue = PortSourceQueue()
    for axis in "xyz":
        queue.defer(port_drive_waveform, grid, point, "e"+axis, lambda t: 1.+t*0, 2,
                    sigma_port=.5, unit_field=2.)
    final = with_components(m, grid, periodic=CLOSED)
    for axis, drive, eps, sig in zip("xyz", queue.resolve(final), [1., 5., 10.], [.51, .02, .23]):
        den = EPS_0*eps/grid.dt + sig/2
        np.testing.assert_allclose(drive, 1/den, rtol=5e-7)
        np.testing.assert_allclose(edge_update_denominator(final, point, "e"+axis, grid.dt),
                                   den, rtol=5e-7)
        np.testing.assert_allclose(e_update_material_at(m, point, "e"+axis, grid=grid),
                                   [eps, sig], rtol=5e-7)
    np.testing.assert_allclose(final.components.eps_update[2][5, 4, 4], 12.5)
    np.testing.assert_allclose(final.components.sigma_update[2][5, 4, 4], .03, atol=1e-7)
    view = kernel_materials(final)
    assert view.eps_r_cells_xyz is None and view.sigma_cells_xyz is None
    from rfx.boundaries.electric_coefficient import in_loop_loss, material_loss_operands
    from rfx.stepping.absorber import graded_cpml_operands
    if graded:
        inverse, operands = graded_cpml_operands(final, None, use_cpml=True,
                                                use_debye=False, use_lorentz=False)
        np.testing.assert_allclose([a[point] for a in inverse], [1., .2, .1])
    else:
        operands = material_loss_operands(final)
    loss = in_loop_loss(operands, grid.dt)
    np.testing.assert_allclose([a[point] for a in loss],
                               grid.dt/(2*EPS_0)*np.array([.51, .02/5, .23/10]), rtol=5e-7)
    for name in ("eps_r_cells_xyz", "sigma_cells_xyz"):
        with pytest.raises(ValueError, match="stale"):
            validate_components(final._replace(**{name: None}), periodic=CLOSED)


def test_echo_wavelength_and_conductivity_advisory():
    from rfx.api._gradient_witness import conductivity_gradient_record
    from rfx.realized_placement import cells_per_wavelength
    sim = scene()
    grid = sim._build_realized_grid()
    a = jnp.ones(grid.shape)
    m = apply_material_overrides(init_materials(grid.shape), eps_override=Cells(a, 4*a, 10*a))
    m = stamp_lumped_eps(m, POINT, 100., "ex")
    assert float(realized_echo_bound(grid, m)["n_max"]) == pytest.approx(np.sqrt(10))
    domain = [SimpleNamespace(padding=(0, 0), n_cells=8)]*3
    sizes = [np.full(8, .001)]*3
    assert cells_per_wavelength(sim, sizes, domain, m, None).max_eps_mu == 10

    def advisory(v):
        record, = conductivity_gradient_record(None, Cells(a, a, a*v), None, 10, grid.dt)
        assert record.values["x_min"] == "not evaluated (traced)"
        return v
    jax.eval_shape(advisory, 1.)


@pytest.mark.parametrize("graded", [False, True])
def test_only_z_below_courant(graded):
    sim = scene(graded)
    a = jnp.ones(sim._build_realized_grid().shape)
    with pytest.raises(ValueError, match="cell Courant limit"):
        sim.forward(n_steps=2, skip_preflight=True, eps_override=Cells(4*a, 4*a, .1*a))


def test_only_z_unstable_with_pole():
    from tests.unit.materials.test_pole_stability_admission import _box
    sim = _box(.6, eps_inf=4.)
    a = jnp.ones(sim._build_realized_grid().shape)
    with pytest.raises(ValueError, match="CellComponents Ez .*unstable at this model's time step"):
        sim.forward(n_steps=2, skip_preflight=True, eps_override=Cells(4*a, 4*a, a))


@pytest.mark.parametrize("feature", [
    "adjoint", "distributed", "graded distributed", "subgridding", "UPML", "subpixel_smoothing",
    "conformal PEC", "design_box", "occupancy design_box", "Kottke occupancy",
    "dual_average", "TF/SF", "closed_box", "coaxial port", "waveguide port",
    "Floquet", "microstrip port", "current-moment", "wall loss", "surface-impedance", "Kerr",
])
def test_incompatible_before_preflight(feature, monkeypatch):
    from rfx.boundaries.spec import Boundary
    options = {}
    if feature in ("TF/SF", "closed_box", "waveguide port"):
        options.update(boundary="cpml", cpml_layers=3)
    elif feature == "Floquet":
        options["boundary"] = dict(x="periodic", y="periodic", z="cpml")
    elif feature == "UPML":
        options["boundary"] = "upml"
    elif feature == "conformal PEC":
        options["boundary"] = dict(x=Boundary("pec", "pec", conformal=True), y="pec", z="pec")
    elif feature == "dual_average":
        options["interface_eps"] = "dual_average"
    elif feature == "Kottke occupancy":
        options["pec_occupancy_model"] = "kottke"
    sim = scene(feature in ("dual_average", "graded distributed"), **options)
    a = jnp.zeros(sim._build_realized_grid().shape)
    args = {"sigma_override": Cells(a, a, a)}
    box = ((.002,)*3, (.005,)*3)
    name = feature
    if feature == "adjoint":
        args["gradient"] = "adjoint"
    elif "distributed" in feature:
        args["distributed"] = True
        name = "distributed"
    elif feature == "subgridding":
        sim.add_refinement((.002, .006))
    elif feature == "subpixel_smoothing":
        args["subpixel_smoothing"] = True
    elif "design_box" in feature:
        args["design_box"] = box
        args["design_occupancy_override" if "occupancy" in feature else "design_eps_override"] = a
        name = "design_box"
    elif feature == "Kottke occupancy":
        args["pec_occupancy_override"] = a
    elif feature in ("TF/SF", "closed_box"):
        sim.add_tfsf_source(f0=5e9, margin=2, closed_box=feature == "closed_box")
    elif feature == "coaxial port":
        sim.add_coaxial_port((.004,)*3)
    elif feature == "waveguide port":
        sim.add_waveguide_port(.004, freqs=jnp.array([5e9]))
    elif feature == "Floquet":
        sim.add_floquet_port(.004)
    elif feature == "microstrip port":
        sim.add_msl_port((.004,)*3, width=.002, height=.001)
    elif feature == "current-moment":
        sim.add_current_moment_monitor(*box, block_size=.001, freqs=[5e9])
    elif feature == "wall loss":
        sim.add_wall_loss(sigma_bulk=1e7, f0=5e9, faces="x_lo")
    elif feature == "surface-impedance":
        sim.add_thin_conductor(rfx.Box((.002, .002, .003), (.006, .006, .003)),
                               surface_impedance_f0=5e9)
    elif feature == "Kerr":
        sim.add_material("nonlinear", eps_r=4., chi3=1e-12)
        sim.add(rfx.Box(*box), material="nonlinear")
    monkeypatch.setattr(sim, "_auto_preflight", lambda **kw: pytest.fail("reached preflight"))
    with pytest.raises(rfx.RfxUnsupported, match=f"(?=.*CellComponents)(?=.*{name})"):
        sim.forward(n_steps=2, **args)


@pytest.mark.parametrize("key", ["eps_override", "sigma_override"])
def test_named_inputs_and_shape(key):
    sim = scene()
    a = jnp.ones(sim._build_realized_grid().shape)
    for invalid in [(a, a, a), [a, a, a]]:
        with pytest.raises(ValueError, match=key+".*CellComponents"):
            sim.forward(n_steps=2, **{key: invalid})
    with pytest.raises(ValueError, match=key+r"\.y.*grid.shape"):
        sim.forward(n_steps=2, **{key: Cells(a, a[:-1], a)})


def test_calculator_and_waveguide_section():
    from rfx.boundaries.features import resolve_waveguide_section_medium
    sim = scene()
    grid = sim._build_realized_grid()
    a = jnp.ones(grid.shape)
    for key in ("eps_override", "sigma_override"):
        args = {key: Cells(a, a, a)}
        if key == "eps_override":
            with pytest.raises(rfx.RfxUnsupported, match="compute_msl_s_matrix.*CellComponents"):
                sim.compute_msl_s_matrix(**args)
        with pytest.raises(rfx.RfxUnsupported, match="compute_waveguide_s_matrix.*CellComponents"):
            sim.compute_waveguide_s_matrix(**args)
        m = apply_material_overrides(init_materials(grid.shape), **args)
        with pytest.raises(ValueError, match="waveguide section.*CellComponents"):
            resolve_waveguide_section_medium([object()], grid, m, {}, ())


@pytest.mark.parametrize("mapped", [False, True])
def test_paired_pole_patterns(mapped):
    """Only Ez has gain on the Debye cells, or insufficient epsilon under a pole map."""
    from rfx.materials.debye import DebyePole
    sim = scene(graded=True)
    grid = sim._build_realized_grid()
    a = jnp.ones(grid.shape)
    poles = None
    if mapped:
        poles = [rfx.drude_pole_map(lambda x, y, z: (.7 + x)/grid.dt, 0.)]
    sim.add_material("medium", eps_r=4., debye_poles=[DebyePole(.5, grid.dt)],
                     lorentz_poles=poles)
    sim.add(rfx.Box((.001,)*3, (.007,)*3), material="medium")
    eps = Cells(4*a, 4*a, a if mapped else 4*a)
    sig = Cells(.01*a, .02*a, 0.*a if mapped else -.1*a)
    with pytest.raises(ValueError, match="CellComponents Ez .*unstable at this model's time step"):
        sim.forward(n_steps=2, eps_override=eps, sigma_override=sig, skip_preflight=True)


def test_scalar_readers_cannot_discard_the_cells(tmp_path):
    from rfx.checkpoint import save_materials
    from rfx.core.yee import cell_owned_component_materials
    a = jnp.ones((3, 3, 3))
    m = apply_material_overrides(init_materials(a.shape), sigma_override=Cells(a, 2*a, 3*a))
    with pytest.raises(ValueError, match="CellComponents"):
        cell_owned_component_materials(m)
    with pytest.raises(ValueError, match="CellComponents"):
        save_materials(tmp_path/"cells.h5", m)


@pytest.mark.parametrize("diagonal_eps", [False, True])
def test_mixed_arrays_keep_film_once(diagonal_eps):
    grid = scene()._build_realized_grid()
    a = jnp.ones(grid.shape)
    film = jnp.zeros_like(a).at[POINT].set(.25)
    base = init_materials(a.shape)._replace(sigma_film=(None, film, None))
    m = apply_material_overrides(base,
                                 eps_override=Cells(a, 4*a, 10*a) if diagonal_eps else 4*a,
                                 sigma_override=.1*a if diagonal_eps else Cells(.3*a, .2*a, .1*a))
    c = realize_components(m, grid, periodic=CLOSED)
    np.testing.assert_array_equal([e[POINT] for e in c.eps_update],
                                  [1., 4., 10.] if diagonal_eps else [4.]*3)
    np.testing.assert_allclose([s[POINT] for s in c.sigma_update],
                               [.1, .35, .1] if diagonal_eps else [.3, .45, .1])


@pytest.mark.parametrize("graded", [False, True])
def test_mixed_pole_drive(graded):
    """At the first sample only the implicit Debye term contributes to D0."""
    from rfx.materials.debye import DebyePole
    sim = scene(graded)
    grid = sim._build_realized_grid()
    pos = (.004, .004, .006)
    sim.add_material("medium", eps_r=4., debye_poles=[DebyePole(.5, grid.dt)],
                     lorentz_poles=[rfx.drude_pole(.05/grid.dt, 0.)])
    sim.add(rfx.Box((0.,)*3, (.008,)*3), material="medium")
    for axis in "xyz":
        sim.add_source(pos, "e"+axis, waveform=lambda t: 1e-9+0*t, amplitude_kind="current")
        sim.add_probe(pos, "e"+axis)
    a = jnp.ones(grid.shape)
    eps, sig = np.array([2.5, 4., 10.]), np.array([.01, .02, .03])
    result = sim.forward(n_steps=2, skip_preflight=True,
                         eps_override=Cells(*(a*float(e) for e in eps)),
                         sigma_override=Cells(*(a*float(s) for s in sig)))
    expected = 1/(EPS_0*(eps+.5/3)/grid.dt + sig/2)
    np.testing.assert_allclose(result.time_series[0], expected, rtol=1e-6)


def test_large_stamp_leaves_transverse_volumes_intact():
    from rfx.lumped import LumpedRLCSpec, setup_rlc_materials
    from rfx.sources.wire_radius import stamp_wire_radius
    grid = scene()._build_realized_grid()
    a = jnp.ones(grid.shape, dtype=jnp.float32)
    m = apply_material_overrides(init_materials(grid.shape),
                                 eps_override=Cells(2*a, 3*a, 4*a),
                                 sigma_override=Cells(a, 2*a, 3*a))
    m = setup_rlc_materials(grid, LumpedRLCSpec(position=(.004,)*3, component="ex",
                                               C=1e-6, R=1e-6, topology="parallel"), m)
    point = (4,)*3
    edges = realize_components(m, grid, periodic=CLOSED)
    for axis, expected in [(1, (3., 2.)), (2, (4., 3.))]:
        np.testing.assert_array_equal(
            (edges.eps_update[axis][point], edges.sigma_update[axis][point]), expected)
        np.testing.assert_array_equal(
            e_update_material_at(m, point, "e"+"xyz"[axis], grid=grid), expected)
    np.testing.assert_allclose(edges.eps_update[0][point], 2 + 1e-6/(EPS_0*grid.dx), rtol=1e-7)
    np.testing.assert_allclose(edges.sigma_update[0][point], 1 + 1/(1e-6*grid.dx), rtol=1e-7)
    wire = stamp_wire_radius(grid, m, "ex", .00005, [point])
    np.testing.assert_array_equal(wire.eps_r_lumped[0][4, 5, 4], 2./4)


def test_weak_x64_identical_cells():
    from tests._x64_compat import enable_x64
    with enable_x64():
        sim = scene(graded=True)
        pos = (.004,)*3
        sim.add_source(pos, "ez", waveform=lambda t: 1e-9 + 0*t, amplitude_kind="current")
        sim.add_probe(pos, "ez")
        a = jnp.full(sim._build_realized_grid().shape, 2.3)
        def record(eps):
            return np.asarray(sim.forward(n_steps=8, skip_preflight=True,
                                          eps_override=eps).time_series)
        np.testing.assert_array_equal(record(a).view(np.uint8),
                                      record(Cells(a, a, a)).view(np.uint8))


def test_mixed_component_leaves_keep_floating_buffers():
    from tests._x64_compat import enable_x64
    with enable_x64():
        model = init_materials((2,)*3)
        weak = jnp.full(model.eps_r.shape, 2.3)
        single = jnp.full(model.eps_r.shape, 3., dtype=jnp.float32)
        double = jnp.full(model.eps_r.shape, 4., dtype=jnp.float64)
        cells = Cells(weak, single, double)
        m = apply_material_overrides(model, eps_override=cells, sigma_override=cells)
        for actual in (m.eps_r_cells_xyz, m.sigma_cells_xyz):
            assert all(a is b for a, b in zip(actual, cells))


@pytest.mark.parametrize("diagonal", [False, True])
def test_discrete_cells_use_model_precision_on_graded_edges(diagonal):
    grid = scene(graded=True)._build_realized_grid()
    model = init_materials(grid.shape)
    eps = jnp.full(grid.shape, 2, dtype=jnp.int32)
    sig = jnp.ones(grid.shape, dtype=bool)
    m = apply_material_overrides(model, eps_override=Cells(eps, eps+1, eps+2) if diagonal else eps,
                                 sigma_override=Cells(sig, ~sig, sig) if diagonal else sig)
    edges = realize_components(m, grid, periodic=CLOSED)
    for actual, expected in [(edges.eps_update, [2, 3, 4] if diagonal else [2]*3),
                             (edges.sigma_update, [1, 0, 1] if diagonal else [1]*3)]:
        np.testing.assert_array_equal([a[POINT] for a in actual], expected)
        assert all(a.dtype == model.eps_r.dtype for a in actual)


@pytest.mark.parametrize("graded,decay,feature", [
    (False, False, "kerr_chi3"), (False, True, "kerr_chi3"),
    (False, False, "aniso_eps"), (False, True, "aniso_inv_eps"),
    (True, False, "aniso_eps"), (True, True, "aniso_eps"),
    (False, False, "subpixel_smoothing"), (False, False, "conformal_weights"),
    (False, False, "adjoint"), (False, False, "upml"),
    (True, False, "sheet_impedance"), (True, True, "current_moments"),
    (False, False, "tfsf"), (False, False, "waveguide_ports"),
    (False, False, "design_occupancy"),
])
def test_low_level_component_conflicts(graded, decay, feature):
    from rfx.nonuniform import run_nonuniform, run_nonuniform_until_decay
    grid = scene(graded)._build_realized_grid()
    a = jnp.ones(grid.shape)
    m = apply_material_overrides(init_materials(grid.shape),
                                 **{"sigma_override" if decay else "eps_override": Cells(a, a, a)})
    runners = (run_nonuniform, run_nonuniform_until_decay) if graded else (rfx.run, rfx.run_until_decay)
    args = dict(max_steps=1, check_interval=1) if decay else dict(n_steps=1)
    if feature == "upml":
        args["boundary"] = "upml"
    elif feature == "adjoint":
        args["gradient"] = "adjoint"
    elif feature == "waveguide_ports":
        args[feature] = [SimpleNamespace(normal_axis="x", u_lo=1, u_hi=4, v_lo=1, v_hi=4,
                                         direction="+x")]
    elif feature in ("aniso_eps", "aniso_inv_eps", "conformal_weights"):
        args[feature] = (a, a, a)
    else:
        args[feature] = .1*a if feature == "kerr_chi3" else True
    with pytest.raises(rfx.RfxUnsupported, match=f"(?=.*CellComponents)(?=.*{feature})"):
        runners[decay](grid, m, **args)


@pytest.mark.parametrize("field", ["design_box", "sigma", "eps_r"])
def test_low_level_design_box_rejects_component_cells(field):
    from rfx.simulation import DesignBoxSpec
    grid = scene()._build_realized_grid()
    m = init_materials(grid.shape)
    a = jnp.full((2,)*3, 4.)
    box = DesignBoxSpec((3, 5)*3, a)
    if field == "design_box":
        v = jnp.full(grid.shape, 4.)
        m = apply_material_overrides(m, eps_override=Cells(v, v, v))
    else:
        box = box._replace(**{field: Cells(a, a, a)})
    with pytest.raises(rfx.RfxUnsupported, match=f"(?=.*CellComponents)(?=.*{field})"):
        rfx.run(grid, m, n_steps=1, design_box=box)
