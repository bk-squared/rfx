"""A change of the material over a waveguide port, whole or cell by cell, has the slope of S."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*[Ww]aveguide.*"),
    pytest.mark.filterwarnings("ignore:ring-down settling witness NOT PASSED"),
]


def slow(*values):
    return pytest.param(*values, marks=pytest.mark.slow)


def guide(eps, route, graded=False):
    """With "flux" on cells of 2 mm: on 4 mm the ends' absorber returns 17 % and its own slope is what is seen."""
    cell = .002 if route == "flux" else .004
    widths = np.full(round(.08 / cell), cell)
    middle = len(widths) // 2
    widths[middle - 1:middle + 1] *= .875, 1.125
    sim = Simulation(freq_max=12e9, domain=(.08, .024, .012), dx=cell,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"}, cpml_layers=8,
                     **({"dx_profile": widths} if graded else {}))
    if eps != 1:
        sim.add_material("fill", eps_r=eps)
        sim.add(Box((-1, -1, -1), (1, 1, 1)), material="fill")
    for i, (x, direction) in enumerate(((.016, "+x"), (.064, "-x"))):
        sim.add_waveguide_port(x, direction=direction, name=f"p{i}", f0=9e9, bandwidth=.32,
                               freqs=np.array([8e9, 9e9, 10e9], np.float32),
                               amplitude=0. if i and route == "forward" else 1.,
                               reference_plane=x, ref_offset=2, probe_offset=4)
    shape = sim._build_realized_grid().shape

    def s21(value):
        kw = dict(eps_override=jnp.broadcast_to(jnp.float32(value), shape), n_steps=round(528 * .004 / cell), skip_preflight=True)
        if route == "forward":
            return sim.forward(**kw).waveguide_sparams["p1"].s_driven
        return sim.compute_waveguide_s_matrix(normalize=route, **kw).s_params[1, 0]

    return s21, shape


@pytest.mark.parametrize("eps,route,graded", [
    (1., False, False), slow(4., False, False), (4., "flux", False), slow(4., "flux", True),
    slow(4., "forward", False), slow(4., "forward", True),
])
def test_complex_transmission(eps, route, graded):
    s21, _ = guide(eps, route, graded)
    h = .001 * eps
    fd = (s21(eps + h) - s21(eps - h)) / (2 * h)
    primal, ad = jax.jvp(s21, (eps,), (1.,))
    assert np.all(np.isfinite(fd)) and np.max(np.abs(fd)) > 0
    np.testing.assert_allclose(ad, fd, atol=.01 * np.max(np.abs(fd)), rtol=0)
    np.testing.assert_allclose(primal, s21(eps), atol=1e-4 * np.max(np.abs(primal)), rtol=0)


def test_transforms():
    s21, _ = guide(4., "forward")

    def measured(x):
        y = s21(x)
        return jnp.stack((y.real, y.imag))

    directions = jnp.array([1., -2.])
    tangent, negative = jax.vmap(lambda t: jax.jvp(measured, (4.,), (t,))[1])(directions)
    np.testing.assert_allclose(negative, -2 * tangent, atol=1e-5)
    for jacobian in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jacobian(measured)(4.), tangent, atol=1e-4 * np.max(np.abs(tangent)))
    np.testing.assert_allclose(jax.grad(lambda x: measured(x).sum())(4.), tangent.sum(), rtol=1e-4)
    np.testing.assert_allclose(jax.jit(jax.grad(lambda x: measured(x).sum()))(4.), tangent.sum(), rtol=1e-4)
    with pytest.raises(Exception, match="waveguide_port_medium_second_derivative"):
        jax.hessian(lambda x: measured(x).sum())(4.)


def test_backward_through_the_reference_guide():
    s21, _ = guide(4., "flux")

    def phase(x):
        return jnp.angle(s21(x)[1])

    slope = jax.jvp(phase, (4.,), (1.,))[1]
    np.testing.assert_allclose(jax.grad(phase)(4.), slope, rtol=1e-3)


def test_the_medium_of_the_run():
    """An override may put another fill over the ports than the drawn one; a compiled call has to know it before."""
    s21, _ = guide(4., False)
    h = .003
    difference = (s21(3. + h) - s21(3. - h)) / (2 * h)
    slope = jax.jvp(s21, (3.,), (1.,))[1]
    np.testing.assert_allclose(slope, difference, atol=.01 * np.max(np.abs(difference)), rtol=0)
    with pytest.raises(Exception, match="traced override over the segment.*draw the medium of the run"):
        jax.block_until_ready(jax.jit(s21)(3.))


MM = 1e-3


def section(ports, planes=(None, None), *, eps=2.25, insert=None, wall=None, graded=False, mode="TE", driven=(1., 1.),
            widths=None, probe=3, **port):
    """A 20 mm guide in float64. ``ports`` and ``planes`` are in mm."""
    height, f0, width, bins = (4, 9.5e9, .3, [9e9, 10e9]) if mode == "TE" else (16, 15.5e9, .12, [15e9, 16e9])
    boundary, options = dict(x="cpml", y="pec", z="pec"), {}
    if wall:
        boundary = BoundarySpec(x="cpml", y=Boundary(lo="pec", hi="pec", conformal=True), z="pec")
        options["snap"] = "declared"
    if graded:
        cells = np.full(46, 2 * MM)
        cells[20:26] *= .8, 1.2, 1.15, .85, 1.1, .9
        if graded == "lead":
            cells[4:14] *= np.tile([.85, 1.15], 5)
            cells[32:42] *= np.tile([1.15, .85], 5)
        options["dx_profile"] = cells
    sim = Simulation(domain=(92 * MM, (wall or 20) * MM, height * MM), dx=2 * MM, cpml_layers=8, precision="float64",
                     freq_max=15e9 if mode == "TE" else 20e9, boundary=boundary, **options)
    if eps != 1.:
        sim.add_material("fill", eps_r=eps)
        sim.add(Box((-1, -1, -1), (1, 1, 1)), material="fill")
    if insert is not None:
        sim.add_material("insert", eps_r=insert)
        sim.add(Box((40 * MM, -1, -1), (52 * MM, 1, 1)), material="insert")
    for x, plane, amplitude, direction, band in zip(ports, planes, driven, ("+x", "-x"), widths or (width, width)):
        sim.add_waveguide_port(x * MM, direction=direction, name=direction, mode=(1, 0) if mode == "TE" else (1, 1),
                               mode_type=mode, f0=f0, bandwidth=band, freqs=np.array(bins), ref_offset=2,
                               probe_offset=probe, amplitude=amplitude,
                               reference_plane=None if plane is None else plane * MM, **port)
    return sim


def matrix(sim, route, steps=1200, **overrides):
    if route == "forward":
        found = sim.forward(n_steps=steps, skip_preflight=True, **overrides).waveguide_sparams
        return jnp.stack([found[name].s_driven for name in ("+x", "-x")])
    return sim.compute_waveguide_s_matrix(normalize=route, n_steps=steps, skip_preflight=True, **overrides).s_params


@pytest.mark.parametrize("name,route,mode,options", [
    ("eps_override", False, "TE", {}), ("eps_override", "flux", "TE", dict(graded=True)),
    ("sigma_override", "flux", "TE", dict(wall=19)),
    slow("eps_override", "flux", "TE", {}), slow("eps_override", False, "TM", {}),
    slow("sigma_override", False, "TE", {}), slow("sigma_override", "flux", "TE", {}),
    slow("sigma_override", False, "TM", {}), slow("sigma_override", "flux", "TM", dict(wall=19)),
    slow("eps_override", False, "TE", dict(wall=19)), slow("eps_override", "flux", "TE", dict(wall=19)),
    slow("eps_override", False, "TM", dict(wall=19)),
    slow("mu_r_override", "forward", "TE", {}), slow("mu_r_override", "forward", "TM", {}),
])
def test_every_cell_over_a_port(name, route, mode, options):
    """Random cells over the ports, against runs whose ports stand 8 mm further out, where a real change is allowed."""
    steps = 1200 if mode == "TE" else 1500
    options = dict(options, mode=mode, driven=(1., 0.) if route == "forward" else (1., 1.))
    with jax.enable_x64():
        over = section((28, 64), **options)
        shape = over._build_realized_grid().shape
        first, last = (shape[0] - 47) // 2 + 14, (shape[0] - 47) // 2 + 32
        over_ports = [first, first + 1, first + 2, last - 2, *([] if "wall" in options else [last - 1])]
        cells = np.zeros(shape)
        cells[over_ports] = np.random.default_rng(3).uniform(size=(len(over_ports), *shape[1:]))
        base = {"eps_override": 2.25, "sigma_override": 0., "mu_r_override": 1.}[name]
        scale = .1 if name == "sigma_override" else 1.

        def solve(sim, change):
            return matrix(sim, route, steps, **{name: base + scale * change * jnp.asarray(cells)})

        value, slope = jax.jvp(lambda change: solve(over, change), (0.,), (1.,))
        outside, h = section((20, 72), (28, 64), **options), 1e-3
        low = -h if name != "sigma_override" else 0.
        middle = (low + h) / 2
        difference = (solve(outside, h) - solve(outside, low)) / (h - low)
        if middle:
            difference = 2 * (solve(outside, middle) - solve(outside, low)) / (middle - low) - difference
    np.testing.assert_allclose(slope, difference, rtol=0, atol=2e-4 * np.max(np.abs(difference)))


@pytest.mark.parametrize("route,planes,length", [
    (False, (40, 52), 12), slow("flux", (40, 52), 12), slow(False, (None, None), 36), slow("flux", (None, None), 36)])
def test_loss_over_an_empty_guide(route, planes, length):
    """d ln|S21| / d sigma is -omega mu0 L / (2 beta) of the mesh's own mode, for the reported length L."""
    with jax.enable_x64():
        sim = section((28, 64), planes, eps=1.)
        ones = jnp.ones(sim._build_grid().shape)
        dt = float(sim._build_grid().dt)
        value, slope = jax.jvp(lambda x: matrix(sim, route, sigma_override=x * ones)[1, 0], (0.,), (1.,))
    omega, cell = 2 * np.pi * np.array([9e9, 10e9]), 2 * MM
    w = 2 / dt * np.sin(omega * dt / 2)
    across = (2 / cell * np.sin(np.pi / 20)) ** 2
    phase = 2 * np.arcsin(cell / 2 * np.sqrt((w / 299792458.) ** 2 - across))
    exact = -w * np.cos(omega * dt / 2) * 4e-7 * np.pi * cell ** 2 / (2 * np.sin(phase)) * length / 2
    np.testing.assert_allclose((slope / value).real, exact, rtol=2e-3)


@pytest.mark.parametrize("eps,wall", [(1., 19), slow(1., None), slow(2.25, None), slow(2.25, 19)])
def test_no_loss_by_a_permittivity(eps, wall):
    """The size of a power ratio does not follow a change of the whole guide's fill."""
    with jax.enable_x64():
        sim = section((28, 64), eps=eps, wall=wall)
        ones = jnp.ones(sim._build_realized_grid().shape)
        size, slope = jax.jvp(lambda x: jnp.abs(matrix(sim, "flux", 2400, eps_override=eps + x * ones)[1, 0]),
                              (0.,), (1.,))
    np.testing.assert_allclose(size, 1., atol=1e-4)
    np.testing.assert_allclose(slope, 0., atol=2e-3)


def layer(sim, cells):
    """Ones in whole cell layers of the guide, by the number of the layer from its lower end."""
    shape = sim._build_realized_grid().shape
    return jnp.zeros(shape).at[(shape[0] - 47) // 2 + np.asarray(cells)].set(1.)


@pytest.mark.parametrize("route", ["forward", slow(False), slow("flux")])
def test_a_plane_further_in_changes_no_slope(route):
    """``reference_plane`` moves the phase of S. The cells before it keep their slope in S, at a probe and in a flux."""
    from rfx import flux_spectrum
    with jax.enable_x64():
        def readings(planes, change, cells):
            sim = section((28, 64), planes, eps=1., insert=4., driven=(1., 0.) if route == "forward" else (1., 1.))
            base = 1. + 3. * layer(sim, range(20, 26))
            override = dict(eps_override=base + change * layer(sim, cells))
            if route != "forward":
                return dict(s=jnp.abs(matrix(sim, route, **override)))
            sim.add_probe((56 * MM, 10 * MM, 2 * MM), component="ez")
            sim.add_flux_monitor(axis="x", coordinate=56 * MM, freqs=np.array([9e9]), name="flux")
            run = sim.forward(n_steps=1200, skip_preflight=True, **override)
            return dict(s=jnp.stack([jnp.abs(run.waveguide_sparams[name].s_driven) for name in ("+x", "-x")]),
                        probe=run.time_series[:, 0], flux=flux_spectrum(run.flux_monitors["flux"]))

        slope = jax.jvp(lambda x: readings((38, None), x, (18,)), (0.,), (1.,))[1]
        ends = [readings((None, None), x, (18,)) for x in (1e-3, -1e-3)]
        for name, value in slope.items():
            difference = (ends[0][name] - ends[1][name]) / 2e-3
            np.testing.assert_allclose(value, difference, rtol=0, atol=1e-5 * np.max(np.abs(difference)), err_msg=name)


@pytest.mark.parametrize("name,part,cell", [("-x", "s_driven", 29), ("+x", "s21", 17)])
def test_slope_beside_a_plane_is_that_of_the_value(name, part, cell):
    """A concrete run accepts a change in the cell just outside a plane's section and splits for the declared fill."""
    with jax.enable_x64():
        sim = section((28, 64), eps=2.25, insert=4., driven=(1., 0.), probe=4)
        base, change = 2.25 + 1.75 * layer(sim, range(20, 26)), layer(sim, (cell,))

        def read(x):
            run = sim.forward(n_steps=1200, skip_preflight=True, eps_override=base + x * change)
            return getattr(run.waveguide_sparams[name], part)

        difference = (read(1e-3) - read(-1e-3)) / 2e-3
        slope = jax.jvp(read, (0.,), (1.,))[1]
    np.testing.assert_allclose(slope, difference, rtol=0, atol=1e-5 * np.max(np.abs(difference)))


def test_two_ports_with_unequal_pulses():
    """The wave a port launches follows its own pulse, also after the timing of the first is copied to the second."""
    with jax.enable_x64():
        sim = section((28, 64), widths=(.3, .5))
        ones = jnp.ones(sim._build_grid().shape)
        size, slope = jax.jvp(lambda x: jnp.abs(matrix(sim, "flux", 2400, eps_override=2.25 + x * ones)), (0.,), (1.,))
    for a, b in ((0, 1), (1, 0)):
        np.testing.assert_allclose(size[a, b], 1., atol=1e-4)
        np.testing.assert_allclose(slope[a, b], 0., atol=2e-3)


def test_unequal_cells_behind_the_source():
    """The whole fill changed on a guide whose cells behind the sources differ from those the waves are read on."""
    with jax.enable_x64():
        def solve(eps, change=None):
            sim = section((28, 64), eps=eps, insert=4., graded="lead", driven=(1., 0.))
            if change is None:
                return matrix(sim, "forward")
            body = layer(sim, range(20, 26))
            return matrix(sim, "forward", eps_override=eps * (1 - body) + 4. * body + change * (1 - body))

        slope = jax.jvp(lambda x: solve(2.25, x), (0.,), (1.,))[1]
        difference = (solve(2.251) - solve(2.249)) / 2e-3
    np.testing.assert_allclose(slope, difference, rtol=0, atol=1e-5 * np.max(np.abs(difference)))


@pytest.mark.parametrize("route", ["forward", slow(False), slow("flux")])
@pytest.mark.parametrize("wrap", [lambda f: f, slow(lambda f: lambda x: jax.vmap(f)(jnp.array([x, x]))[1])],
                         ids=["plain", "vmap"])
def test_vacuum_put_over_a_drawn_fill(route, wrap):
    with jax.enable_x64():
        sim = section((28, 64), driven=(1., 0.) if route == "forward" else (1., 1.))
        slab = layer(sim, range(20, 26))

        def size(eps):
            return jnp.abs(matrix(sim, route, eps_override=1. + eps * slab)[1].reshape(-1)[0])

        slope, h = wrap(jax.grad(size))(2.), 1e-3
        np.testing.assert_allclose(slope, (size(2. + h) - size(2. - h)) / (2 * h), rtol=1e-5)


@pytest.mark.parametrize("drawn,fill", [(2.25, 3.), slow(1., 2.25), slow(2.25, 1.)])
def test_graded_flux_with_another_fill_than_the_drawn_one(drawn, fill):
    """The reference guide holds the fill of the run, so value and slope are those of the plain call."""
    with jax.enable_x64():
        sim = section((28, 64), eps=drawn, graded=True)
        slab = layer(sim, range(20, 26))

        def sizes(eps):
            return jnp.abs(matrix(sim, "flux", eps_override=fill + (eps - fill) * slab)[:, 0, 0])

        value, slope = jax.jvp(sizes, (4.,), (1.,))
        h = 1e-3
        difference = (sizes(4. + h) - sizes(4. - h)) / (2 * h)
        np.testing.assert_allclose(value, sizes(4.), rtol=0, atol=1e-6)
        np.testing.assert_allclose(slope, difference, rtol=0, atol=1e-5 * np.max(np.abs(difference)))


@pytest.mark.parametrize("graded", [False, True])
def test_two_modes_per_port_are_refused_by_name(graded):
    from rfx.errors import RfxUnsupported
    sim = section((28, 64), eps=1., graded=graded, mode="TM", driven=(1., 0.), n_modes=2)
    with jax.enable_x64(), pytest.raises(RfxUnsupported, match="one mode per waveguide port"):
        jax.grad(lambda x: jnp.sum(sim.forward(n_steps=20, skip_preflight=True, eps_override=jnp.full(
            sim._build_realized_grid().shape, x)).time_series))(1.)


@pytest.mark.parametrize("mode", ["TE", "TM"])
def test_flux_slope_of_a_matched_guide_with_the_analytic_profile(mode):
    """The size of S21 is one whatever the fill, also for a source that is not one-way on the mesh."""
    with jax.enable_x64():
        sim = section((28, 64), eps=1., mode=mode, mode_profile="analytic")
        shape = sim._build_realized_grid().shape
        size, slope = jax.jvp(lambda x: jnp.abs(matrix(sim, "flux", 1500, eps_override=jnp.full(shape, x))[1, 0]),
                              (1.,), (1.,))
        np.testing.assert_allclose(size, 1., atol=1e-3)
        np.testing.assert_allclose(slope, 0., atol=1e-3)


def test_probe_slope_with_the_analytic_profile():
    """Its source follows the dispersion of the continuum, and so does the slope of the source."""
    with jax.enable_x64():
        sim = section((28, 64), eps=1., insert=4., driven=(1., 0.), mode_profile="analytic")
        sim.add_probe((56 * MM, 10 * MM, 2 * MM), component="ez")
        slab = layer(sim, range(20, 26))

        def record(eps):
            return sim.forward(n_steps=900, skip_preflight=True, eps_override=eps + 3. * slab).time_series

        slope, h = jax.jvp(record, (2.25,), (1.,))[1], 1e-3
        difference = (record(2.25 + h) - record(2.25 - h)) / (2 * h)
        np.testing.assert_allclose(slope, difference, rtol=0, atol=2e-5 * np.max(np.abs(difference)))


@pytest.mark.parametrize("route,graded", [("forward", False), slow(False, False), slow("flux", False),
                                          slow("forward", True), slow("flux", True)])
def test_derivative_of_a_batch_over_another_fill_than_the_drawn_one(route, graded):
    with jax.enable_x64():
        sim = section((28, 64), driven=(1., 0.) if route == "forward" else (1., 1.), graded=graded)
        slab = layer(sim, range(20, 26))

        def size(eps):
            return jnp.abs(matrix(sim, route, 700, eps_override=1. + (eps - 1.) * slab)[1].reshape(-1)[0])

        points, h = jnp.array([4., 3.5]), 1e-3
        difference = [(size(x + h) - size(x - h)) / (2 * h) for x in points]
        slope = jax.grad(lambda x: jnp.sum(jax.vmap(size)(x)))(points)
        np.testing.assert_allclose(slope, difference, rtol=1e-5)
        with pytest.raises(Exception, match="solved for the medium of its first entry"):
            jax.vmap(lambda fill: matrix(sim, route, 20, eps_override=fill + slab))(jnp.array([1., 2.25]))


@pytest.mark.parametrize("route", [False, "flux", "forward"])
def test_compiled_call_keeps_the_drawn_fill(route):
    """A design between the ports compiles; another fill over the ports gives no value in any compiled form."""
    import warnings
    with jax.enable_x64():
        sim = section((28, 64), driven=(1., 0.) if route == "forward" else (1., 1.))
        slab = layer(sim, range(20, 26))

        def size(eps, fill):
            return jnp.abs(matrix(sim, route, eps_override=fill + (eps - fill) * slab)[1].reshape(-1)[0])

        h, slope = 1e-3, jax.grad(size)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compiled = jax.jit(slope)(4., 2.25)
        assert not [w for w in caught if "override" in str(w.message) or "drawn" in str(w.message)]
        np.testing.assert_allclose(compiled, (size(4. + h, 2.25) - size(4. - h, 2.25)) / (2 * h), rtol=1e-5)
        batch = jnp.array([4., 4.1])
        for call in (lambda: jax.jit(size)(4., 1.), lambda: jax.jit(slope)(4., 1.),
                     lambda: jax.jit(jax.vmap(slope, (0, None)))(batch, 1.),
                     lambda: jax.vmap(jax.jit(slope), (0, None))(batch, 1.),
                     lambda: jax.vmap(slope)(batch, jnp.array([2.25, 1.]))):
            with pytest.raises(Exception, match="traced override over the segment"):
                jax.block_until_ready(call())


def test_material_number_over_the_ports():
    """The permittivity the guide is drawn with, traced."""
    with jax.enable_x64():
        def size(eps):
            return jnp.abs(matrix(section((28, 64), eps=eps, insert=4., driven=(1., 0.)), "forward")[1, 0])

        slope, h = jax.grad(size)(2.25), 1e-3
        np.testing.assert_allclose(slope, (size(2.25 + h) - size(2.25 - h)) / (2 * h), rtol=1e-5)


@pytest.mark.parametrize("graded,eps,mu", [(True, 2.25, 1.), slow(True, 1., 1.5), slow(False, 2.25, 1.)])
def test_permeability_over_the_ports(graded, eps, mu):
    """``mu_r_override`` of the whole guide, ports included, on both meshes."""
    with jax.enable_x64():
        sim = section((28, 64), eps=eps, insert=4., driven=(1., 0.), graded="lead" if graded else False)
        shape = sim._build_realized_grid().shape

        def scattering(value):
            return matrix(sim, "forward", 900, mu_r_override=jnp.full(shape, value))

        value, slope = jax.jvp(scattering, (mu,), (1.,))
        h = 2.5e-4
        difference = (scattering(mu + h) - scattering(mu - h)) / (2 * h)
        np.testing.assert_allclose(value, scattering(mu), rtol=0, atol=1e-9)
        np.testing.assert_allclose(slope, difference, rtol=0, atol=1e-5 * np.max(np.abs(difference)))


@pytest.mark.parametrize("route", [False, slow("flux"), slow("forward")])
def test_insert_with_a_traced_permittivity(route):
    """The material number of a drawn body between empty ports."""
    with jax.enable_x64():
        def size(eps):
            return jnp.abs(matrix(section((28, 64), eps=1., insert=eps, driven=(1., 0.) if route == "forward" else (
                1., 1.)), route)[1].reshape(-1)[0])

        slope, h = jax.grad(size)(3.), 1e-3
        np.testing.assert_allclose(slope, (size(3. + h) - size(3. - h)) / (2 * h), rtol=1e-5)


@pytest.mark.parametrize("graded", [False, slow(True)])
def test_occupancy_between_the_ports_of_a_drawn_fill(graded):
    """A traced metal occupancy leaves the drawn fill known: the port takes it, and S has the slope of its value."""
    with jax.enable_x64():
        sim = section((28, 64), driven=(1., 0.), graded=graded)
        cells = layer(sim, (22, 23))

        def scattering(amount):
            return matrix(sim, "forward", 700, pec_occupancy_override=amount * cells)

        value, slope = jax.jvp(scattering, (.01,), (1.,))
        plain, h = scattering(.01), 1e-4
        difference = (scattering(.01 + h) - scattering(.01 - h)) / (2 * h)
        np.testing.assert_allclose(value, plain, rtol=0, atol=1e-9)
        np.testing.assert_allclose(jax.jit(scattering)(.01), plain, rtol=0, atol=1e-9)
        np.testing.assert_allclose(slope, difference, rtol=0, atol=1e-5 * np.max(np.abs(difference)))


def test_insert_beside_a_conformal_wall():
    with jax.enable_x64():
        sim = section((28, 64), eps=1., wall=19)
        slab = jnp.zeros(sim._build_grid().shape).at[8 + 20:8 + 26].set(1.)

        def size(eps):
            return jnp.abs(matrix(sim, "flux", eps_override=1. + eps * slab)[1, 0, 0])

        slope, h = jax.grad(size)(2.), 1e-3
        np.testing.assert_allclose(slope, (size(2. + h) - size(2. - h)) / (2 * h), rtol=1e-5)


@pytest.mark.parametrize("second", [jax.hessian, slow(lambda f: jax.grad(jax.grad(f)))],
                         ids=["forward over reverse", "reverse over reverse"])
def test_second_derivative(second):
    """Right for a body between the ports, refused by name where the port section changes."""
    with jax.enable_x64():
        sim = section((28, 64), eps=1.)
        shape = sim._build_grid().shape
        slab = jnp.zeros(shape).at[8 + 20:8 + 26].set(1.)

        def size(eps, cells=slab):
            return jnp.abs(matrix(sim, False, eps_override=1. + eps * cells)[1, 0, 0])

        h = 1e-2
        np.testing.assert_allclose(second(size)(2.), (size(2. + h) - 2 * size(2.) + size(2. - h)) / h ** 2, rtol=1e-3)
        with pytest.raises(Exception, match="waveguide_port_medium_second_derivative"):
            second(lambda x: size(x, jnp.ones(shape)))(0.)


@pytest.mark.slow
@pytest.mark.parametrize("route", [False, "flux"])
def test_mixed_second_derivative(route):
    """By a body between the ports and by the port section: the section's slope for a changed body."""
    with jax.enable_x64():
        sim = section((28, 64), eps=1.)
        shape = sim._build_grid().shape
        slab = jnp.zeros(shape).at[8 + 20:8 + 26].set(1.)

        def by_section(eps):
            def size(x):
                return jnp.abs(matrix(sim, route, eps_override=1. + eps * slab + x * (1. - slab))[1, 0, 0])
            return jax.jvp(size, (0.,), (1.,))[1]

        h = 1e-3
        np.testing.assert_allclose(jax.jvp(by_section, (2.,), (1.,))[1],
                                   (by_section(2. + h) - by_section(2. - h)) / (2 * h), rtol=1e-4)
