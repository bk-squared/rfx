"""``slab_coefficients`` against the complex Airy solution of a lossy slab at normal incidence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import BoundarySpec
from rfx.grid import C0

EPS_0 = 8.8541878128e-12
EPS_R, SIGMA, THICKNESS = 2.2, 1e-3, 10e-3
FRONT, LENGTH = 75e-3, 160e-3
FACES = (FRONT, FRONT + THICKNESS)
PLANES = {"reflected": FRONT - 40e-3, "near": FRONT - 15e-3, "transmitted": FRONT + THICKNESS + 40e-3}
FREQS = np.linspace(7.4e9, 14e9, 34)


def airy(freqs, eps_r=EPS_R, sigma=SIGMA):
    n = np.sqrt(eps_r - 1j * sigma / (2 * np.pi * freqs * EPS_0))
    k0 = 2 * np.pi * freqs / C0
    delta = k0 * n * THICKNESS
    t = 1 / (np.cos(delta) + .5j * (n + 1 / n) * np.sin(delta))
    return t * np.exp(1j * k0 * THICKNESS), .5j * (1 / n - n) * np.sin(delta) * t


def dispersion_bar(dx):
    """The phase error of the second-order mesh across the slab at the highest frequency, a bound on that of T and R."""
    k = 2 * np.pi * FREQS[-1] / C0 * np.sqrt(EPS_R)
    return k * THICKNESS * (k * dx) ** 2 / 24


def scene(dx, slab, shift=0., direction="+x"):
    sim = rfx.Simulation(freq_max=16e9, domain=(LENGTH, 8 * dx, dx), dx=dx, boundary="cpml", cpml_layers=10,
                         mode="2d_tmz")
    if slab:
        sim.add_material("slab", eps_r=EPS_R, sigma=SIGMA)
        back = FRONT + shift + THICKNESS if shift else round((FRONT + THICKNESS) / dx) * dx
        sim.add(rfx.Box((FRONT + shift, -1., -1.), (back, 1., 1.)), material="slab")
    sim.add_tfsf_source(f0=10.7e9, bandwidth=.9, polarization="ez", direction=direction)
    for name, x in PLANES.items():
        sim.add_dft_plane_probe(axis="x", coordinate=x, component="ez", freqs=jnp.asarray(FREQS), name=name)
        sim.add_probe((x, 4 * dx, 0.), "ez")
    return sim


def side(cell, length):
    """Cells from a slab face outwards: one as wide as the slab's, then growing by at most 1.2 to 1.6 times it."""
    cells = [cell * min(1.2 ** i, 1.6) for i in range(4)]
    count = int(np.ceil((length - sum(cells)) / (1.6 * cell)))
    return np.r_[cells, np.full(count, (length - sum(cells)) / count)]


def graded_scene(dx, slab, shift=0., direction="+x"):
    """The same slab in a cell periodic in y and z, on a mesh graded along x."""
    front, back = side(dx, FRONT), side(dx, LENGTH - FRONT - THICKNESS)
    cells = np.r_[front[::-1], np.full(round(THICKNESS / dx), dx), back]
    across = np.full(4, 1.6 * dx)
    sim = rfx.Simulation(freq_max=16e9, domain=(float(cells.sum()), float(across.sum()), float(across.sum())),
                         dx=float(cells[0]), dx_profile=cells, dy_profile=across, dz_profile=across, cpml_layers=10,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    if slab:
        sim.add_material("slab", eps_r=EPS_R, sigma=SIGMA)
        sim.add(rfx.Box((FRONT, 0., 0.), (FRONT + THICKNESS, *sim._domain[1:])), material="slab")
    sim.add_tfsf_source(f0=10.7e9, bandwidth=.9, polarization="ez", direction=direction)
    for name, x in PLANES.items():
        sim.add_dft_plane_probe(axis="x", coordinate=x, component="ez", freqs=jnp.asarray(FREQS), name=name)
        sim.add_probe((x, 0., 0.), "ez")
    return sim


def mesh(sim):
    return sim._build_nonuniform_grid() if sim._uses_nonuniform_mesh else sim._build_grid()


def coefficients(dx, record=11e-9, shift=0., direction="+x", make=scene, **options):
    runs = []
    for slab in (True, False):
        sim = make(dx, slab, shift, direction)
        steps = int(np.ceil(record / float(mesh(sim).dt)))
        runs.append(sim.run(n_steps=steps, **options))
        assert runs[-1].settling_witness["status"] == "pass", runs[-1].settling_witness["reason"]
    ends = ("reflected", "transmitted") if direction == "+x" else ("transmitted", "reflected")
    out = rfx.slab_coefficients(*runs, reflected=ends[0], transmitted=ends[1], faces=[x + shift for x in FACES])
    return np.asarray(out.transmission), np.asarray(out.reflection)


@pytest.mark.parametrize("make", [scene, graded_scene], ids=["uniform", "graded"])
def test_transmission_and_reflection_converge_to_airy(make):
    t_ref, r_ref = airy(FREQS)
    errors = []
    for dx in (1e-3, .5e-3, .25e-3):
        t, r = coefficients(dx, make=make, subpixel_smoothing=True)
        errors.append((np.max(np.abs(t - t_ref)), np.max(np.abs(r - r_ref))))
    errors = np.array(errors)
    assert np.all(errors[1:] < errors[:-1] / 3) and np.all(errors[-1] < dispersion_bar(dx)), errors
    for got, want in ((t, t_ref), (r, r_ref)):
        read = np.abs(want) > .1
        assert np.max(np.abs(20 * np.log10(np.abs(got[read]) / np.abs(want[read])))) < 2
    delay = [np.polyfit(2 * np.pi * FREQS, -np.unwrap(np.angle(v)), 1)[0] for v in (t, t_ref)]
    assert abs(delay[0] / delay[1] - 1) < .01


def test_smoothing_keeps_the_reflection_phase_of_a_slab_between_nodes():
    r_ref = airy(FREQS)[1]
    errors = [np.max(np.abs(coefficients(dx, shift=.1e-3, subpixel_smoothing=True)[1] - r_ref)) for dx in (1e-3, .5e-3)]
    assert errors[1] < dispersion_bar(.5e-3) and errors[1] < errors[0] / 3, errors


@pytest.mark.parametrize("make", [scene, graded_scene], ids=["uniform", "graded"])
def test_a_wave_that_travels_to_minus_x_gives_the_same_coefficients(make):
    for got, want in zip(coefficients(1e-3, direction="-x", make=make, subpixel_smoothing=True), airy(FREQS)):
        assert np.max(np.abs(got - want)) < dispersion_bar(1e-3)


@pytest.mark.parametrize("make", [scene, graded_scene], ids=["uniform", "graded"])
def test_forward_gradient_with_respect_to_permittivity_matches_airy(make):
    dx, step = .5e-3, 1e-3
    empty, full = make(dx, False), make(dx, True)
    grid = mesh(full)
    steps = int(np.ceil(11e-9 / float(grid.dt)))
    reference = empty.forward(n_steps=steps, skip_preflight=True)
    assemble = full._assemble_materials_nu if make is graded_scene else full._assemble_materials
    eps = assemble(grid)[0].eps_r

    def both(scale):
        out = rfx.slab_coefficients(full.forward(eps_override=jnp.where(eps > 1.5, eps * scale, eps), n_steps=steps,
                                                 skip_preflight=True), reference, faces=FACES, **ENDS)
        return out.transmission, out.reflection

    slopes = jax.jvp(both, (jnp.float32(1.),), (jnp.float32(1.),))[1]
    up, down = (airy(FREQS, EPS_R * (1 + s)) for s in (step, -step))
    for slope, high, low in zip(slopes, up, down):
        want = (high - low) / (2 * step)
        assert np.max(np.abs(np.asarray(slope) - want)) < .02 * np.max(np.abs(want))


@pytest.fixture(scope="module")
def runs():
    return [scene(1e-3, slab).run(n_steps=1500, skip_preflight=True) for slab in (True, False)]


ENDS = {"transmitted": "transmitted", "reflected": "reflected"}
SWAPPED = {"transmitted": "reflected", "reflected": "transmitted"}


def at(run, keep):
    """The run as if its planes had recorded only the frequencies ``keep``."""
    return run._replace(dft_planes={name: p._replace(freqs=p.freqs[keep], accumulator=p.accumulator[keep])
                                    for name, p in run.dft_planes.items()})


def test_the_reflection_does_not_depend_on_where_the_plane_stands(runs):
    """The wavenumber of free space in place of the mesh's would leave a difference of 1e-2."""
    far, near = (rfx.slab_coefficients(*runs, faces=FACES, transmitted="transmitted", reflected=name).reflection
                 for name in ("reflected", "near"))
    assert np.max(np.abs(np.asarray(far - near))) < 2e-3


@pytest.mark.parametrize("change,message", [
    (SWAPPED, "not one plane wave"),
    ({"faces": (.02, .03)}, "not both between the planes"),
    ({"faces": (FRONT, .13)}, "not both between the planes"),
    ({"transmitted": "behind"}, "no DFT plane"),
])
def test_a_wrong_declaration_is_refused(runs, change, message):
    with pytest.raises(ValueError, match=message):
        rfx.slab_coefficients(*runs, **{**ENDS, "faces": FACES, **change})


SHOWN = np.abs(np.sin(2 * np.pi * FREQS / C0 * (PLANES["transmitted"] - PLANES["reflected"])))
"""How much of a returning wave the two planes show; refused below 0.5, the mesh moves it by up to 0.04."""


def test_swapped_planes_are_refused_at_every_single_frequency(runs):
    for i, shown in enumerate(SHOWN):
        one = [at(run, slice(i, i + 1)) for run in runs]
        with pytest.raises(ValueError, match="multiple of half|not one plane wave"):
            rfx.slab_coefficients(*one, faces=FACES, **SWAPPED)
        if shown < .45:
            with pytest.raises(ValueError, match="multiple of half"):
                rfx.slab_coefficients(*one, faces=FACES, **ENDS)
        if shown > .55:
            rfx.slab_coefficients(*one, faces=FACES, **ENDS)


def test_a_returning_wave_in_the_reference_is_refused(runs):
    sample, empty = runs
    first, second = (np.asarray(empty.dft_planes[name].accumulator) for name in ("reflected", "transmitted"))
    echo = {"reflected": .05 * first, "transmitted": .05 * second * (first / second) ** 2}
    empty = empty._replace(dft_planes={name: p._replace(accumulator=p.accumulator + echo.get(name, 0))
                                       for name, p in empty.dft_planes.items()})
    for keep in [slice(None), *(slice(i, i + 1) for i in np.flatnonzero(SHOWN > .55))]:
        with pytest.raises(ValueError, match="not one plane wave"):
            rfx.slab_coefficients(at(sample, keep), at(empty, keep), faces=FACES, **ENDS)


def test_traced_frequencies_are_named_in_the_refusal(runs):
    sample, empty = runs

    def call(freqs):
        planes = {name: p._replace(freqs=freqs) for name, p in sample.dft_planes.items()}
        return rfx.slab_coefficients(sample._replace(dft_planes=planes), empty, faces=FACES, **ENDS).transmission

    with pytest.raises(ValueError, match="frequencies are traced"):
        jax.jit(call)(jnp.asarray(FREQS))


def test_swapped_planes_are_refused_inside_jit(runs):
    slab, reference = runs

    def transmission(ends, planes, empty):
        return rfx.slab_coefficients(slab._replace(dft_planes=planes), reference._replace(dft_planes=empty),
                                     faces=FACES, **ends).transmission

    fields = {name: p.accumulator for name, p in slab.dft_planes.items()}

    def traced(ends, trace_reference):
        def call(values):
            planes = {n: p._replace(accumulator=values[n]) for n, p in slab.dft_planes.items()}
            empty = {n: p._replace(accumulator=p.accumulator + 0 * values[n]) if trace_reference else p
                     for n, p in reference.dft_planes.items()}
            return transmission(ends, planes, empty)
        return np.asarray(jax.jit(call)(fields))

    direct = np.asarray(transmission(ENDS, slab.dft_planes, reference.dft_planes))
    for trace_reference in (False, True):
        assert np.max(np.abs(traced(ENDS, trace_reference) - direct)) < 1e-5
        with pytest.raises(Exception, match="not one plane wave"):
            traced(SWAPPED, trace_reference)
            jax.effects_barrier()


def test_a_mesh_graded_across_the_wave_is_refused():
    cells = np.r_[np.full(6, 1e-3), np.full(4, .5e-3), np.full(6, 1e-3)]
    sim = rfx.Simulation(freq_max=16e9, domain=(LENGTH, 14e-3, 8e-3), dx=1e-3, dy_profile=cells, boundary="cpml",
                         cpml_layers=8)
    sim.add_source((30e-3, 4e-3, 4e-3), "ez")
    for name, x in PLANES.items():
        sim.add_dft_plane_probe(axis="x", coordinate=x, component="ez", freqs=jnp.asarray(FREQS), name=name)
    run = sim.run(n_steps=4, skip_preflight=True)
    with pytest.raises(NotImplementedError, match="equal cells across the wave; those along y"):
        rfx.slab_coefficients(run, run, faces=FACES, **ENDS)


def test_a_reference_on_another_cell_across_the_wave_is_refused():
    """Same nodes along the wave and the same time step, but the two transverse widths are exchanged."""
    def run(y, z):
        sim = rfx.Simulation(freq_max=16e9, domain=(LENGTH, 4 * y, 4 * z), dx=1e-3, cpml_layers=8, dt=1.5e-12,
                             dt_min_cell=1e-3, dy_profile=np.full(4, y), dz_profile=np.full(4, z),
                             boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
        sim.add_source((30e-3, 2 * y, 2 * z), "ez")
        for name, x in PLANES.items():
            sim.add_dft_plane_probe(axis="x", coordinate=x, component="ez", freqs=jnp.asarray(FREQS), name=name)
        return sim.run(n_steps=4, skip_preflight=True)

    with pytest.raises(ValueError, match="different grids"):
        rfx.slab_coefficients(run(1e-3, 1.5e-3), run(1.5e-3, 1e-3), faces=FACES, **ENDS)


def test_a_reference_that_holds_the_slab_is_refused(runs):
    with pytest.raises(ValueError, match="not one plane wave"):
        rfx.slab_coefficients(runs[0], runs[0], faces=FACES, **ENDS)


def test_a_plane_outside_the_total_field_is_refused():
    planes = dict(PLANES)
    try:
        PLANES["reflected"] = 1e-3
        pair = [scene(1e-3, slab).run(n_steps=1500, skip_preflight=True) for slab in (True, False)]
    finally:
        PLANES.update(planes)
    with pytest.raises(ValueError, match="not one plane wave"):
        rfx.slab_coefficients(*pair, faces=FACES, **ENDS)
