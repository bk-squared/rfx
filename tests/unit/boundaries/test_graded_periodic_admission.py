"""Periodic boundary admission on both graded public entries."""
import jax
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from tests.unit.boundaries.graded_periodic_cases import simulation


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_dual_average_periodic_graded_mesh_refuses(entry):
    sim = simulation(True, 20e9, (.012, .012, .012), dx=.001, cpml_layers=0,
                     boundary=BoundarySpec(x="periodic", y="pec", z="pec"),
                     interface_eps="dual_average")
    with pytest.raises(NotImplementedError, match=(
            "interface_eps='dual_average'.*periodic axes 'x'.*"
            "use the default interface_eps on a periodic axis")):
        getattr(sim, entry)(n_steps=1, skip_preflight=True)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("skip_preflight", [False, True])
@pytest.mark.parametrize("axis", list("xyz"))
def test_traced_periodic_profile_refuses(entry, skip_preflight, axis):
    cells = np.full(12, .001)
    cells[[0, -1]] = (.0008, .0012)

    def energy(profile):
        sim = Simulation(20e9, (.012, .012, .012), dx=.001, cpml_layers=0,
                         boundary=BoundarySpec(**{a: "periodic" if a == axis else "pec" for a in "xyz"}),
                         **{f"d{axis}_profile": profile})
        sim.add_probe((.004, .004, .004), "ez")
        return getattr(sim, entry)(n_steps=1, skip_preflight=skip_preflight).time_series.sum()

    with pytest.raises(NotImplementedError, match=(
            f"A traced d{axis}_profile along the periodic axis '{axis}'.*as plain numbers, which may differ")):
        jax.grad(energy)(cells)


@pytest.mark.parametrize("axis", list("xyz"))
def test_unequal_cells_beside_the_seam_need_not_match(axis):
    """Neither end cell of the period has to be ``dx``, nor the two ends equal; the scalar ``dx`` belongs to absorbers."""
    cells = np.array([.0012, .001, .0008, .0008, .001, .0012, .0014])
    sim = Simulation(20e9, tuple(float(cells.sum()) if a == axis else .008 for a in "xyz"), dx=.001, cpml_layers=0,
                     boundary=BoundarySpec(**{a: "periodic" if a == axis else "pec" for a in "xyz"}),
                     **{f"d{axis}_profile": cells})
    grid = sim._build_nonuniform_grid()
    assert grid.periodic_axes == axis
    length = cells.sum()
    np.testing.assert_allclose(np.asarray(getattr(grid, f"inv_d{axis}"), dtype=float),
                               2 / (cells + np.roll(cells, 1)), rtol=2e-7)
    np.testing.assert_allclose(np.asarray(getattr(grid, f"inv_d{axis}_h"), dtype=float), 1 / cells, rtol=2e-7)
    np.testing.assert_array_equal(grid.duals(axis), (cells + np.roll(cells, 1)) / 2)
    nodes = np.r_[0., np.cumsum(cells)]
    places = {-.00069: 0, 0.: 0, .00059: 0, .00061: 1, length - .00069: 0, length - .00071: 6, length: 0,
              length + .00059: 0, nodes[3] + .0004: 3}
    assert {x: grid.index_of(axis, x) for x in places} == places
    for outside in (-.00071, length + .00061):
        with pytest.raises(ValueError, match="outside"):
            grid.index_of(axis, outside)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_a_single_precision_profile_spans_its_period_within_its_rounding(axis):
    """The period the grid keeps is the sum of the cells; a profile that misses the declared length by more is refused."""
    cells = (np.array([1., .7, .6, .45, .6, .75, .9]) * 1e-3).astype(np.float32)

    def grid(length):
        return Simulation(20e9, tuple(length if a == axis else .008 for a in "xyz"), dx=.001, cpml_layers=0,
                          boundary=BoundarySpec(**{a: "periodic" if a == axis else "pec" for a in "xyz"}),
                          snap="declared", **{f"d{axis}_profile": cells})._build_nonuniform_grid()

    assert grid(.005).domain["xyz".index(axis)] == cells.astype(float).sum()
    if axis == "z":
        with pytest.raises(ValueError, match="differs from realized period"):
            grid(.00501)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("skip_preflight", [False, True])
@pytest.mark.parametrize("axis", ["y", "z"])
def test_plane_wave_with_one_periodic_side_axis_on_graded_mesh_refuses(entry, skip_preflight, axis):
    sides = {a: "periodic" if a == axis else "cpml" for a in "yz"}
    sim = Simulation(20e9, (.020, .028, .028), dx=.001, cpml_layers=8, boundary=BoundarySpec(x="cpml", **sides),
                     dx_profile=np.full(20, .001))
    sim.add_tfsf_source(f0=10e9, margin=3)
    with pytest.raises(NotImplementedError, match=f"plane wave with only '{axis}' periodic.*both y and z periodic"):
        getattr(sim, entry)(n_steps=1, skip_preflight=skip_preflight)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("direction,ends", [("+x", ("pec", "cpml")), ("-x", ("cpml", "pmc"))])
def test_a_wall_the_plane_wave_never_meets_refuses(entry, direction, ends):
    sim = Simulation(20e9, (.030, .004, .004), dx=.001, cpml_layers=6, dx_profile=np.full(30, .001),
                     boundary=BoundarySpec(x=Boundary(*ends), y="periodic", z="periodic"))
    sim.add_tfsf_source(f0=10e9, margin=3, direction=direction)
    with pytest.raises(ValueError, match="CPML on the source side"):
        getattr(sim, entry)(n_steps=1, skip_preflight=True)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("direction,ends,bounds", [
    ("+x", ("cpml", "pec"), (9, 36)), ("-x", ("pmc", "cpml"), (0, 27)),
])
def test_periodic_plane_wave_reaches_far_wall(entry, direction, ends, bounds):
    def record(profile):
        sim = Simulation(15e9, (.030, .006, .006), dx=.001, cpml_layers=6, dx_profile=profile,
                         boundary=BoundarySpec(x=Boundary(*ends), y="periodic", z="periodic"))
        sim.add_tfsf_source(f0=8e9, bandwidth=.8, margin=3, direction=direction)
        sim.add_probe((.015, .003, .003), "ez")
        trace = np.asarray(getattr(sim, entry)(n_steps=220).time_series)
        assert sim.tfsf_box_indices() == {"x": bounds}
        return trace

    uniform = record(None)
    peak = np.float32(np.max(np.abs(uniform)))
    assert peak > 0
    np.testing.assert_allclose(record(np.full(30, .001)), uniform, atol=9 * np.spacing(peak), rtol=0)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("skip_preflight", [False, True])
def test_bloch_graded_keeps_existing_refusal(entry, skip_preflight):
    sim = simulation(True, 20e9, (.020, .028, .021), dx=.001, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    sim.add_tfsf_source(f0=10e9, margin=3, angle_deg=20)
    text = (r"TFSF oblique incidence \(angle_deg != 0\) is not yet supported"
            if skip_preflight else "TFSF oblique incidence is not yet supported on a nonuniform mesh")
    with pytest.raises(ValueError, match=text):
        getattr(sim, entry)(n_steps=1, skip_preflight=skip_preflight)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("skip_preflight", [False, True])
def test_multidevice_periodic_keeps_existing_refusal(entry, graded, skip_preflight):
    from tests.contracts.run_forward_census import build_b_periodic
    sim = build_b_periodic("graded" if graded else "uniform")
    kwargs = dict(devices=jax.devices("cpu")[:2], n_steps=1, skip_preflight=skip_preflight)
    assert len(kwargs["devices"]) == 2
    if entry == "forward":
        kwargs["distributed"] = True
    with pytest.raises(NotImplementedError, match="periodic / Bloch boundaries are not supported"):
        getattr(sim, entry)(**kwargs)
