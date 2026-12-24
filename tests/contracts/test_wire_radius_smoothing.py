"""A wire-port radius with subpixel smoothing: admitted where the stamped edges stay plain.

The radius model stamps a quarter-area permittivity, computed from the plain
edge permittivity, on the four E edges beside the pin, and a permeability
correction on the four H edges around it. Smoothing is admitted with it only
where every stamped E edge (driven edges included) steps with the plain
operand; elsewhere the combination is refused by name before any step.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation, SnapshotSpec, Sphere
from tests.unit.ports.test_wire_port_radius import HEIGHT, _plates


D = .5e-3
LENGTH = 8e-3
FREQS = np.array([8e9, 11.3e9, 14e9])
FIELDS = ("ez", "hx", "hy")


def _filled(lane):
    """The plate fixture filled with one εr 4 Box beyond every face of the domain."""
    sim = _plates(D, lane)
    sim.add_material("fill", eps_r=4.)
    sim.add(Box((-LENGTH, -LENGTH, -HEIGHT), (2*LENGTH, 2*LENGTH, 2*HEIGHT)), material="fill")
    return sim


def _solve(lane, entry, smoothing):
    sim = _filled(lane)
    grid = sim._build_realized_grid()
    options = dict(n_steps=int(np.ceil(.65e-9/grid.dt)), skip_preflight=True,
                   subpixel_smoothing=smoothing,
                   snapshot=SnapshotSpec(interval=1, components=FIELDS))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if entry == "run":
            result = sim.run(compute_s_params=True, s_param_freqs=FREQS, **options)
        else:
            result = sim.forward(port_s11_freqs=FREQS, checkpoint=False, **options)
    return (np.asarray(result.s_params),
            {name: np.asarray(result.snapshots[name]) for name in FIELDS})


@pytest.mark.parametrize("smoothing", (True, "full_tensor"))
@pytest.mark.parametrize("entry", ("run", "forward"))
@pytest.mark.parametrize("lane", ("uniform", "graded"))
def test_smoothing_that_changes_no_material_changes_no_port_result(lane, entry, smoothing):
    """Every edge of a homogeneous fill keeps its plain permittivity under smoothing,
    so the radius port's S and every step's fields are those of the unsmoothed run."""
    plain_s, plain_fields = _solve(lane, entry, False)
    smooth_s, smooth_fields = _solve(lane, entry, smoothing)
    peak = np.max(np.abs(plain_s))
    assert peak > 0
    assert smooth_s.shape == plain_s.shape
    np.testing.assert_allclose(smooth_s, plain_s, rtol=0, atol=1e-4*peak)
    for name in FIELDS:
        reference = plain_fields[name]
        field_peak = np.max(np.abs(reference))
        assert field_peak > 0, name
        assert smooth_fields[name].shape == reference.shape, name
        difference = np.max(np.abs(smooth_fields[name] - reference))
        assert difference <= 9*np.spacing(np.float32(field_peak)), (name, difference, field_peak)


def _sheets_on_slab(smoothing):
    """Two PEC sheets on a dielectric slab, joined by a radius wire port, on their
    edge-aware graded mesh; the slab's x and y faces lie on the lower sheet's free
    edges, 0.35 cell off a node, and every cell is 0.8 mm."""
    from rfx.mesh_edges import edge_aware_profiles
    d, length, h, a = .8e-3, 40.56e-3, 1.6e-3, 12e-3
    c = round((length/2 + a)/d)*d
    lower = Box((c - length/2, c - length/2, a), (c + length/2, c + length/2, a))
    upper = Box((c - 7.48e-3, c - 11.48e-3, a + h), (c + 7.48e-3, c + 11.48e-3, a + h))
    slab = Box((c - length/2, c - length/2, a), (c + length/2, c + length/2, a + h))
    domain = (2*c, 2*c, 2*a + h)
    profiles = edge_aware_profiles(domain, d, sheets=[lower, upper], solids=[slab], axes="xy")
    sim = Simulation(freq_max=10e9, domain=domain, dx=d, boundary="cpml", **profiles)
    sim.add_material("dielectric", eps_r=4.4)
    sim.add(slab, material="dielectric")
    sim.add_thin_conductor(lower)
    sim.add_thin_conductor(upper)
    sim.add_port((c, c - 4e-3, a), "ez", extent=h, radius=.1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sim.run(n_steps=1, compute_s_params=False, skip_preflight=True,
                         subpixel_smoothing=smoothing)
    table = result.realized_geometry.realization_table
    findings = [f for f in table.findings
                if getattr(f, "code", None) == "realization" and getattr(f, "loc", None) == "geometry[0]"]
    return table.row("geometry[0]"), findings


def test_smoothed_slab_is_judged_per_axis_with_the_radius_port():
    """With smoothing the slab's filled extent along x and y is within 1 % of the drawing
    and no realization finding names it; its cell mask alone ends 0.35 cell (0.28 mm)
    inside each x and y face, 1.38 % short of the drawing on each axis."""
    smoothed, findings = _sheets_on_slab(True)
    assert smoothed.filled_extents_m is not None
    judged = [a for a in smoothed.axes if a.axis in ("x", "y")]
    assert len(judged) == 2
    for axis in judged:
        filled = smoothed.filled_extents_m["xyz".index(axis.axis)]
        miss = filled/axis.declared_span_m - 1
        assert abs(miss) <= .01, (axis.axis, filled, axis.declared_span_m)
    assert findings == []
    mask, mask_findings = _sheets_on_slab(False)
    assert mask.filled_extents_m is None
    misses = {a.axis: a.miss_percent for a in mask.axes}
    assert misses["x"] < -1, misses
    assert misses["y"] < -1, misses
    assert mask_findings


def _refusing(setup):
    def admitted(*args, **kwargs):
        setup(*args, **kwargs)
        pytest.fail("step setup admitted the radius")

    return admitted


def _stop_before_steps(monkeypatch):
    from rfx.stepping import graded_loop, uniform_loop

    monkeypatch.setattr(uniform_loop, "_build_step_setup",
                        _refusing(uniform_loop._build_step_setup))
    monkeypatch.setattr(graded_loop, "_build_nu_scan", _refusing(graded_loop._build_nu_scan))


@pytest.mark.parametrize("lane", ("uniform", "graded"))
def test_smoothed_face_on_the_stencil_is_refused(lane, monkeypatch):
    """A face 0.15 mm beyond the pin's +x neighbour edge: smoothing fills that edge
    to 0.2 where its plain edge mean is half filled."""
    sim = _plates(D, lane)
    sim.add_material("block", eps_r=4.)
    sim.add(Box((4.65e-3, 2e-3, 0.), (6e-3, 6e-3, HEIGHT)), material="block")
    _stop_before_steps(monkeypatch)
    with pytest.raises(NotImplementedError,
                       match=r"wire-port radius at port\[0\]: subpixel smoothing gives stamped ez "
                             r"edge \(\d+, \d+, \d+\) the permittivity \S+, while the radius stamp "
                             r"assumes the plain \S+\. Move the pin at least one averaging cell"):
        sim.run(n_steps=1, skip_preflight=True, compute_s_params=False, subpixel_smoothing=True)


@pytest.mark.parametrize("lane", ("uniform", "graded"))
def test_full_tensor_coupling_on_the_stencil_is_refused(lane, monkeypatch):
    """An oblique sphere normal couples the +x neighbour's Ez to Ex."""
    from rfx.geometry.node_tensor import compute_node_tensor_eps

    sim = _plates(D, lane)
    sim.add_material("block", eps_r=4.)
    sphere = Sphere((5e-3, 4e-3, .9e-3), .6e-3)
    sim.add(sphere, material="block")
    grid = sim._build_realized_grid()
    nodes = compute_node_tensor_eps(grid, [(sphere, 4.)]).nodes
    i, j, k = (grid.index_of(axis, x) for axis, x in enumerate((4.5e-3, 4e-3, .5e-3)))
    reverse = nodes.cross if nodes.cross_reverse is None else nodes.cross_reverse
    assert bool(nodes.active[2][i, j, k])
    assert np.any(np.abs(np.asarray(reverse[1])[:, 0, i, j, k]) > 0)
    _stop_before_steps(monkeypatch)
    with pytest.raises(NotImplementedError,
                       match=r"wire-port radius at port\[0\]: subpixel_smoothing='full_tensor' "
                             r"couples stamped ez edge \(\d+, \d+, \d+\) to the other components"):
        sim.run(n_steps=1, skip_preflight=True, compute_s_params=False,
                subpixel_smoothing="full_tensor")


def test_kottke_pec_with_a_radius_is_refused(monkeypatch):
    sim = _plates(D, "uniform")
    sim.add_material("block", eps_r=4.)
    sim.add(Box((5.6e-3, 5.6e-3, 0.), (6.4e-3, 6.4e-3, HEIGHT)), material="block")
    _stop_before_steps(monkeypatch)
    with pytest.raises(NotImplementedError,
                       match="the inverse is formed before the radius stamps"):
        sim.run(n_steps=1, skip_preflight=True, compute_s_params=False,
                subpixel_smoothing="kottke_pec")


def test_conformal_pec_with_a_radius_is_refused(monkeypatch):
    sim = _plates(D, "uniform")
    sim.add(Box((1.2e-3, 1.2e-3, 0.), (2.3e-3, 2.3e-3, HEIGHT)), material="pec")
    _stop_before_steps(monkeypatch)
    with pytest.raises(NotImplementedError,
                       match="wire-port radius is not implemented with conformal PEC"):
        sim.run(n_steps=1, skip_preflight=True, compute_s_params=False, conformal_pec=True)


def test_traced_permittivity_with_a_radius_is_refused(monkeypatch):
    """A gradient over the permittivity of a Box that smoothing spreads onto the stencil."""
    def objective(eps):
        sim = _plates(D, "uniform")
        sim.add_material("traced", eps_r=eps)
        sim.add(Box((4.65e-3, 2e-3, 0.), (6e-3, 6e-3, HEIGHT)), material="traced")
        result = sim.forward(n_steps=1, skip_preflight=True, checkpoint=False,
                             subpixel_smoothing=True)
        return jnp.sum(result.time_series)

    _stop_before_steps(monkeypatch)
    with pytest.raises(NotImplementedError,
                       match=r"wire-port radius at port\[0\]: the permittivity tensor is traced"):
        jax.grad(objective)(4.)
