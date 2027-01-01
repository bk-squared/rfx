"""Translate a pinned WR340 feed through a PEC lid over a fixed lossy load."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx._traced_refusal import TracedStructureRefusal
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.model.graded_admission import NominalProfile
from rfx.model.waveguide_modes import incident_tables_uncut
from rfx.ringdown import gradient_witness

B = 0.04318
F = np.linspace(2.2e9, 2.7e9, 601)


def cavity(n, shift=0.0, *, traced=False):
    h = B / n
    x0, x1 = 3 * n // 2, 7 * n // 2
    y0, y1 = 3 * n // 2, 5 * n // 2
    nx, ny, nz = 5 * n, 6 * n, 10 * n
    lid = 4 * n
    y = np.full(ny, h)
    y[4 * n : 5 * n] = 0.96 * h
    direction = np.zeros_like(y)
    direction[n // 2 : n] = 1 / (n // 2)
    direction[3 * n : 7 * n // 2] = -1 / (n // 2)
    nominal = (
        {"y": NominalProfile(y, traced_cells=((n // 2, n), (3 * n, 7 * n // 2)))}
        if traced
        else None
    )
    profile = (
        jnp.asarray(y) + shift * jnp.asarray(direction)
        if traced
        else y + shift * direction
    )
    wall = Boundary(lo="pec", hi="pec")
    sim = Simulation(
        freq_max=float(F[-1]),
        domain=(nx * h, sum(y), nz * h),
        dx=h,
        dy_profile=profile,
        nominal_profiles=nominal,
        boundary=BoundarySpec(x=wall, y=wall, z=Boundary(lo="cpml", hi="pec")),
        cpml_layers=4 * n,
        dt=0.48 * h / 299792458.0,
        dt_min_cell=0.9 * h,
    )
    for k in (x0, x1):
        sim.add_pinned_sheet(
            normal_axis=0, plane_index=k, i_range=(y0, y1), j_range=(-4 * n, lid)
        )
    for k in (y0, y1):
        sim.add_pinned_sheet(
            normal_axis=1, plane_index=k, i_range=(x0, x1), j_range=(-4 * n, lid)
        )
    for xs, ys in [
        ((0, x0), (0, ny)),
        ((x1, nx), (0, ny)),
        ((x0, x1), (0, y0)),
        ((x0, x1), (y1, ny)),
    ]:
        sim.add_pinned_sheet(normal_axis=2, plane_index=lid, i_range=xs, j_range=ys)
    sim.add_material("load", eps_r=1.5, sigma=0.08)
    sim.add(Box((0.5 * B, 0.0, 5 * B), (4.5 * B, 5 * B, 9 * B)), material="load")
    sim.add_waveguide_port(
        B,
        direction="+z",
        x_range=(x0 * h, x1 * h),
        y_range=(y0 * h, y1 * h),
        freqs=F,
        f0=2.45e9,
        bandwidth=0.26,
        ref_offset=n,
        probe_offset=2 * n,
        name="feed",
    )
    return sim


def _spectrum(n, d, steps, *, traced=False):
    result = cavity(n, d, traced=traced).forward(n_steps=steps, checkpoint=False)
    return result.waveguide_sparams["feed"].s11


def _measure(n, steps, tmp_path):
    delta = 0.05 * B / n
    result = cavity(n).run(n_steps=steps)
    reference = np.asarray(result.waveguide_sparams["feed"].s11)
    cfg = result.waveguide_ports["feed"]
    e, h = incident_tables_uncut(cfg)
    assert 0 < len(e) <= steps and 0 < len(h) <= steps
    assert np.max(np.abs(reference)) <= 1.0
    print(
        "WR340",
        n,
        steps,
        "settling",
        result.settling_witness.get("status"),
        file=sys.stderr,
        flush=True,
    )
    concrete = np.asarray(_spectrum(n, 0.0, steps))
    minus = np.asarray(_spectrum(n, -delta, steps))
    plus = np.asarray(_spectrum(n, delta, steps))

    def sensitivity(length):
        return jax.jvp(lambda d: _spectrum(n, d, length, traced=True), (0.0,), (1.0,))

    primal, grad = map(np.asarray, sensitivity(steps))
    longer, grad2 = map(np.asarray, sensitivity(2 * steps))
    np.savez(
        tmp_path / "translation.npz",
        freqs=F,
        n=n,
        steps=steps,
        dt=cfg.dt,
        delta=delta,
        reference=reference,
        concrete=concrete,
        minus=minus,
        plus=plus,
        primal=primal,
        grad=grad,
        longer=longer,
        grad2=grad2,
        source_e=e,
        source_h=h,
    )
    return reference, concrete, primal, grad, grad2, (plus - minus) / (2 * delta)


@pytest.mark.slow
@pytest.mark.parametrize("n", [10, 12, 14])
def test_wr340_position_gradient(n, tmp_path):
    """Compare every complex bin at fixed dt and with a twice-longer drive record."""
    reference, concrete, primal, grad, grad2, fd = _measure(n, 1024 * n, tmp_path)
    for curve in (reference, concrete, primal, grad, grad2, fd):
        assert curve.shape == F.shape and np.isfinite(curve).all()
        assert np.max(np.abs(curve)) > 0
    for actual in (primal, concrete):
        np.testing.assert_allclose(
            actual, reference, atol=1e-4 * np.max(np.abs(reference)), rtol=0
        )
    np.testing.assert_allclose(grad, fd, atol=0.015 * np.max(np.abs(grad)), rtol=0)
    witness = gradient_witness(
        grad2, grad, against="longer_record", bin_axis=None, bar=0.01
    )
    assert witness.judged and witness.ok, witness


WINDOWS = ((4, 9), (21, 26))
CELL = 0.004


def _guide(
    d,
    *,
    direction="+z",
    axis="y",
    windows=WINDOWS,
    balance=True,
    full=False,
    pin_dt=True,
    second_axis=None,
):
    cells = np.full(32, CELL)
    profile = jnp.asarray(cells).at[4:9].add(d / 5)
    if balance:
        profile = profile.at[21:26].add(-d / 5)
    axes = (axis,) if second_axis is None else (axis, second_axis)
    timing = (
        dict(dt=0.45 * CELL / 299792458.0, dt_min_cell=0.8 * CELL) if pin_dt else {}
    )
    sim = Simulation(
        freq_max=2.7e9,
        domain=(32 * CELL,) * 3,
        dx=CELL,
        boundary="cpml",
        cpml_layers=6,
        nominal_profiles={a: NominalProfile(cells, windows) for a in axes},
        **{f"d{a}_profile": profile for a in axes},
        **timing,
    )
    position = (6 if direction[0] == "+" else 26) * CELL
    aperture = {} if full else {f"{axis}_range": (10 * CELL, 20 * CELL)}
    sim.add_waveguide_port(
        position, direction=direction, name="moving", freqs=F, f0=2.45e9, **aperture
    )
    return sim


@pytest.mark.parametrize(
    "normal,axis", [(a, b) for a in "xyz" for b in "xyz" if a != b]
)
@pytest.mark.parametrize("sign", ["+", "-"])
def test_snapped_endpoints_follow_translation(normal, axis, sign):
    from rfx.measurement.waveguide_planes import admit_waveguide_entries
    from rfx.runners.nonuniform import _range_to_slice_nu

    def endpoints(d):
        sim = _guide(d, direction=sign + normal, axis=axis)
        admit_waveguide_entries(sim)
        grid = sim._build_nonuniform_grid()
        bounds = getattr(sim._waveguide_ports[0], f"{axis}_range")
        (lo, hi), _ = _range_to_slice_nu(grid, axis, bounds)
        return jnp.stack(
            [
                grid.node_of(axis, i)
                for i in (lo, hi - 1, grid.shape["xyz".index(axis)] - 1)
            ]
        )

    delta = 0.05 * CELL
    positions, tangent = jax.jvp(endpoints, (delta,), (1.0,))
    np.testing.assert_allclose(
        positions, [10 * CELL + delta, 20 * CELL + delta, 38 * CELL], atol=1e-7
    )
    np.testing.assert_allclose(tangent, [1.0, 1.0, 0.0], atol=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        {"windows": ((4, 10), (21, 26))},
        {"windows": ((4, 9), (20, 26))},
        {"windows": ((4, 11), (21, 26))},
        {"windows": ((4, 9), (19, 26))},
        {"windows": (4, 9)},
        {"windows": ((4, 9), (7, 13))},
        {"windows": ((0, 9), (21, 26))},
        {"windows": ((4, 9), (21, 32))},
        {"full": True},
    ],
)
def test_unsafe_window_names_the_port(options):
    with pytest.raises(TracedStructureRefusal, match="moving"):
        jax.jvp(
            lambda d: _guide(d, **options).forward(n_steps=2, skip_preflight=True),
            (0.0,),
            (1.0,),
        )


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"axis": "z", "full": True}, "transverse to every port"),
        ({"second_axis": "x"}, "one traced transverse profile"),
        ({"pin_dt": False}, "fixed time step"),
    ],
)
def test_translation_requires_one_transverse_axis_and_fixed_dt(options, reason):
    with pytest.raises(TracedStructureRefusal, match=f"moving.*{reason}"):
        jax.jvp(
            lambda d: _guide(d, **options).forward(n_steps=2, skip_preflight=True),
            (0.0,),
            (1.0,),
        )


@pytest.mark.parametrize("normalize", [True, False, "flux"])
def test_transverse_window_not_admitted_to_calculators(normalize):
    with pytest.raises(
        TracedStructureRefusal, match="moving.*(normalize=True/False|port-normal)"
    ):
        jax.jvp(
            lambda d: _guide(d).compute_waveguide_s_matrix(
                n_steps=2, normalize=normalize, skip_preflight=True
            ),
            (0.0,),
            (1.0,),
        )


def test_each_guide_must_move_with_the_windows():
    def solve(d):
        sim = _guide(d)
        sim.add_waveguide_port(
            26 * CELL,
            direction="-z",
            name="other",
            freqs=F,
            f0=2.45e9,
            y_range=(8 * CELL, 20 * CELL),
        )
        return sim.forward(n_steps=2, skip_preflight=True)

    with pytest.raises(TracedStructureRefusal, match="aperture of 'other'"):
        jax.jvp(solve, (0.0,), (1.0,))


@pytest.mark.parametrize(
    "delta,balance,reason",
    [
        (0.05 * CELL, False, "total changed"),
        (0.6 * CELL, True, "resolves to interior node"),
        (0.0, True, "moving.*bare aperture edges"),
    ],
)
def test_runtime_guards_before_stepping(delta, balance, reason):
    with pytest.raises(ValueError, match=reason):
        jax.jvp(
            lambda d: _guide(d, balance=balance).forward(
                n_steps=2, skip_preflight=True
            ),
            (delta,),
            (1.0,),
        )


def test_default_preflight_takes_a_move_that_keeps_the_aperture_nodes():
    """The load reaches both walls and stays on its cells, so 0.05 of a cell gives the S11 of the mesh drawn there."""
    delta = 0.05 * B / 4
    drawn = np.asarray(_spectrum(4, delta, 400))
    moved = np.asarray(jax.jit(lambda d: _spectrum(4, d, 400, traced=True))(delta))
    assert np.max(np.abs(moved - drawn)) <= 1e-4 * np.max(np.abs(drawn))


def test_traced_preflight_still_sees_a_hidden_dielectric_face():
    def solve(d):
        sim = cavity(10, d, traced=True)
        sim.add(
            Box((2 * B, 1.7 * B, 1.5 * B), (3 * B, 2.3 * B, 1.7 * B)), material="load"
        )
        return sim.forward(n_steps=2)

    with pytest.raises(ValueError, match="feed.*face at.*between"):
        jax.jvp(solve, (0.0,), (1.0,))


@pytest.mark.parametrize("options", [{"n_steps": 2}, {"until_decay": 0.001}])
def test_traced_run_refers_to_forward_before_stepping(monkeypatch, options):
    def forbidden(*args, **kwargs):
        pytest.fail("traced run reached time stepping")

    monkeypatch.setattr(jax.lax, "scan", forbidden)
    with pytest.raises(TracedStructureRefusal, match="feed.*forward.*until_decay"):
        jax.jvp(lambda d: cavity(10, d, traced=True).run(**options), (0.0,), (1.0,))
