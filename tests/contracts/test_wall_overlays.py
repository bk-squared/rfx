"""An independent PEC clamp must survive the lossy wall voltage update."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxRefusal
from rfx.model.conductors import realized_conductors
from rfx.model.wall_loss import build_wall_operator


H = .001


def _model(solid, graded, style, span=(0, 12), normal=2):
    axes = [a for a in range(3) if a != normal]

    def point(i, j, k):
        p = [0.] * 3
        p[axes[0]], p[axes[1]], p[normal] = i*H, j*H, k*H
        return tuple(p)

    depth = 16 if solid else 12
    options = {"dz_profile": np.full(depth, H)} if graded else {}
    if style == "box":
        options["snap"] = "declared"
    sim = Simulation(domain=point(12, 12, depth), dx=H, freq_max=9e9, boundary="pec", **options)
    if solid:
        block = Box(point(0, 0, 12), point(12, 12, depth))
        sim.add(block, material="pec")
        loss = {"shape": block}
    else:
        loss = {"faces": "xyz"[normal] + "_hi"}
    if style != "perfect":
        sim.add_wall_loss(**loss, sigma_bulk=5.8e5, f0=8e9)
    if style == "fixed":
        sim.add_pinned_sheet(normal_axis=normal, plane_index=12, i_range=span, j_range=(0, 12))
    if style == "box":
        sim.add(Box(point(span[0], 0, 12), point(span[1], 12, 12)), material="pec")
    return sim


@pytest.mark.parametrize("normal", range(3))
@pytest.mark.parametrize("solid", [False, True])
def test_overlay_ends_depend_on_edge_direction(normal, solid):
    masks = []
    for style in ("box", "fixed"):
        sim = _model(solid, False, style, (3, 9), normal)
        root = realized_conductors(sim, sim._build_grid())
        op = build_wall_operator(sim, root, None, lane="contract")
        masks.append(np.stack([op.mask_ex, op.mask_ey, op.mask_ez]))
    np.testing.assert_array_equal(*masks)
    u, v = [a for a in range(3) if a != normal]
    for i in range(1, 11):
        edge = [0] * 3
        edge[normal], edge[u], edge[v] = 12, i, 5
        assert bool(masks[1][(u, *edge)]) == (not 3 <= i < 9)
        assert bool(masks[1][(v, *edge)]) == (not 3 <= i <= 9)


def _trace(solid, graded, style, span=(0, 12), pair=None):
    sim = _model(solid, graded, style, span)
    for i in (2, 6):
        p = (i*H, 6*H, 11*H)
        sim.add_source(p, "ey", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe(p, "ey")
    kwargs = {} if pair is None else {"pinned_sheet_layout": (pair,)}
    data = np.asarray(sim.forward(n_steps=8, skip_preflight=True, **kwargs).time_series)
    assert data.shape == (8, 2) and np.isfinite(data).all()
    np.testing.assert_array_equal(data[0], 1.)
    if pair is None:
        run = sim.run(n_steps=8, compute_s_params=False, skip_preflight=True)
        np.testing.assert_array_equal(data, run.time_series)
    return data


def _same_to_rounding(actual, expected):
    """Equal to a float32 step of the unit drive; the wall loss moves these samples by 1e-4."""
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2.5e-7)


@pytest.mark.parametrize("solid", [False, True])
@pytest.mark.parametrize("graded", [False, True])
def test_wall_response_and_binary_endpoints(solid, graded):
    bare = _trace(solid, graded, "bare")
    hard = _trace(solid, graded, "perfect")
    np.testing.assert_array_equal(bare[:2], hard[:2])
    assert np.all(bare[2] - hard[2] > 1e-5)
    for style in ("fixed", "box"):
        with pytest.raises(RfxRefusal, match="keeps no lossy surface"):
            _trace(solid, graded, style)
    strip = _trace(solid, graded, "fixed", (3, 9))
    np.testing.assert_array_equal(strip, _trace(solid, graded, "box", (3, 9)))
    _same_to_rounding(strip[2], [bare[2, 0], hard[2, 1]])
    if graded:
        for value, expected in ((1., hard), (0., bare)):
            pair = (np.full((12, 13), value), np.full((13, 12), value))
            _same_to_rounding(_trace(solid, True, "fixed", pair=pair), expected)
        x, y = np.zeros((12, 13)), np.zeros((13, 12))
        x[3:9], y[3:10] = 1., 1.
        _same_to_rounding(_trace(solid, True, "fixed", pair=(x, y)), strip)
        y[:] = 0.
        _same_to_rounding(_trace(solid, True, "fixed", pair=(x, y))[2], bare[2])


def test_unaddressable_join_over_a_solid_wall_is_refused():
    sim = _model(True, True, "fixed", (0, 5))
    sim.add_pinned_sheet(normal_axis=2, plane_index=12, i_range=(6, 12), j_range=(0, 12))
    sim.add_probe((.006, .006, .011), "ey")
    with pytest.raises(RfxRefusal, match="seam edge"):
        sim.forward(n_steps=4, skip_preflight=True,
                    pinned_sheet_layout=(None, (np.ones((6, 13)), np.ones((7, 12)))))
