"""A discrete waveguide port returns the mode it is asked for (#2707, #3288)."""
from types import SimpleNamespace

import numpy as np
import pytest

from rfx.errors import RfxRefusal
from rfx.model import waveguide_modes as wm

CELL = .003
APERTURES = [(8, 8), (10, 10), (12, 6), (13, 7), (14, 5), (16, 8), (18, 9), (20, 10), (22, 10)]
MODES = [('TE', m, n) for m in range(4) for n in range(4) if m or n] + [('TM', m, n) for m in range(1, 4) for n in range(1, 4)]


def build(kind, m, n, u, v):
    builder = wm._discrete_te_mode_profiles if kind == 'TE' else wm._discrete_tm_mode_profiles
    return builder(m, n, u, v, aperture_dA=np.outer(u, v))


@pytest.mark.parametrize('cells', APERTURES, ids=lambda c: f'{c[0]}x{c[1]}')
def test_every_mode_is_the_exact_grid_mode_on_a_uniform_aperture(cells):
    """On equal cells the modes of the grid are known: products of sines and cosines, with the wavenumber of each side
    turned into 2/dx sin(k dx/2). Square and 2:1 guides hold different modes with one cutoff."""
    nu, nv = cells
    u, v = np.full(nu, CELL), np.full(nv, CELL)
    node, centre = (lambda n: np.arange(n) * CELL), (lambda n: (np.arange(n) + .5) * CELL)
    for kind, m, n in MODES:
        if m >= nu or n >= nv:
            continue
        ku, kv = m * np.pi / (nu * CELL), n * np.pi / (nv * CELL)
        gu, gv = 2 / CELL * np.sin(ku * CELL / 2), 2 / CELL * np.sin(kv * CELL / 2)
        weights = (-gv, gu) if kind == 'TE' else (gu, gv)
        ey = weights[0] * np.outer(np.cos(ku * centre(nu)), np.sin(kv * node(nv)))
        ez = weights[1] * np.outer(np.sin(ku * node(nu)), np.cos(kv * centre(nv)))
        scale = np.sqrt(np.sum(ey**2 + ez**2)) * CELL
        got = build(kind, m, n, u, v)
        assert got[4] == pytest.approx(np.hypot(gu, gv), rel=1e-11), (kind, m, n)
        peak = max(np.max(np.abs(ey)), np.max(np.abs(ez))) / scale
        np.testing.assert_allclose(got[0], ey / scale, atol=1e-10 * peak, rtol=0, err_msg=f'{kind}{m}{n} Ey')
        np.testing.assert_allclose(got[1], ez / scale, atol=1e-10 * peak, rtol=0, err_msg=f'{kind}{m}{n} Ez')


def test_every_mode_has_its_sign_changes_on_a_graded_aperture():
    """Mode (m, n) changes sign m times along one side and n times along the other on any mesh."""
    u, v = CELL * np.linspace(.5, 1.6, 14), CELL * np.linspace(1.4, .6, 9)

    def changes(values):
        values = values[np.abs(values) > 1e-9 * np.max(np.abs(values))]
        return int(np.sum(values[1:] * values[:-1] < 0))

    for kind, m, n in MODES:
        ey, ez = build(kind, m, n, u, v)[:2]
        if m:
            row = np.argmax(np.max(np.abs(ez), axis=0))
            assert changes(ez[:, row]) == m - 1, (kind, m, n)
        if n:
            row = np.argmax(np.max(np.abs(ey), axis=1))
            assert changes(ey[row]) == n - 1, (kind, m, n)


def guide(a, b, **port):
    """Port on whole cells that reach past the drawn upper walls."""
    nu, nv = int(np.ceil(a / CELL - 1e-9)), int(np.ceil(b / CELL - 1e-9))
    grid = SimpleNamespace(dx=CELL, dx_arr=np.full(30, CELL), dy_arr=np.full(nu, CELL), dz=np.full(nv, CELL))
    return grid, wm.WaveguidePort(x_index=5, y_slice=(0, nu), z_slice=(0, nv), a=a, b=b, **port)


@pytest.mark.filterwarnings('ignore:The aperture reaches past')
def test_a_wall_between_nodes_does_not_change_the_mode_that_is_driven():
    grid, port = guide(.039, .0197, mode=(0, 1))
    cfg = wm.init_waveguide_port(port, grid, np.array([10e9]), f0=10e9)
    assert np.max(np.abs(cfg.ez_profile)) < 1e-6 * np.max(np.abs(cfg.ey_profile))


@pytest.mark.filterwarnings('ignore:The aperture reaches past')
def test_the_modes_of_one_port_are_different_modes():
    grid, port = guide(.0378, .0197)
    modes = wm.init_multimode_waveguide_port(port, grid, np.array([10e9]), n_modes=4, f0=10e9)
    names = [(cfg.mode_type, *cfg.mode_indices) for cfg in modes]
    assert names == [('TE', 1, 0), ('TE', 0, 1), ('TE', 2, 0), ('TE', 1, 1)]
    u, v = np.full(13, CELL), np.full(7, CELL)
    for cfg, (kind, m, n) in zip(modes, names):
        ey, ez, *_, kc = build(kind, m, n, u, v)
        assert cfg.f_cutoff == pytest.approx(kc * wm.C0_LOCAL / (2 * np.pi), rel=1e-9)
        for got, want in ((cfg.ey_profile, ey), (cfg.ez_profile, ez)):
            np.testing.assert_allclose(got, want, atol=1e-5 * max(np.max(np.abs(ey)), np.max(np.abs(ez))), rtol=0)


def test_the_modes_beside_a_wall_inside_the_outer_cells_are_those_of_the_free_guide():
    """TE and TM modes carry no power together over the free part, and their cutoffs reach the closed form at second order."""
    a, b = .0378, .0197
    errors = []
    for cell in (.003, .0015, .00075):
        whole = [np.full(int(np.ceil(side / cell)), cell) for side in (a, b)]
        free = [np.r_[w[:-1], side - np.sum(w[:-1])] for w, side in zip(whole, (a, b))]
        area_u, area_v = wm._component_areas(*whole)
        area_u, area_v = area_u * (free[0] / whole[0])[:, None], area_v * (free[1] / whole[1])[None, :]
        orders = [('TE', 1, 0), ('TE', 0, 1), ('TE', 2, 0), ('TE', 1, 1), ('TM', 1, 1), ('TM', 2, 1)]
        modes = [(wm._discrete_te_mode_profiles if kind == 'TE' else wm._discrete_tm_mode_profiles)(m, n, *whole, free=free)
                 for kind, m, n in orders]
        power = np.array([[np.sum(p[0] * q[0] * area_u + p[1] * q[1] * area_v) for q in modes] for p in modes])
        norm = np.sqrt(np.diag(power))
        np.testing.assert_allclose(power / np.outer(norm, norm), np.eye(len(modes)), atol=1e-11)
        errors.append([abs(mode[4] / np.hypot(m * np.pi / a, n * np.pi / b) - 1) for mode, (_, m, n) in zip(modes, orders)])
    assert np.max(errors[0]) < .011
    assert np.all(np.divide(errors[:-1], errors[1:]) > 3.5)


@pytest.mark.parametrize('profile', ['discrete', 'analytic'])
@pytest.mark.parametrize('kind,m,n,nv', [('TE', 0, 3, 3), ('TM', 1, 3, 3), ('TE', 0, 1, 1), ('TM', 1, 1, 1), ('TE', 0, 0, 3)])
def test_a_mode_the_cells_cannot_hold_is_refused(kind, m, n, nv, profile):
    """Its field is zero on every node between the walls, so a port would drive scaled-up rounding noise."""
    grid, port = guide(8 * CELL, nv * CELL, mode=(m, n), mode_type=kind)
    with pytest.raises(RfxRefusal, match=f'{kind}{m}{n} on 8 x {nv} cells'):
        wm.init_waveguide_port(port, grid, np.array([70e9]), f0=70e9, mode_profile=profile)


@pytest.mark.parametrize('mode', [(4, 0), (0, 4)], ids=['TE40', 'TE04'])
def test_te_higher_mode_orthogonalization_is_linear_in_mode_order(mode, monkeypatch):
    """TE(m,0) and TE(0,n) lower-mode orthogonalization calls the builder O(m) times and matches Gram-Schmidt."""
    u = np.full(16, 0.002, dtype=np.float64)
    v = np.full(12, 0.0015, dtype=np.float64)
    if mode[1] > 0:
        u, v = v, u
    dA = u[:, None] * v[None, :]
    dA[-1, -1] = 0.0
    dA[0, -1] = 0.0
    dropped = dA <= 0.0
    areas = wm._component_areas(u, v, dA)

    calls = []
    original = wm._discrete_te_mode_profiles

    def counting_builder(*args, **kwargs):
        calls.append((args[0], args[1], kwargs.get('_orthogonalize', True)))
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(wm, '_discrete_te_mode_profiles', counting_builder)
        top_ey, top_ez, top_hy, top_hz, _ = wm._discrete_te_mode_profiles(
            mode[0], mode[1], u, v, aperture_dA=dA,
        )

    order = max(mode)
    assert len(calls) == order, f'expected {order} builder calls for TE{mode[0]}{mode[1]}, got {len(calls)}: {calls}'

    seq_modes = [(k, 0) for k in range(1, order + 1)] if mode[1] == 0 else [(0, k) for k in range(1, order + 1)]
    built = [
        original(m, n, u, v, aperture_dA=dA, _orthogonalize=True)[:4]
        for m, n in seq_modes
    ]

    reference = []
    for m, n in seq_modes:
        rey, rez, rhy, rhz, _ = original(m, n, u, v, aperture_dA=dA, _orthogonalize=False)
        if reference:
            rey, rez, rhy, rhz = wm._orthonormalize_profile_arrays(rey, rez, rhy, rhz, areas, reference)
            rey = np.where(dropped, 0.0, rey)
            rez = np.where(dropped, 0.0, rez)
            rhy = np.where(dropped, 0.0, rhy)
            rhz = np.where(dropped, 0.0, rhz)
        reference.append((rey, rez, rhy, rhz))

    for (ey, ez, hy, hz), (rey, rez, rhy, rhz) in zip(built, reference):
        assert float(np.sum(ey ** 2 * areas[0] + ez ** 2 * areas[1])) == pytest.approx(1.0, abs=1e-12)
        for arr in (ey, ez, hy, hz):
            assert np.all(arr[dropped] == 0.0)
        np.testing.assert_allclose(ey, rey, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(ez, rez, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(hy, rhy, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(hz, rhz, atol=1e-13, rtol=0.0)

    np.testing.assert_allclose(top_ey, reference[-1][0], atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(top_ez, reference[-1][1], atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(top_hy, reference[-1][2], atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(top_hz, reference[-1][3], atol=1e-13, rtol=0.0)

    for i in range(len(built)):
        for j in range(i + 1, len(built)):
            overlap = abs(float(np.sum((built[i][0] * built[j][0] + built[i][1] * built[j][1]) * dA)))
            assert overlap < 1e-12, f'modes {seq_modes[i]} and {seq_modes[j]} overlap {overlap}'
