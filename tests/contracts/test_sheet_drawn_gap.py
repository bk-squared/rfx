"""Drawn extents gate joins; expected edges come from node coordinates.

K3's main oracle removes ``drawn`` from every spec: None restores the
pre-fix union by construction. K6 field stepping is outside this phase.
"""

from rfx.geometry.rasterize_grid import unpadded_high_walls
from dataclasses import replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, PolylineWire, Simulation
from rfx.boundaries.pec import SheetSpec, realized_pec_edge_masks
from rfx.boundaries.spec import BoundarySpec
from rfx.geometry.rasterize_grid import (
    coords_from_uniform_grid, coords_from_nonuniform_grid,
    cell_sizes_from_uniform_grid, cell_sizes_from_nonuniform_grid,
    sheet_spec_from_shape,
)
from rfx.materials.thin_conductor import (
    ThinConductor, apply_thin_conductor, build_sheet_impedance_ctx,
)
from rfx.model import conductors as C
from rfx.model.materials import e_update_material_at, electric_grid_kwargs
from rfx.runners import distributed_v2 as D

PROFILE = np.array([1] + [.9, 1.1] * 9 + [1]) * .001
GAPS = (0., 1e-9, .00005, .0003, .0005, .00095, .001, .0013)


def model(graded=False, periodic=False, domain=(.008, .020, .008)):
    return Simulation(domain=domain, dx=.001, freq_max=5e9, snap='declared',
                      boundary=BoundarySpec(x='pec', y='periodic' if periodic else 'pec', z='pec'),
                      **({'dy_profile': PROFILE} if graded else {}))


@lru_cache(None)
def lattice(graded, periodic):
    sim = model(graded, periodic)
    grid = sim._build_realized_grid()
    coords = (coords_from_nonuniform_grid if graded else coords_from_uniform_grid)(grid)
    sizes = (cell_sizes_from_nonuniform_grid if graded else cell_sizes_from_uniform_grid)(grid)
    materials = C.realized_conductors(sim, grid, nonuniform=graded).materials
    return grid, coords, sizes, materials


def specs(intervals, graded=False, periodic=False, kind='pec'):
    grid, coords, sizes, materials = lattice(graded, periodic)
    result = []
    for lo, hi in intervals:
        shape = Box((.004, lo, .002), (.004, hi, .006))
        if kind == 'pec':
            result.append(sheet_spec_from_shape(shape, coords, sizes, grid=None if graded else grid))
        else:
            apply_thin_conductor(grid, ThinConductor(shape, sigma_bulk=5.8e7,
                thickness=1e-5, surface_impedance_f0=5e9), materials, sheet_specs=result)
    return result


def masks(rows, periodic=False, kind='pec'):
    flags = (False, periodic, False)
    if kind == 'pec':
        return tuple(np.asarray(m) for m in realized_pec_edge_masks(None, rows, periodic=flags))
    ctx = build_sheet_impedance_ctx(rows, periodic=flags)
    return tuple(np.asarray(m) for m in (ctx.mask_ex, ctx.mask_ey, ctx.mask_ez))


def same(actual, expected):
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)


def coordinate_masks(intervals, graded, periodic):
    """Independent closed-node/segment oracle for the x-normal K1 boxes."""
    HOST_COORDINATE_ROUNDOFF_M = 1e-12
    grid, coords, _, _ = lattice(graded, periodic)
    y, z = np.asarray(coords.y), np.asarray(coords.z)
    next_y = np.append(y[1:], .020 if periodic else np.inf)
    next_z = np.append(z[1:], np.inf)
    y_nodes, y_edges = np.zeros(y.shape, bool), np.zeros(y.shape, bool)
    for lo, hi in intervals:
        for shift in ((0., .020, -.020) if periodic else (0.,)):
            y_nodes |= (y >= lo+shift-HOST_COORDINATE_ROUNDOFF_M) & (y <= hi+shift+HOST_COORDINATE_ROUNDOFF_M)
            y_edges |= (y >= lo+shift-HOST_COORDINATE_ROUNDOFF_M) & (next_y <= hi+shift+HOST_COORDINATE_ROUNDOFF_M)
    z_nodes = (z >= .002-HOST_COORDINATE_ROUNDOFF_M) & (z <= .006+HOST_COORDINATE_ROUNDOFF_M)
    z_edges = (z >= .002-HOST_COORDINATE_ROUNDOFF_M) & (next_z <= .006+HOST_COORDINATE_ROUNDOFF_M)
    expected = [np.zeros(grid.shape, bool) for _ in range(3)]
    expected[1][4] = y_edges[:, None] & z_nodes[None, :]
    expected[2][4] = y_nodes[:, None] & z_edges[None, :]
    return expected


@pytest.mark.parametrize('kind', ['pec', 'f0'])
@pytest.mark.parametrize('lane', ['uniform', 'graded', 'seam'])
@pytest.mark.parametrize('k', range(21))
@pytest.mark.parametrize('gap', GAPS)
def test_k1_drawn_gap(kind, lane, k, gap):
    graded, periodic = lane == 'graded', lane == 'seam'
    b = .010 + k * .0000473
    intervals = ((.005, b), (b + gap, .016))
    whole = ((.005, .016),)
    if periodic:
        intervals = ((.014, b + .009), (b + .009 + gap - .020, .005))
        whole = ((.014, .025),)
    pair = specs(intervals, graded, periodic, kind)
    actual = masks(pair, periodic, kind)
    tol = 1e-6 * min(np.asarray(lattice(graded, periodic)[2][1]))
    same(actual, coordinate_masks(whole if gap <= tol else intervals, graded, periodic))
    if gap <= tol:
        same(actual, masks(specs(whole, graded, periodic, kind), periodic, kind))
    else:
        alone = [masks([sp], periodic, kind) for sp in pair]
        same(actual, tuple(a | b for a, b in zip(*alone)))
        nodes = np.asarray(lattice(graded, periodic)[1].y)
        own = [np.zeros(nodes.shape, bool) for _ in pair]
        for covered, (lo, hi) in zip(own, intervals):
            for shift in ((0., .020, -.020) if periodic else (0.,)):
                covered |= (nodes >= lo + shift - 1e-12) & (nodes <= hi + shift + 1e-12)
        candidates = own[0][:-1] & own[1][1:] | own[1][:-1] & own[0][1:]
        assert not actual[1][4, :-1, 4][candidates].any()


def named_intervals(graded, case):
    y = np.asarray(lattice(graded, False)[1].y)
    return [((y[5], y[10]), (y[11], y[15])),
            ((y[5], y[10]), ((y[10] + y[11])/2, y[15])),
            ((y[5], y[10]-.1*(y[10]-y[9])), (y[10]+.1*(y[11]-y[10]), y[15])),
            ((y[5], (y[9]+y[10])/2), ((y[9]+y[10])/2, y[15])),
            ((y[5], y[10]), (y[10], y[15]))][case]


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('case,expected', [
    (0, [5, 6, 7, 8, 9, 11, 12, 13, 14]),
    (1, [5, 6, 7, 8, 9, 11, 12, 13, 14]),
    (2, [5, 6, 7, 8, 11, 12, 13, 14]),
    (3, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]),
    (4, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]),
])
def test_k2_mid_domain(graded, case, expected):
    actual = masks(specs(named_intervals(graded, case), graded))
    assert np.flatnonzero(actual[1][4, :, 4]).tolist() == expected


@pytest.mark.parametrize('bounds,expected', [
    ((14, 19, 0, 4), [0, 1, 2, 3, 14, 15, 16, 17, 18]),
    ((14, 19, -.5, 4), [0, 1, 2, 3, 14, 15, 16, 17, 18]),
    ((14, 18.9, -.9, 4), [0, 1, 2, 3, 14, 15, 16, 17]),
    ((14, 18.5, -1.5, 4), [0, 1, 2, 3, 14, 15, 16, 17, 18, 19]),
    ((14, 19, -1, 4), [0, 1, 2, 3, 14, 15, 16, 17, 18, 19]),
])
def test_k2_seam(bounds, expected):
    a, b, c, d = np.asarray(bounds)*.001
    actual = masks(specs(((a, b), (c, d)), periodic=True), True)
    assert np.flatnonzero(actual[1][4, :, 4]).tolist() == expected


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('cover', [False, True])
def test_k2_three_sheets(graded, cover):
    y = np.asarray(lattice(graded, False)[1].y)
    intervals = [(y[5], y[10]), (y[11], y[15]),
                 (y[9], y[12]) if cover else (y[16], y[18])]
    expected = ([5, 6, 7, 8, 9, 10, 11, 12, 13, 14] if cover else
                [5, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17])
    assert np.flatnonzero(masks(specs(intervals, graded))[1][4, :, 4]).tolist() == expected


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('kind', ['volume', 'wire', 'lumped', 'stack', 'crossing', 'indices'])
def test_k3_unchanged(graded, kind):
    """A one-cell drawn feed gap is shorted by the legacy union rule at every edge but the port's own."""
    sim = model(graded, kind == 'crossing')
    grid = sim._build_realized_grid()
    y = lambda j: grid.node_of(1, j)
    sim.add(Box((.002, y(5), .004), (.006, y(10), .004)), material='pec')
    if kind == 'volume':
        sim.add(Box((.002, y(11), .004), (.006, y(15), .006)), material='pec')
    elif kind == 'wire':
        sim.add(PolylineWire(((.004, y(11), .004), (.004, y(15), .004)), radius=0), material='pec')
    elif kind == 'lumped':
        sim.add(Box((.002, y(11), .004), (.006, y(15), .004)), material='pec')
        sim.add_port((.004, y(10), .004), component='ey')
    elif kind == 'stack':
        sim.add(Box((.002, y(5), .005), (.006, y(10), .005)), material='pec')
    elif kind == 'crossing':
        sim.add(Box((.002, -.003, .004), (.006, .003, .004)), material='pec')
    root = C.realized_conductors(sim, grid, nonuniform=graded)
    if kind == 'indices':
        rows = [SheetSpec.from_node_ranges(grid.shape, normal_axis=2, plane=4,
                in_plane_ranges=((2, 6), interval)) for interval in ((5, 9), (10, 15))]
        same(masks(rows), masks([replace(sp, drawn=None) for sp in rows]))
        return
    legacy = realized_pec_edge_masks(root.pec_cells,
        [replace(sp, drawn=None) for sp in root.sheets], root.wires, root.periodic)
    old = replace(root, pec_edges=legacy)
    if kind == 'lumped':
        root, old = C.preview_port_stages(sim, root), C.preview_port_stages(sim, old)
        new_ey, old_ey = np.asarray(root.pec_edges[1]), np.array(old.pec_edges[1])
        assert not new_ey[2:7, 10, 4].any()
        assert old_ey[2:7, 10, 4].tolist() == [True, True, False, True, True]
        old_ey[2:7, 10, 4] = False
        same(root.pec_edges, (old.pec_edges[0], old_ey, old.pec_edges[2]))
        return
    same(root.pec_edges, old.pec_edges)


def _film_rows(graded, intervals, rows):
    sim = model(graded)
    for lo, hi in intervals:
        sim.add_thin_conductor(Box((.002, lo, .004), (.006, hi, .004)),
                               sigma_bulk=1000., thickness=1e-5)
    grid = sim._build_realized_grid()
    root = C.realized_conductors(sim, grid, nonuniform=graded)
    return [float(e_update_material_at(root.materials, (4, j, 4), 'ey', root.periodic,
            **electric_grid_kwargs(grid), high_wall=unpadded_high_walls(grid))[1]) for j in rows]


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('case', [0, 1, 2, 3, 4])
def test_k7_dc_film(graded, case):
    """A touching pair is one continuous film whose joint edge carries the film's interior edge value."""
    values = _film_rows(graded, named_intervals(graded, case), (9, 10))
    assert values[0] > 0.
    assert values[1] == (0. if case < 3 else values[0])


def mirrored_intervals(graded, case):
    """K7's gapped rows reflected through node 10: the gap sits below the node, at row 9."""
    y = np.asarray(lattice(graded, False)[1].y)
    return [((y[5], y[9]), (y[10], y[15])),
            ((y[5], (y[9] + y[10])/2), (y[10], y[15]))][case]


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('case', range(2))
def test_k7_dc_film_mirrored(graded, case):
    values = _film_rows(graded, mirrored_intervals(graded, case), (8, 9, 10))
    assert values[0] > 0. and values[2] > 0.
    assert values[1] == 0.


@pytest.mark.parametrize('graded', [False, True])
def test_a_current_source_on_a_film_drives_alike_in_a_compiled_call(graded):
    """The first step is the drive itself. A field source that nearly cancels it would show one unit in its last place."""
    def first_step(thickness, sigma, component):
        profile = .001 * np.array([1., 1., 1.11, .89, .815, 1.185, 1., 1.])
        sim = Simulation(domain=(.009, .008, .008), dx=.001, boundary='pec', freq_max=12e9, snap='declared',
                         **({'dz_profile': profile} if graded else {}))
        sim.add_material('board', eps_r=3.38, sigma=.07)
        sim.add(Box((0., 0., 0.), (.009, .008, .004)), material='board')
        sim.add_thin_conductor(Box((.003, .002, .004), (.007, .006, .004)), sigma_bulk=sigma, thickness=thickness)
        sim.add_source((.005, .004, .004), component, amplitude_kind='current', waveform=lambda t: 1e-9 * jnp.cos(3e10 * t))
        sim.add_probe((.005, .004, .004), component)
        return sim.forward(n_steps=1, checkpoint=False, skip_preflight=True).time_series[0, 0]

    for sigma, component in ((6400., 'ey'), (310., 'ex'), (52000., 'ey')):
        for thickness in (9.842105e-6, 3.1e-6, 1.77e-5):
            value = jnp.float32(thickness)
            plain = first_step(value, sigma, component)
            assert plain > 0
            assert jax.jit(first_step, static_argnums=(1, 2))(value, sigma, component) == plain


@pytest.mark.parametrize('intervals', [((.005, .0097), (.0103, .015)),
                                     ((.005, .0100), (.0102, .015))])
def test_k7_dc_film_extra_gaps(intervals):
    values = _film_rows(False, intervals, (8, 9, 10, 11))
    assert values[0] > 0 and values[-1] > 0
    assert 0. in values[1:-1]


def film_pair(graded, intervals=None, *, periodic=False):
    """A graded mesh with min(dy)=1 mm keeps a 1 nm gap within the sheet tie tolerance on both sweep meshes."""
    profile = np.r_[.001, np.tile([.0011, .0013], 9), .001]
    sim = Simulation(domain=(.008, float(profile.sum()) if graded else .020, .008), dx=.001,
        freq_max=5e9, snap='declared',
        boundary=BoundarySpec(x='pec', y='periodic' if periodic else 'pec', z='pec'),
        **({'dy_profile': profile} if graded else {}))
    grid = sim._build_realized_grid()
    nodes = np.asarray(grid.node_coords(1)) if hasattr(grid, 'node_coords') else np.array(
        [grid.node_of(1, j) for j in range(grid.shape[1])])
    if callable(intervals):
        intervals = intervals(nodes)
    for lo, hi in intervals:
        sim.add_thin_conductor(Box((.002, lo, .004), (.006, hi, .004)),
                               sigma_bulk=1000., thickness=1e-5)
    root = C.realized_conductors(sim, grid, nonuniform=graded)
    masks = [np.asarray(root.geometry_masks[id(tc)]).any(axis=2) for tc in sim._thin_conductors]
    return sim, grid, nodes, root, masks


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('gap', GAPS)
def test_k7_dc_film_gap_sweep(graded, gap, tmp_path):
    import json
    intervals = lambda y: ((y[5], y[10] + .4*(y[11]-y[10])),
                          (y[10] + .4*(y[11]-y[10]) + gap, y[16]))
    sim, grid, y, root, actual = film_pair(graded, intervals)
    intervals = intervals(y)
    widths = np.diff(y)
    centres = (y[:-1] + y[1:]) / 2
    original = [(centres >= lo) & (centres < hi) for lo, hi in intervals]
    expected = [m.copy() for m in original]
    if gap > 1e-9:
        left, right = np.flatnonzero(expected[0])[-1], np.flatnonzero(expected[1])[0]
        if right - left <= 1:
            cover = [(min(y[k+1], hi) - max(y[k], lo))/widths[k]
                     for k, (lo, hi) in zip((left, right), intervals)]
            loser = 0 if cover[0] < cover[1] - 1e-12 else 1
            expected[loser][(left, right)[loser]] = False
    report = []
    for index, (mask, before, after) in enumerate(zip(actual, original, expected)):
        want = np.zeros_like(mask)
        want[2:6, :-1] = after
        np.testing.assert_array_equal(mask, want)
        lost = before & ~after
        report.append(dict(film=index, before_cells=int(4*before.sum()),
                           lost_cells=int(4*lost.sum()),
                           lost_area_percent=float(100*np.sum(widths[lost])/np.sum(widths[before]))))
    occupied = (actual[0] | actual[1]).any(axis=0)
    limits = np.flatnonzero(occupied)
    assert bool(occupied[limits[0]:limits[-1]+1].all()) == (gap <= 1e-9)
    record = sim.realized_geometry()
    for entity, mask in zip(record.entities, actual):
        np.testing.assert_array_equal(np.asarray(entity.mask).any(axis=2), mask)
    data = dict(graded=graded, gap=gap, films=report)
    (tmp_path / 'film-area-loss.json').write_text(json.dumps(data))


@pytest.mark.parametrize('reverse', [False, True])
def test_k7_dc_film_coverage_owner(reverse):
    """The later film's first row is 0.2 empty / 0.8 drawn versus 0.9 drawn in the earlier film's last row."""
    intervals = [(.005, .0099), (.0102, .015)]
    if reverse:
        intervals.reverse()
    _, _, _, _, actual = film_pair(False, intervals)
    left, right = actual[::-1] if reverse else actual
    assert left[2:6, 9].all()
    assert not right[:, 10].any()
    assert right[2:6, 11:15].all()


def test_k7_dc_film_coverage_owner_fraction():
    """A centre-sampled Box does not retain a 0.2-covered boundary row."""
    from rfx.model.thin_conductors import FilmFootprint, separate_film_footprints
    _, grid, y, _, _ = film_pair(False, ((.005, .0098), (.0108, .015)))
    rows = []
    for order, (cell, lo, hi) in enumerate(((9, y[5], y[9] + .8*(y[10]-y[9])),
                                           (10, y[10] + .8*(y[11]-y[10]), y[15]))):
        mask = np.zeros(grid.shape, bool)
        mask[2:6, cell, 4] = True
        rows.append(FilmFootprint(mask, 2, 4,
                    ((.002, .006, 1e-9, None), (lo, hi, 1e-9, None), None), order))
    actual = separate_film_footprints(rows, grid)
    np.testing.assert_array_equal(actual[0].mask, rows[0].mask)
    assert not np.asarray(actual[1].mask).any()


@pytest.mark.parametrize('gap', [0., .0002])
def test_k7_dc_film_periodic_images(gap):
    _, _, _, _, actual = film_pair(False, ((.015, .020), (gap, .005)), periodic=True)
    assert actual[0][2:6, -1].all()
    assert bool(actual[1][:, 0].any()) == (gap == 0.)


def _film_load(films, axis, periodic):
    """Conductivity on the in-plane edges of films (x0, x1, y0, y1), in cells of a 12 by 12 plane turned to ``axis``."""
    def turned(v):
        return tuple(np.roll(np.array(v, dtype=float)*1e-3, axis).tolist())
    walls = np.roll(np.array(['periodic' if p else 'pec' for p in periodic] + ['pec'], dtype=object), axis)
    sim = Simulation(domain=turned((12, 12, 8)), dx=.001, freq_max=1e10, snap='declared', boundary=BoundarySpec(*walls))
    for x0, x1, y0, y1 in films:
        sim.add_thin_conductor(Box(turned((x0, y0, 4)), turned((x1, y1, 4))), sigma_bulk=4e4, thickness=1e-5)
    grid = sim._build_realized_grid()
    film = C.realized_conductors(sim, grid, nonuniform=False).materials.sigma_film
    return np.stack([np.zeros(grid.shape) if film[(axis + c) % 3] is None else np.asarray(film[(axis + c) % 3])
                     for c in (0, 1)])


@pytest.mark.parametrize('seed', range(6))
def test_k7_dc_film_drawn_in_two_loads_what_the_whole_does(seed):
    """Random films over each other: one of them cut in two pieces wider than a cell."""
    rng = np.random.default_rng(seed)
    for _ in range(4):
        axis, periodic = int(rng.integers(3)), rng.integers(2, size=2).astype(bool)
        films = []
        for _ in range(int(rng.integers(2, 4))):
            x0, y0 = rng.uniform(0, 6, 2) + 5*periodic*rng.integers(2)
            films.append((x0, x0 + rng.uniform(2.5, 6), y0, y0 + rng.uniform(2.5, 6)))
        t = 2*int(rng.integers(2))
        whole = films[0]
        cut = rng.uniform(whole[t] + 1.02, whole[t+1] - 1.02)
        pieces = [(*whole[:t], *ends, *whole[t+2:]) for ends in ((whole[t], cut), (cut, whole[t+1]))]
        load = _film_load(films, axis, periodic)
        assert load.any()
        np.testing.assert_array_equal(_film_load(pieces + films[1:], axis, periodic), load)


@pytest.mark.parametrize('periodic', [False, True])
def test_k7_dc_film_gap_closed_by_a_third_film_stays_closed(periodic):
    """The first film ends a quarter cell before the second; the third covers that quarter."""
    def row(*films):
        return _film_load([(*x, 0., 12.) for x in films], 0, (periodic, True))[0, :, 6, 4]
    np.testing.assert_array_equal(row((1., 4.75), (5., 11.), (4.75, 11.)), row((1., 11.), (5., 11.)))
    apart = row((1., 4.75), (5., 11.))
    assert apart[3:6] == pytest.approx([400., 0., 400.], rel=1e-6)


@pytest.mark.parametrize('films', [((5.2, 16.9),), ((5.2, 12.), (0., 4.9)), ((-6.8, 0.), (0., 3.), (3., 4.9))])
def test_k7_dc_film_slot_of_a_period_stays_open_however_it_is_drawn(films):
    row = _film_load([(*x, 0., 12.) for x in films], 0, (True, True))[0, :, 6, 4]
    np.testing.assert_allclose(row, np.where(np.arange(12) == 5, 0., 400.), rtol=1e-6)


@pytest.mark.parametrize('films', [((4.386, 4.629), (4.629, 4.669), (4.669, 7.435)),
                                   ((2.777, 3.572), (3.572, 4.2), (4.2, 7.043)),
                                   ((5.021, 5.203), (5.203, 5.562), (5.562, 8.468)),
                                   ((2., 3.2), (3.2, 3.8), (3.8, 3.95)),
                                   ((3.1, 3.5), (3.5, 10.))])
def test_k7_dc_film_pieces_in_one_cell_load_it_once(films):
    whole = _film_load([(films[0][0], films[-1][1], 2., 10.)], 0, (False, False))
    np.testing.assert_allclose(_film_load([(*x, 2., 10.) for x in films], 0, (False, False)), whole, rtol=1e-6)


@pytest.mark.parametrize('order', [1, -1])
def test_k7_dc_film_layers_keep_their_load_where_each_is_cut(order):
    """Three films of different metal over each other, all cut 0.05 cells beside the middle of a cell."""
    def load(cut):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec')
        for sigma in (1e4, 2e4, 8e4)[::order]:
            for a, b in ([(3.4, 4.45), (4.45, 10.)] if cut else [(3.4, 10.)]):
                sim.add_thin_conductor(Box((a*1e-3, .002, .004), (b*1e-3, .010, .004)),
                                       sigma_bulk=sigma, thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.asarray(film[0])[:, 6, 4]
    np.testing.assert_allclose(load(False)[3:10], 1100., rtol=1e-6)
    np.testing.assert_allclose(load(True), load(False), rtol=1e-6)


@pytest.mark.parametrize('order', [(0, 1, 2), (1, 0, 2), (1, 2, 0), (2, 1, 0)])
@pytest.mark.parametrize('axis', [0, 1])
def test_k7_dc_film_cut_leaves_the_layer_beside_it(order, axis):
    """The film of 1e4 S/m is cut at 3.7 cells; the other one ends at 3.6 and touches neither piece."""
    def load(*films):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec')
        for (a, b), (c, d), sigma in films:
            lo, hi = ((a, c) if axis == 0 else (c, a)), ((b, d) if axis == 0 else (d, b))
            sim.add_thin_conductor(Box((lo[0]*1e-3, lo[1]*1e-3, .004), (hi[0]*1e-3, hi[1]*1e-3, .004)),
                                   sigma_bulk=sigma, thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.asarray(film[axis])[(3, 6, 4) if axis == 0 else (6, 3, 4)]
    other, wide = ((2., 3.6), (3., 9.), 8e4), ((2., 3.95), (2., 10.), 1e4)
    pieces = [other, ((2., 3.7), *wide[1:]), ((3.7, 3.95), *wide[1:])]
    np.testing.assert_allclose([load(other, wide), load(*(pieces[n] for n in order))], 900., rtol=1e-6)


@pytest.mark.parametrize('axis', [0, 1])
def test_k7_dc_film_over_a_period_keeps_the_layer_that_ends_where_it_starts(axis):
    """The strip from 3.1 to 3.4 lies on the film of a whole period, which has no end at 3.4 or anywhere."""
    def load(start):
        films = [((start, start + 12.), (3.2, 9.)), ((3.1, 3.4), (2., 9.))]
        return _film_load([(*x, *y) if axis == 0 else (*y, *x) for x, y in films], 0, (axis == 0, axis == 1))
    assert load(0.)[(axis, 3, 5, 4) if axis == 0 else (axis, 5, 3, 4)] == pytest.approx(800., rel=1e-6)
    np.testing.assert_array_equal(load(3.4), load(0.))


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('ends', [(3.7, 3.95), (3.05, 3.3), (3.25, 3.2500015), (3.7499985, 3.7500015)])
def test_k7_dc_film_cut_beside_a_strip_that_lies_on_it_keeps_the_strip(axis, ends):
    """The film below is cut at an edge or in the middle of the strip, which may be 1.5 nm wide and lie there twice."""
    def load(*films):
        load = _film_load([(*x, 2., 10.) if axis == 0 else (2., 10., *x) for x in films], 0, (False, False))
        return load[axis][:, 6, 4] if axis == 0 else load[axis][6, :, 4]
    whole = load((2., 10.), ends)
    assert whole[3] == pytest.approx(800., rel=1e-6)
    for cut in (*ends, sum(ends)/2):
        np.testing.assert_allclose(load((2., cut), ends, (cut, 10.)), whole, rtol=1e-6)
    np.testing.assert_allclose(load(ends, ends), 2*load(ends), rtol=1e-6)


@pytest.mark.parametrize('start', [2., 6.3, -5.5])
def test_k7_dc_film_of_a_whole_period_loads_alike_from_any_start(start):
    """Two pieces of a film round the period, and two patches on it that touch at a corner."""
    patches = [(3.1, 3.7, 6.1, 6.6), (3.7, 3.95, 6.6, 6.95)]
    whole = _film_load([(2., 10., 0., 12.), *patches], 0, (False, True))
    assert whole[0, 3, 6, 4] == pytest.approx(800., rel=1e-6)
    pieces = [(2., 3.7, 0., 12.), (3.7, 10., start, start + 12.), *patches]
    np.testing.assert_allclose(_film_load(pieces, 0, (False, True)), whole, rtol=1e-6)


_BASE, _PATCHES = (2., 10., 0., 10.), [(3.1, 3.7, 6.1, 6.6), (3.7, 3.95, 6.6, 6.95)]


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('films, cut', [
    ([_BASE, *_PATCHES], {0: [(2., 3.7, 0., 10.), (3.7, 10., 0., 8.), (3.7, 10., 8., 10.)]}),
    ([_BASE, *_PATCHES], {0: [(2., 3.7, 0., 10.), (3.7, 10., -1., 10.)]}),
    ([(0., 12., 0., 9.), (4.854, 5.862, 2.627, 3.5)],
     {0: [(0., 12., 0., 3.5), (0., 12., 3.5, 9.)], 1: [(4.854, 5.862, 2.627, 3.448), (4.854, 5.862, 3.448, 3.5)]}),
    ([(4.229, 4.99, 2.835, 3.5), (3.935, 7.48, 0., 9.)],
     {0: [(4.229, 4.485, 2.835, 3.5), (4.485, 4.99, 2.835, 3.5)], 1: [(3.935, 7.48, 0., 3.5), (3.935, 7.48, 3.5, 9.)]}),
    ([(4.5, 5.265, 3.5, 4.705), (1.459, 4.939, 2.833, 3.5), (3.713, 4.99, 0., 9.)],
     {2: [(3.713, 4.99, 0., 3.5), (3.713, 4.99, 3.5, 4.053), (3.713, 4.99, 4.053, 9.)]}),
    ([(2.94, 3.668, 0., 9.), (3.668, 6.3, 4.396, 5.294), (3.668, 4.014, 0., 9.)],
     {2: [(3.668, 4.014, 0., 4.841), (3.668, 4.014, 4.841, 9.)]}),
    ([(2., 10., 3., 10.), (3.64, 3.85, 7., 10.)],
     {0: [(2., 3.64, 3., 7.), (2., 3.64, 7., 10.), (3.64, 10., 3., 10.)]}),
    ([(0., 4.278, 0., 9.), (0., 4.278, 3.324, 3.5)], {0: [(0., 4.278, 0., 3.5), (0., 4.278, 3.5, 9.)]}),
    ([(1., 10., 3., 10.), (3.64, 3.85, 7., 10.)],
     {0: [(1., 2.3, 3., 7.), (2.3, 3.64, 3., 7.), (1., 3.64, 7., 10.), (3.64, 10., 3., 10.)]}),
    ([(2., 4.65, 5.1, 5.7), (2., 4.65, 5.3, 5.9), (4.65, 4.95, 2., 9.)],
     {2: [(4.65, 4.95, 2., 5.55), (4.65, 4.95, 5.55, 9.)]})])
def test_k7_dc_films_load_alike_wherever_each_is_cut(axis, films, cut):
    """Films of different metal that meet or end on one line, whole and cut there, away from there or at a wall."""
    def load(pieces):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec')
        for number, (a, b, c, d) in pieces:
            lo, hi = ((a, c) if axis == 0 else (c, a)), ((b, d) if axis == 0 else (d, b))
            sim.add_thin_conductor(Box((lo[0]*1e-3, lo[1]*1e-3, .004), (hi[0]*1e-3, hi[1]*1e-3, .004)),
                                   sigma_bulk=(1e4, 3e4, 8e4)[number], thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.stack(film[:2])
    pieces = [(n, part) for n, film in enumerate(films) for part in cut.get(n, [film])]
    for order in (pieces, pieces[::-1]):
        np.testing.assert_allclose(load(order), load(enumerate(films)), rtol=1e-6)


@pytest.mark.parametrize('axis', [0, 1])
def test_k7_dc_film_cut_where_two_others_overlap_by_3_pm_keeps_the_load(axis):
    """Ends a few 1e-9 of a cell apart meet or not, whatever lies between them."""
    def load(*films):
        return _film_load([film if axis == 0 else (*film[2:], *film[:2]) for film in films], 0, (False, False))
    others = (2., 4.35, 5.1, 5.550000002), (4.15, 4.35, 5.549999999, 5.9)
    whole = load(*others, (4.35, 4.95, 2., 9.))
    np.testing.assert_allclose(load(*others, (4.35, 4.95, 2., 5.55), (4.35, 4.95, 5.55, 9.)), whole, rtol=1e-6)


@pytest.mark.parametrize('seed', range(4))
def test_k7_a_cell_loads_no_less_with_cut_films_and_no_more_than_one_by_one(seed):
    """One cell with ends on shared lines or 1e-10 to 1e-4 of a cell beside them, and any pieces holding it."""
    from types import SimpleNamespace
    from rfx.model.film_geometry import cell_shares
    rng = np.random.default_rng(seed)

    def load(boxes, holds):
        held = np.zeros((len(boxes), 3, 3), dtype=bool)
        held[:, 1, 1] = holds
        films = [SimpleNamespace(rectangular=True, drawn=((x0, x1, 2e-9), (y0, y1, 2e-9))) for x0, x1, y0, y1 in boxes]
        nodes, widths = [np.arange(3.)]*2, [np.ones(3)]*2
        return cell_shares(held, films, (0, 1), nodes, widths, (None, None))[:, 1, 1][holds].sum()

    fewer = 0
    for _ in range(1500):
        step = 10**rng.uniform(-10, -4)
        lines = [.3, 1.5, 2.6, *(line + k*step for line in 1 + rng.uniform(0, 1, 2) for k in rng.integers(-3, 4, 3))]
        films = [(*sorted(rng.choice(lines, 2)), *sorted(rng.choice(lines, 2))) for _ in range(rng.integers(1, 5))]
        films = [film for film in films if film[0] < film[1] and film[2] < film[3]]
        holds, pieces, parts_hold = rng.random(len(films)) < .8, [], []
        for film, hold in zip(films, holds):
            parts = [film]
            for _ in range(rng.integers(0, 4)):
                x0, x1, y0, y1 = parts.pop(int(rng.integers(len(parts))))
                at, along_x = rng.choice(lines) + rng.integers(2)*rng.uniform(-step, step), rng.random() < .5
                if along_x and x0 < at < x1:
                    parts += [(x0, at, y0, y1), (at, x1, y0, y1)]
                elif not along_x and y0 < at < y1:
                    parts += [(x0, x1, y0, at), (x0, x1, at, y1)]
                else:
                    parts.append((x0, x1, y0, y1))
            keep = rng.random(len(parts)) < .6
            keep[rng.integers(len(parts))] = True
            pieces += parts
            parts_hold += (keep & hold).tolist()
        if not films:
            continue
        whole, cut, one_by_one = load(films, holds), load(pieces, np.array(parts_hold)), sum(parts_hold)
        assert whole - 1e-6 <= cut <= one_by_one + 1e-6, (films, pieces, parts_hold)
        fewer += cut < one_by_one - .5
    assert fewer > 200


@pytest.mark.parametrize('period', [None, .005])
def test_k7_a_moved_mirrored_or_reordered_drawing_shares_a_cell_alike(period):
    """Every film keeps its share, also where ends lie 1e-10 to 1e-4 of a cell apart or reach past a wall."""
    from types import SimpleNamespace
    from rfx.model.film_geometry import cell_shares
    rng, size, n = np.random.default_rng(11), .001, 6 if period is None else 5

    def share(films, holds, order=slice(None)):
        held = np.zeros((len(films), n, n), dtype=bool)
        held[:, 2, 2] = holds[order]
        drawn = [SimpleNamespace(rectangular=True, drawn=((x0, x1, 0.), (y0, y1, 0.)))
                 for x0, x1, y0, y1 in films[order]]
        out = np.empty(len(films))
        out[order] = cell_shares(held, drawn, (0, 1), [np.arange(n)*size]*2, [np.full(n, size)]*2, (period,)*2)[:, 2, 2]
        return out

    shared = 0
    for trial in range(900):
        lines = 2 + (rng.uniform(.2, .8, 3)[:, None] + rng.integers(-2, 3, 3)*10**rng.uniform(-10, -4)).ravel()
        lines = [*lines, *(trial % 3 // 2*[-.3, 0., 5., 5.05, 5.2])]
        films = np.array([[*sorted(rng.choice(lines, 2)), *sorted(rng.choice(lines, 2))] for _ in range(5)])*size
        films = films[(films[:, 0] < films[:, 1]) & (films[:, 2] < films[:, 3])]
        holds, order = rng.random(len(films)) < .75, rng.permutation(len(films))
        want = share(films, holds)
        shared += want.sum() < holds.sum() - .01
        others = [share(films, holds, order), share(.005 - films[:, [1, 0, 3, 2]], holds)]
        if len(lines) == 9:
            others.append(share(films + np.repeat(rng.uniform(-.15, .15, 2), 2)*size, holds))
        if period is None:
            others.append(share(films.clip(0., .005), holds))
        else:
            others.append(share(films + np.repeat(rng.integers(-3, 4, 2), 2)*period, holds))
        for other in others:
            np.testing.assert_allclose(other, want, atol=1e-5)
    assert shared > 100


@pytest.mark.parametrize('moved', [0., -.007, -.025])
@pytest.mark.parametrize('below,above', [(4e3, 8e4), (8e4, 4e3)])
def test_k7_dc_film_between_two_metals_is_divided_by_the_length_of_its_joints(below, above, moved):
    """Two contacts of 0.212 mm each take half of the cell, whichever of them conducts better."""
    from rfx.model.conductors import realized_conductors
    sim = Simulation(domain=(.012, .011, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec')
    for x0, x1, y0, y1, sigma in ((2., 4.4, 5.288, 5.712, 4e4), (4.4, 4.5, 5.2, 5.5, below), (4.4, 4.5, 5.5, 5.8, above)):
        sim.add_thin_conductor(Box((x0*1e-3, (y0 + moved)*1e-3, .004), (x1*1e-3, (y1 + moved)*1e-3, .004)),
                               sigma_bulk=sigma, thickness=1e-5)
    film = realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film[1]
    np.testing.assert_allclose(film[5, 5, 4], (below + above)/2 * 1e-2 / 2, rtol=1e-4)


def test_k7_the_pieces_of_a_cut_film_report_its_area():
    """Both pieces of a film narrower than a cell hold its one row of cells, each by the area that it covers there."""
    def film(*pieces):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec')
        for lo, hi in pieces:
            sim.add_thin_conductor(Box((lo*1e-3, .002, .004), (hi*1e-3, .010, .004)), sigma_bulk=4e4, thickness=1e-5)
        return [entity.realized_footprint_area_m2 for entity in sim.realized_geometry().entities]
    np.testing.assert_allclose(film((4., 5.)), [8e-6], rtol=1e-6)
    np.testing.assert_allclose(film((4., 4.4), (4.4, 5.)), [3.2e-6, 4.8e-6], rtol=1e-6)


@pytest.mark.parametrize('axis', [0, 1])
def test_k7_dc_films_that_meet_round_a_period_keep_their_overlap(axis):
    """Together they are 17 cells long in a period of 12, so 5 cells hold two layers."""
    def load(*films):
        load = _film_load([(*x, *y) if axis == 0 else (*y, *x) for x, y in films], 0, (axis == 0, axis == 1))[axis]
        return load[:12, 6, 4] if axis == 0 else load[6, :12, 4]
    want = np.where(np.isin(np.arange(12), range(3, 8)), 800., 400.)
    first, second = ((0., 8.), (2., 10.)), ((3., 12.), (2., 10.))
    np.testing.assert_allclose(load(first, second), want, rtol=1e-6)
    np.testing.assert_allclose(load(((0., 8.), (2., 6.7)), ((0., 8.), (6.7, 10.)), second), want, rtol=1e-6)
    np.testing.assert_allclose(load(((0., 5.3), (2., 10.)), ((5.3, 8.), (2., 10.)), second), want, rtol=1e-6)


@pytest.mark.parametrize('period', [12, 48])
def test_k7_dc_film_overlap_does_not_depend_on_the_other_period(period):
    """An overlap of 8 nm along x is one, however long the period along y is."""
    sim = Simulation(domain=(.012, period*1e-3, .008), dx=.001, freq_max=1e10, snap='declared',
                     boundary=BoundarySpec(x='pec', y='periodic', z='pec'))
    for a, b in ((2., 3.600008), (3.6, 3.95)):
        sim.add_thin_conductor(Box((a*1e-3, .002, .004), (b*1e-3, .010, .004)), sigma_bulk=4e4, thickness=1e-5)
    film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
    np.testing.assert_allclose(np.asarray(film[0])[2:5, 6, 4], [400., 800., 0.], rtol=1e-6)


@pytest.mark.parametrize('axis', [0, 1])
def test_k7_dc_film_cut_beside_unequal_cells_keeps_its_load(axis):
    """A strip 1.01 mm wide whose middle lies between two cells, on a wider film, whole and cut across."""
    widths = np.array([1., 1., 1., 1.2, 1., 1., 1., .9, .9, 1., 1., 1.])*1e-3

    def load(*films):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec',
                         **{('dx_profile', 'dy_profile')[axis]: widths})
        for across, along in films:
            box = (across, along) if axis == 0 else (along, across)
            sim.add_thin_conductor(Box((box[0][0]*1e-3, box[1][0]*1e-3, .004), (box[0][1]*1e-3, box[1][1]*1e-3, .004)),
                                   sigma_bulk=4e4, thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=True).materials.sigma_film
        return np.asarray(film[axis])[:, :, 4]
    under, strip = ((2., 9.), (2., 10.)), (3.67, 4.68)
    whole = load(under, (strip, (2., 10.)))
    assert whole.max() == pytest.approx(800., rel=1e-6)
    np.testing.assert_allclose(load(under, (strip, (2., 6.)), (strip, (6., 10.))), whole, rtol=1e-6)


@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('seed', range(4))
def test_k7_a_cut_film_loads_a_cell_no_less_than_the_whole_and_no_more_than_its_pieces(seed, periodic):
    """Random films with ends on shared lines, each cut up to four times there or elsewhere, also round a period."""
    from rfx.model.film_geometry import prepare_film_footprints
    kind = 'periodic' if periodic else 'pec'

    def loads(films):
        """The number of layers that load each cell, and the films that hold it one by one."""
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared',
                         boundary=BoundarySpec(x=kind, y=kind, z='pec'))
        for x0, x1, y0, y1 in films:
            sim.add_thin_conductor(Box((x0*1e-3, y0*1e-3, .004), (x1*1e-3, y1*1e-3, .004)),
                                   sigma_bulk=4e4, thickness=1e-5)
        found = prepare_film_footprints(sim._thin_conductors, sim._build_realized_grid()).values()
        held = [np.asarray(film.mask).any(axis=2) for film in found]
        return sum(h*(1. if film.share is None else film.share) for h, film in zip(held, found)), held

    rng, compared = np.random.default_rng(seed), 0
    for _ in range(12):
        lines = np.round(np.concatenate([rng.uniform(2., 9., 2), [4.5]]), 3) + (rng.integers(12) if periodic else 0)
        films, cut, owner = [], [], []
        for number in range(3):
            starts, sizes = rng.choice(lines, 2), rng.uniform(.3, 3., 2)
            low = np.where(rng.random(2) < .5, starts, starts - sizes)
            films.append((low[0], low[0] + sizes[0], low[1], low[1] + sizes[1]))
            pieces = [films[-1]]
            for _ in range(rng.integers(0, 5)):
                x0, x1, y0, y1 = pieces.pop(int(rng.integers(len(pieces))))
                lo, hi, across = (x0, x1, 0) if rng.random() < .5 else (y0, y1, 1)
                at = rng.choice(lines) if rng.random() < .7 else rng.uniform(lo, hi)
                if not lo + .05 < at < hi - .05:
                    at = hi
                parts = [(x0, at, y0, y1), (at, x1, y0, y1)] if across == 0 else [(x0, x1, y0, at), (x0, x1, at, y1)]
                pieces += parts if at < hi else parts[:1]
            cut += pieces
            owner += [number]*len(pieces)
        (whole, held), (pieces_load, parts_held) = loads(films), loads(cut)
        one_by_one = sum(h.astype(float) for h in parts_held)
        assert np.all(pieces_load <= one_by_one + 1e-6)
        alike = np.all([held[k] == np.any([h for h, o in zip(parts_held, owner) if o == k], axis=0)
                        for k in range(3)], axis=0)
        assert np.all((pieces_load >= whole - 1e-6)[alike])
        right = alike & (one_by_one == whole)
        np.testing.assert_allclose(pieces_load[right], whole[right], rtol=1e-6)
        compared += int((alike & (one_by_one > whole + .5)).sum())
    assert compared > 5


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('length', [12, 48])
def test_k7_two_dc_films_on_one_outline_are_two_layers(axis, length):
    """Two strips 8 nm wide on each other, of two metals in either order, in a period of 12 or 48 mm."""
    def load(*metals):
        size = [.012, .012, .008]
        size[axis] = length*1e-3
        sim = Simulation(domain=tuple(size), dx=.001, freq_max=1e10, snap='declared',
                         boundary=BoundarySpec(z='pec', **{'xy'[axis]: 'periodic', 'yx'[axis]: 'pec'}))
        lo, hi = [.002, .002, .004], [.010, .010, .004]
        lo[axis], hi[axis] = .0036, .003600008
        for metal in metals:
            sim.add_thin_conductor(Box(tuple(lo), tuple(hi)), sigma_bulk=metal, thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.asarray(film[axis])[(3, 6, 4) if axis == 0 else (6, 3, 4)]
    assert load(4e4) == pytest.approx(400., rel=1e-6)
    np.testing.assert_allclose([load(4e4, 4e4), load(4e4, 1e3), load(1e3, 4e4)], [800., 410., 410.], rtol=1e-6)


def test_k7_dc_film_piece_is_joined_to_the_box_of_its_own_width():
    """Two films of different width are cut on one line, and a third ends there; each cut film stays one film."""
    def load(*films):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec')
        for x, y, sigma in films:
            sim.add_thin_conductor(Box((x[0]*1e-3, y[0]*1e-3, .004), (x[1]*1e-3, y[1]*1e-3, .004)),
                                   sigma_bulk=sigma, thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.asarray(film[0])[3, 5, 4]
    first, second, third = ((3.1, 3.6), (2., 9.), 1e4), ((3.4, 3.7), (3., 8.), 8e4), ((3.45, 9.), (1., 10.), 2e4)
    assert load(first, second, third) == pytest.approx(1100., rel=1e-6)
    pieces = [(x, *film[1:]) for film in (first, second) for x in ((film[0][0], 3.45), (3.45, film[0][1]))]
    for order in ((0, 1, 2, 3, 4), (4, 2, 1, 3, 0), (3, 0, 4, 1, 2)):
        np.testing.assert_allclose(load(*([*pieces, third][n] for n in order)), 1100., rtol=1e-6)


def test_k7_dc_film_pieces_of_two_metals_share_a_cell_by_their_area():
    """The cell from 3 to 4 holds 0.6 of the first film and 0.3 of the second; no value of either makes a jump."""
    def load(first, second):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec')
        for (a, b), sigma in (((2.e-3, 3.6e-3), first), ((3.6e-3, 3.9e-3), second)):
            sim.add_thin_conductor(Box((a, .002, .004), (b, .010, .004)), sigma_bulk=sigma, thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.asarray(film[0])[2:5, 6, 4]
    np.testing.assert_allclose(load(4e4, 4e4), [400., 400., 0.], rtol=1e-6)
    np.testing.assert_allclose(load(4e4, 4.004e4), [400., 400. + .4/3, 0.], rtol=1e-6)
    np.testing.assert_allclose(load(1e4, 9e4), [100., (100.*2 + 900.)/3, 0.], rtol=1e-6)


@pytest.mark.parametrize('axis', [0, 1])
def test_k7_dc_film_in_two_pieces_is_the_same_under_every_transform(axis):
    """The pieces read one traced thickness each for themselves."""
    def record(q, cut=True):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec')

        def at(x, y, z):
            return tuple(v*1e-3 for v in ((x, y, z) if axis == 0 else (y, x, z)))
        for a, b in ((2., 3.7), (3.7, 3.95)) if cut else ((2., 3.95),):
            sim.add_thin_conductor(Box(at(a, 2, 4), at(b, 10, 4)), sigma_bulk=4e4, thickness=q[0])
        name = ('ex', 'ey')[axis]
        sim.add_source(at(3, 6, 3), name, amplitude_kind='field', waveform=lambda t: jnp.where(t == 0., 1., 0.))
        sim.add_probe(at(3, 6, 5), name)
        return sim.forward(n_steps=6, skip_preflight=True, checkpoint=False).time_series[:, 0]
    q = jnp.array([1e-5])
    plain, whole = record(q), record(q, cut=False)
    value, slope = jax.jvp(record, (q,), (q,))
    whole_slope = jax.jvp(lambda v: record(v, cut=False), (q,), (q,))[1]
    peak = float(abs(whole).max())
    assert peak > 1e-3
    for other in (whole, value, jax.jit(record)(q), jax.vmap(record)(q[None])[0]):
        np.testing.assert_allclose(other, plain, rtol=0, atol=9*2**-23*peak)
    np.testing.assert_allclose(slope, whole_slope, rtol=0, atol=1e-5*float(abs(whole_slope).max()))


def test_k7_dc_film_corner_keeps_one_of_its_two_films():
    """Two strips meet at a right angle inside one cell; either may be the longer one."""
    u, x, v, y = 6.65, 6.90, 6.55, 6.75
    for films in ([(2., u, v, y), (u, x, 2., y)], [(2., x, v, y), (u, x, 2., v)]):
        load = _film_load(films, 0, (False, False))
        assert load[0, 6, 7, 4] == load[1, 7, 6, 4] == pytest.approx(200., rel=1e-6)
        assert load.max() <= 400.0001


class _Frame:
    """A film with a rectangular hole; it reports the bounds of its outer edge."""

    def __init__(self, outer, hole):
        self.outer, self.hole = outer, hole

    def bounding_box(self):
        return self.outer.bounding_box()

    def mask_on_coords(self, x, y, z):
        return self.outer.mask_on_coords(x, y, z) & ~self.hole.mask_on_coords(x, y, z)

    def footprint_area(self, normal):
        return self.outer.footprint_area(normal) - self.hole.footprint_area(normal)


@pytest.mark.parametrize('hole', [(4., 8.), (4., 11.7), (.3, 7.)])
@pytest.mark.parametrize('shift', [-5, 0, 4])
def test_k7_dc_film_frame_over_a_period_keeps_its_filled_hole(shift, hole):
    left, right = hole

    def load(framed):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared',
                         boundary=BoundarySpec('periodic', 'pec', 'pec'))
        outer, hole = (Box(((a + shift)*1e-3, c*1e-3, .004), ((b + shift)*1e-3, d*1e-3, .004))
                       for a, b, c, d in ((0, 12, 1, 11), (left, right, 4, 8)))
        for shape in ([_Frame(outer, hole), hole] if framed else [outer]):
            sim.add_thin_conductor(shape, sigma_bulk=4e4, thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.stack([np.asarray(film[c]) for c in (0, 1)])
    whole = load(False)
    assert whole.any()
    np.testing.assert_array_equal(load(True), whole)


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_k7_dc_film_slot_beside_a_disc_stays_open(axis):
    """The disc ends more than four cells before the slot on its line, but its bounds reach across it."""
    def turned(*v):
        return tuple(np.roll(np.array(v)*1e-3, axis).tolist())

    def third(disc):
        sim = Simulation(domain=turned(20, 20, 8), dx=.001, freq_max=1e10, snap='declared', boundary='pec')
        shapes = [Box(turned(a, 14, 4), turned(b, 19, 4)) for a, b in ((13.2, 14.95), (15.25, 19))]
        if disc:
            shapes.append(Cylinder(turned(8, 8, 4), .0077, 0., 'zxy'[axis]))
        for shape in shapes:
            sim.add_thin_conductor(shape, sigma_bulk=4e4, thickness=1e-5)
        sim.add_source(turned(15, 15, 3), 'e'+'xyz'[axis], amplitude_kind='field',
                       waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe(turned(15, 15, 5), 'e'+'xyz'[axis])
        return np.asarray(sim.run(n_steps=4, compute_s_params=False, skip_preflight=True).time_series)[2, 0]
    np.testing.assert_allclose([third(False), third(True)], (.99/np.sqrt(3))**4, rtol=2e-6)


@pytest.mark.parametrize('turns', [-6, 0, 5])
def test_k7_dc_film_meets_at_a_single_precision_end_after_periods(turns):
    """Both pieces are drawn to the same single-precision number, which is no cell boundary."""
    lo, cut, hi = (np.float32((v + 12*turns)*1e-3) for v in (9, 15.25, 19))
    def load(*spans):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared',
                         boundary=BoundarySpec('periodic', 'pec', 'pec'))
        for a, b in spans:
            sim.add_thin_conductor(Box((a, .002, .004), (b, .009, .004)), sigma_bulk=4e4, thickness=1e-5)
        film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.asarray(film[0])
    whole = load((lo, hi))
    assert set(np.flatnonzero(whole[:, 5, 4] == 0)) == {7, 8}
    np.testing.assert_array_equal(load((lo, cut), (cut, hi)), whole)


def test_k7_dc_film_vmap_uses_separated_masks():
    from rfx.core.yee import init_materials
    from rfx.vmap_sweep import _apply_batched_thin_conductors
    sim, grid, _, root, _ = film_pair(False, ((.005, .0099), (.0102, .015)))
    vacuum = init_materials(grid.shape)
    batch = [jnp.stack([a, a]) for a in (vacuum.eps_r, vacuum.sigma, vacuum.mu_r)]
    _, _, _, film = _apply_batched_thin_conductors(sim, grid, *batch)
    for expected, actual in zip(root.materials.sigma_film, film):
        if expected is not None:
            np.testing.assert_array_equal(actual[0], expected)
            np.testing.assert_array_equal(actual[1], expected)


def test_k7_dc_film_preflight_reports_solved_area():
    sim, _, _, _, _ = film_pair(False, ((.005, .0099), (.0102, .015)))
    findings = sim.preflight(check_ntff=False, check_resolution=False).by_code('dc_film_area')
    later = [f for f in findings if f.loc == 'thin_conductors[1]']
    assert len(later) == 1
    assert 'A_r=1.6e-05' in str(later[0])


def test_k7_dc_film_continuation_defers_pair_area():
    class Rectangle:
        inner = Box((.002, .01049, .004), (.006, .01451, .004))

        def bounding_box(self):
            return self.inner.bounding_box()

        def mask_on_coords(self, *coords):
            return self.inner.mask_on_coords(*coords)

        def footprint_area(self, normal):
            assert normal == 2
            return .004 * .00402

    sim = Simulation(5e9, (.020, .020, .020), dx=.001, boundary='cpml',
                     cpml_layers=8, snap='strict')
    for shape in (Box((.002, .005, .004), (.006, .010, .004)), Rectangle()):
        sim.add_thin_conductor(shape, sigma_bulk=1000., thickness=1e-5)
    root = C.realized_conductors(sim, sim._build_realized_grid())
    assert [int(np.asarray(root.geometry_masks[id(tc)]).sum())
            for tc in sim._thin_conductors] == [20, 16]


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('intervals', [((.005, .015),),
    ((.005, .010), (.010, .015)), ((.005, .011), (.010, .015)),
    ((.003, .006), (.012, .015))])
def test_k7_dc_film_unchanged_folds(graded, intervals):
    from rfx.core.yee import init_materials
    sim, grid, _, root, _ = film_pair(graded, intervals)
    old = init_materials(grid.shape)
    for tc in sim._thin_conductors:
        old, _ = apply_thin_conductor(grid, tc, old, snap=sim._snap)
    for before, after in zip(old.sigma_film, root.materials.sigma_film):
        if before is not None:
            np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize('normal,tangent', [(0, 1), (1, 2), (2, 0)])
@pytest.mark.parametrize('different_plane', [False, True])
def test_k7_dc_film_faces_and_planes(normal, tangent, different_plane):
    sim = model(domain=(.020, .020, .020))
    for i, (lo, hi) in enumerate(((.005, .0099), (.0102, .015))):
        low, high = [.002]*3, [.006]*3
        low[normal] = high[normal] = .004 + i*.001*different_plane
        low[tangent], high[tangent] = lo, hi
        sim.add_thin_conductor(Box(tuple(low), tuple(high)), sigma_bulk=1000., thickness=1e-5)
    root = C.realized_conductors(sim, sim._build_realized_grid())
    actual = [np.asarray(root.geometry_masks[id(tc)]) for tc in sim._thin_conductors]
    assert actual[0].sum() == 20
    assert actual[1].sum() == (20 if different_plane else 16)


@pytest.mark.parametrize('near', [False, True])
def test_k7_dc_film_traced_pair_refused_by_name(near):
    from rfx.model.materials import assemble_cells

    def fold(profile):
        sim = Simulation(5e9, (.008, .020, .008), dx=.001, boundary='pec',
                         dy_profile=profile, snap='declared')
        for lo, hi in ((.005, .0099), (.0102 if near else .013, .018)):
            sim.add_thin_conductor(Box((.002, lo, .004), (.006, hi, .004)),
                                   sigma_bulk=1000., thickness=1e-5)
        return assemble_cells(sim, sim._build_realized_grid())[0].sigma_film

    if near:
        with pytest.raises(Exception, match=r'thin_conductor\[0\].*thin_conductor\[1\].*concrete'):
            jax.block_until_ready(jax.jit(fold)(jnp.full(20, .001)))
    else:
        jax.block_until_ready(jax.jit(fold)(jnp.full(20, .001)))


def test_k7_dc_film_on_a_traced_periodic_mesh_is_refused_by_name():
    from rfx.model.materials import assemble_cells

    def fold(profile):
        sim = Simulation(5e9, (.008, .020, .008), dx=.001, dx_profile=profile, snap='declared',
                         boundary=BoundarySpec(x='pec', y='periodic', z='pec'))
        sim.add_thin_conductor(Box((.002, 0., .004), (.006, .0194, .004)), sigma_bulk=1000., thickness=1e-5)
        return assemble_cells(sim, sim._build_realized_grid())[0].sigma_film

    with pytest.raises(NotImplementedError, match='periodic'):
        jax.jit(fold)(jnp.full(8, .001))


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('location', ['inside', 'seam'])
@pytest.mark.parametrize('k', range(21))
@pytest.mark.parametrize('gap', [0., .0005])
def test_k4_staged_slabs(monkeypatch, graded, location, k, gap):
    if len(jax.devices('cpu')) < 2:
        pytest.skip('requires two CPU devices')
    sim = model(graded, domain=(.020, .020, .008))
    grid = sim._build_realized_grid()
    per = (grid.shape[0] + 1)//2
    b = (.010 if location == 'seam' else .005) + k*.0000473
    for lo, hi in ((b-.005, b), (b+gap, b+.005)):
        sim.add_thin_conductor(Box((lo, .004, .004), (hi, .015, .004)),
                               sigma_bulk=5.8e7, thickness=1e-5)
    expected = C.solve_conductors(sim, grid, nonuniform=graded).pec_edges
    staged = []
    from rfx.stepping import slab_wrap
    original = C.stage_distributed_edges if graded else slab_wrap.cut

    class Staged(Exception):
        pass

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        if graded or args[2] == 'pec_edge':
            staged.extend(result)
            raise Staged
        return result

    monkeypatch.setattr(C if graded else slab_wrap, 'stage_distributed_edges' if graded else 'cut', capture)
    sim.add_source((.003, .003, .002), 'ez', amplitude_kind='field')
    with pytest.raises(Staged):
        sim.run(n_steps=2, devices=jax.devices('cpu')[:2], compute_s_params=False, skip_preflight=True)
    for actual, reference in zip(staged, expected):
        actual, reference = np.asarray(actual), np.asarray(reference)
        local = actual.shape[0]//2
        oracle = np.zeros((2, local, *actual.shape[1:]), bool)
        for rank in range(2):
            for li in range(local):
                gi = rank*per + li - 1
                if 0 <= gi < grid.shape[0]:
                    oracle[rank, li] = reference[gi]
                elif grid.shape[0] <= gi < 2*per:
                    oracle[rank, li] = True
        np.testing.assert_array_equal(actual, oracle.reshape(actual.shape))
        owned = actual.reshape(2, local, *actual.shape[1:])[:, 1:-1]
        np.testing.assert_array_equal(owned.reshape(-1, *actual.shape[1:])[:grid.shape[0]], reference)


@pytest.mark.parametrize('intervals', [
    ((.005, .010), (.011, .015)), ((.005, .010), (.0105, .015)),
    ((.005, .0095), (.0095, .015)), ((.005, .0094), (.0094, .015)),
    ((.005, .0096), (.0096, .015)), ((.005, .010), (.010, .015)),
    ((.005, .011), (.010, .015)), ((.005, .010), (.0115, .015)),
    ((.005, .010), (.012, .015)), ((.003, .006), (.007, .010), (.011, .014)),
    ((.011, .015), (.005, .010)), ((.005, .0099), (.0101, .015)),
])
@pytest.mark.parametrize('route', ['thin', 'add', 'mixed'])
def test_realization_stopgap_cases(intervals, route):
    sim = model(domain=(.020, .020, .020))
    for i, (lo, hi) in enumerate(intervals):
        box = Box((.010, lo, .005), (.010, hi, .015))
        if route == 'add' or route == 'mixed' and i == 1:
            sim.add(box, material='pec')
        else:
            sim.add_thin_conductor(box, sigma_bulk=5.8e7, thickness=35e-6)
    grid = sim._build_realized_grid()
    root = C.realized_conductors(sim, grid)
    y = np.array([grid.node_of(1, j) for j in range(grid.shape[1])])
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    expected = np.zeros(len(y), bool)
    for lo, hi in merged:
        expected[:-1] |= (y[:-1] >= lo-1e-12) & (y[1:] <= hi+1e-12)
    np.testing.assert_array_equal(root.pec_edges[1][10, :, 10], expected)


@pytest.mark.parametrize('cover', [(.009, .012), (.010, .011), (.004, .016), 'partial'])
def test_realization_cover(cover):
    sim = model(domain=(.020, .020, .020))
    for lo, hi in ((.005, .010), (.011, .015)):
        sim.add(Box((.010, lo, .005), (.010, hi, .015)), material='pec')
    lo, hi = (.009, .012) if cover == 'partial' else cover
    sim.add(Box((.010, lo, .005), (.010, hi, .010 if cover == 'partial' else .015)), material='pec')
    root = C.realized_conductors(sim, sim._build_realized_grid())
    assert np.flatnonzero(np.asarray(root.pec_edges[1])[10, 10]).tolist() == (
        [5, 6, 7, 8, 9, 10] if cover == 'partial' else list(range(5, 16)))


@pytest.mark.parametrize('normal,tangent', [(0, 1), (1, 2), (2, 0)])
@pytest.mark.parametrize('different_plane', [False, True])
def test_realization_axes(normal, tangent, different_plane):
    grid, coords, sizes, _ = lattice(False, False)
    rows = []
    for i, (lo, hi) in enumerate(((.001, .003), (.004, .006))):
        low, high = [.001]*3, [.006]*3
        low[normal] = high[normal] = .003 + (i*.001 if different_plane else 0.)
        low[tangent], high[tangent] = lo, hi
        rows.append(sheet_spec_from_shape(Box(tuple(low), tuple(high)), coords, sizes, grid=grid))
    actual = masks(rows)
    same(actual, tuple(a | b for a, b in zip(masks(rows[:1]), masks(rows[1:]))))


def test_realization_swapped_box_remains_refused():
    grid, coords, sizes, _ = lattice(False, False)
    with pytest.raises(ValueError, match='footprint rasterizes to ZERO nodes'):
        sheet_spec_from_shape(Box((.004, .015, .006), (.004, .011, .002)), coords, sizes, grid=grid)


def test_traced_bounds_touch_without_python_branch():
    from rfx.geometry.rasterize_grid import sheet_footprint_traced
    from rfx.materials.thin_conductor import SheetImpedanceSpec
    _, coords, sizes, _ = lattice(False, False)

    @jax.jit
    def joined(gap):
        rows = []
        for lo, hi in ((.005, .0104), (.0104+gap, .015)):
            mask, drawn = sheet_footprint_traced(
                Box((.004, lo, .002), (.004, hi, .006)), coords, 0, sizes, with_drawn=True)
            rows.append(SheetImpedanceSpec(mask, 0, 1., mask.astype(float), drawn=drawn))
        return build_sheet_impedance_ctx(rows).mask_ey[4, 10, 4]

    assert bool(joined(0.))
    assert not bool(joined(.0005))


def test_realization_former_seam_case():
    sim = model(periodic=True, domain=(.020, .020, .020))
    for lo, hi in ((.015, .020), (.001, .005)):
        sim.add_thin_conductor(Box((.010, lo, .005), (.010, hi, .015)),
                               sigma_bulk=5.8e7, thickness=35e-6)
    root = C.realized_conductors(sim, sim._build_realized_grid())
    assert np.flatnonzero(np.asarray(root.pec_edges[1])[10, :, 10]).tolist() == [
        1, 2, 3, 4, 15, 16, 17, 18, 19]


def test_realization_different_normals():
    sim = model(domain=(.020, .020, .020))
    sim.add(Box((.010, .005, .005), (.010, .010, .015)), material='pec')
    sim.add(Box((.005, .011, .005), (.015, .011, .015)), material='pec')
    root = C.realized_conductors(sim, sim._build_realized_grid())
    expected = tuple(a | b for a, b in zip(masks(root.sheets[:1]), masks(root.sheets[1:])))
    same(root.pec_edges, expected)


@pytest.mark.parametrize('graded', [False, True])
def test_drawn_carrier_and_copies(graded):
    sim = model(graded)
    sim.add(Box((.004, .005, .002), (.004, .010, .006)), material='pec')
    root = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=graded)
    sp, = root.sheets
    assert sp.drawn[0] is None
    assert sp.drawn[1][:2] == (.005, .010)
    assert all(isinstance(value, float) for row in sp.drawn if row is not None for value in row)
    assert sp.drawn[1][2] == 1e-6 * min(lattice(graded, False)[2][1])
    assert replace(sp, footprint=sp.footprint).drawn == sp.drawn
    interior = sim._campaign_ctx().interior_pec_entries()
    assert interior[0].sheet.drawn == sp.drawn


@pytest.mark.parametrize('kind', ['pec', 'f0'])
@pytest.mark.parametrize('case', ['gap', 'touch', 'different_planes'])
def test_f1_2d_run(kind, case):
    sim = Simulation(freq_max=30e9, domain=(.020, .020, .001), dx=.001,
                     snap="declared",
                     boundary='pec', mode='2d_tmz')
    for i, (lo, hi) in enumerate(((.003, .008), (.008 if case == 'touch' else .009, .015))):
        x = .015 if case == 'different_planes' and i else .010
        shape = Box((x, lo, 0), (x, hi, .001))
        if kind == 'pec':
            sim.add(shape, material='pec')
        else:
            sim.add_thin_conductor(shape, sigma_bulk=5.8e7, surface_impedance_f0=15e9)
    sim.add_source((.006, .010, 0), 'ez', amplitude_kind='field')
    sim.add_probe((.007, .012, 0), 'ez')
    grid = sim._build_realized_grid()
    root = C.realized_conductors(sim, grid)
    if kind == 'pec':
        edges = realized_pec_edge_masks(None, root.sheets, periodic=(False, False, True))
    else:
        ctx = build_sheet_impedance_ctx(root.sheet_specs, periodic=(False, False, True))
        edges = (ctx.mask_ex, ctx.mask_ey, ctx.mask_ez)
    assert bool(edges[1][10, 8, 0]) == (case == 'touch')
    sim.run(n_steps=3, skip_preflight=True)


def test_f1_tfsf_forward():
    sim = Simulation(freq_max=10e9, domain=(.030, .006, .006), dx=.001,
                     boundary='cpml', cpml_layers=8, mode='3d')
    for x in (.012, .018):
        sim.add(Box((x, -1, -1), (x, 1, 1)), material='pec')
    sim.add_tfsf_source(f0=5e9, bandwidth=.3, amplitude=1., polarization='ez', direction='+x')
    sim.add_probe((.008, .003, .003), component='ez')
    sim.forward(n_steps=3, skip_preflight=True)


@pytest.mark.parametrize('touch', [False, True])
def test_f1_tfsf_wrap_masks(touch):
    from rfx.boundaries.tfsf import boundary_flags
    sim = Simulation(freq_max=10e9, domain=(.030, .006, .006), dx=.001,
                     boundary='cpml', cpml_layers=8)
    sim.add_tfsf_source(f0=5e9, bandwidth=.3, polarization='ez', direction='+x')
    grid = sim._build_realized_grid()
    coords, sizes = coords_from_uniform_grid(grid), cell_sizes_from_uniform_grid(grid)
    period = grid.shape[1] * grid.dx
    y = np.asarray(coords.y)
    split = .5 * grid.dx if touch else 0.
    intervals = ((y[-4], y[-1] + split), (y[0] - split, y[3]))
    rows = [sheet_spec_from_shape(Box((.012, lo, .002), (.012, hi, .004)),
            coords, sizes, grid=grid) for lo, hi in intervals]
    from rfx.sources.tfsf import init_tfsf
    cfg, _ = init_tfsf(grid.nx, grid.dx, grid.dt, ny=grid.ny, nz=grid.nz,
                       cpml_layers=8, f0=5e9, bandwidth=.3, polarization='ez', direction='+x', dtype='float32')
    flags, _ = boundary_flags(cfg, grid)
    assert flags == (False, True, True)
    assert 'y' not in grid.periodic_axes
    assert rows[0].drawn[1][3] == pytest.approx(period, rel=1e-14)
    assert y[-1] + grid.dx == pytest.approx(y[0] + period, rel=1e-14)
    edges = realized_pec_edge_masks(None, rows, periodic=flags)
    ix, iz = int(np.flatnonzero(np.isclose(coords.x, .012))[0]), int(np.flatnonzero(np.isclose(coords.z, .003))[0])
    assert bool(edges[1][ix, -1, iz]) == touch


def test_f1_declared_periodic_carrier():
    grid, _, _, _ = lattice(False, True)
    row, = specs(((.005, .010),), periodic=True)
    for axis in grid.periodic_axes:
        t = 'xyz'.index(axis)
        assert row.drawn[t][3] == pytest.approx(grid.domain[t], rel=1e-14)


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('case,ends', [('gap', (True, True)), ('touch', (False, False)),
                                      ('off_mesh_touch', (False, False)), ('indices', (False, False))])
def test_f1_solved_spans(graded, case, ends):
    from rfx.mesh_edges import solved_sheet_span
    sim = model(graded)
    grid = sim._build_realized_grid()
    y = np.asarray(lattice(graded, False)[1].y)
    split = .0095 if case == 'off_mesh_touch' else .010
    intervals = ((.005, split), (.011 if case == 'gap' else split, .015))
    if case == 'indices':
        rows = [SheetSpec.from_node_ranges(grid.shape, normal_axis=0, plane=4,
                in_plane_ranges=(interval, (2, 6))) for interval in ((5, 10), (11, 15))]
        from rfx.boundaries.pec import _sheet_edge_masks
        edges = _sheet_edge_masks(rows, grid.shape, (False, False, False))
        spans = [solved_sheet_span(row.footprint, 1, y, lo, hi, .020, union=edges)
                 for row, (lo, hi) in zip(rows, ((y[5], y[10]), (y[11], y[15])))]
    else:
        for lo, hi in intervals:
            sim.add(Box((.004, lo, .002), (.004, hi, .006)), material='pec')
        root = C.realized_conductors(sim, grid, nonuniform=graded)
        spans = [sheet.solved_spans[1] for sheet in root.sheets]
    assert (spans[0].free_hi, spans[1].free_lo) == ends


def _metal_load(films, **mesh):
    """The conductivity of the tangential edges under films ``(x0, x1, y0, y1, sigma)`` with ends in mm."""
    sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=1e10, snap='declared', boundary='pec', **mesh)
    for x0, x1, y0, y1, sigma in films:
        sim.add_thin_conductor(Box((x0*1e-3, y0*1e-3, .004), (x1*1e-3, y1*1e-3, .004)), sigma_bulk=sigma, thickness=1e-5)
    grid = sim._build_realized_grid()
    return np.stack(C.realized_conductors(sim, grid, nonuniform=bool(mesh)).materials.sigma_film[:2])


@pytest.mark.parametrize('apart', [9e-12, 12.5e-12])
def test_k7_dc_film_cut_in_another_row_leaves_two_ends_apart(apart):
    """The strip is cut between two ends 18 or 25 fm apart, seen along its line, and touches neither film."""
    at, strip = 4.499, (2.499, 10.499, 8., 10., 4e4)
    films = [(3.504, at - apart, 2., 7., 4e4), (at + apart, 5.494, 2., 7., 4e4)]
    pieces = [(strip[0], at, *strip[2:]), (at, *strip[1:])]
    np.testing.assert_array_equal(_metal_load(films + pieces), _metal_load([*films, strip]))


def test_k7_dc_film_divides_by_joints_as_long_as_drawn_in_an_oblong_cell():
    """In a 2 mm by 1 mm cell one film joins two others over 0.2 mm each, one along x and one along y."""
    def load(first, second):
        return _metal_load([(2., 4.4, 3., 5.4, 4e4), (4.4, 4.8, 5.2, 5.4, first), (4.2, 4.4, 5.4, 5.8, second)],
                           dx_profile=np.array([1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1])*1e-3)
    one = load(4e3, 8e4)
    np.testing.assert_allclose(one[1, 5, 5, 4], 280., rtol=1e-5)
    np.testing.assert_allclose(load(8e4, 4e3)[1, 5, 5, 4], 280., rtol=1e-5)


def test_k7_dc_films_with_ends_10_fm_apart_load_alike_in_any_order():
    """Joints of 20 fm: which of two ends 10 fm apart is declared first does not move their common place."""
    films = [(2., 4.4, 5.3, 5.7, 4e4), (4.4 + 1e-11, 4.55, 5.7 - 2e-11, 5.9, 4e3),
             (4.4 - 2e-11, 4.55, 5.7, 5.9, 8e4), (4.4, 4.99, 5.9, 5.998, 4e3)]
    np.testing.assert_allclose(_metal_load([films[k] for k in (1, 0, 2, 3)]), _metal_load(films), rtol=1e-6)


@pytest.mark.parametrize('mirrored', [False, True])
def test_k7_dc_film_past_a_wall_loads_as_one_that_ends_there(mirrored):
    """The part of a corner joint that reaches 0.2 mm into the wall changes no share between the metals."""
    def load(end):
        films = [(2., 4.4, 5.4, 12., 4e4), (4., 4.4, 5., 5.4, 8e4), (4.4, 4.8, 5.4, end, 4e3)]
        return _metal_load([(a, b, *((12. - d, 12. - c) if mirrored else (c, d)), sigma) for a, b, c, d, sigma in films])
    ends = load(12.)
    np.testing.assert_allclose(ends[1, 5, 6 if mirrored else 5, 4], 115., rtol=1e-5)
    np.testing.assert_allclose(load(12.2), ends, rtol=1e-6)


def _strip_load(films, cells, periodic, **mesh):
    """The conductivity of the y edges under films ``(x0, x1, y0, y1, sigma)`` in mm, ``cells`` cells long in y."""
    spec = dict(x='pec', y='periodic' if periodic else 'pec', z='pec')
    domain = (.012, .008, .001) if mesh else (.012, cells*1e-3, .008)
    sim = Simulation(domain=domain, dx=.001, freq_max=1e10, snap='declared', boundary=spec, **mesh)
    for x0, x1, a, b, sigma in films:
        corners = np.array([(x0, 4., a), (x1, 4., b)] if mesh else [(x0, a, 4.), (x1, b, 4.)])*1e-3
        sim.add_thin_conductor(Box(*map(tuple, corners)), sigma_bulk=sigma, thickness=1e-5)
    film = C.realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
    return np.asarray(film[2][:, 4, 0] if mesh else film[1][:, :, 4])


@pytest.mark.parametrize('moved', [0., .45, 7.8])
def test_k7_dc_film_cut_along_a_period_of_one_cell_keeps_its_load(moved):
    """Two films on each side of a narrow one, which is then cut across the period."""
    def load(*narrow):
        films = [(4.1, 4.4, .15, .8, 4e4), (4.6, 4.9, .15, .8, 4e4)]*2 + [(4.4, 4.6, *part, 4e4) for part in narrow]
        return _strip_load([(x0, x1, a + moved, b + moved, sigma) for x0, x1, a, b, sigma in films], 1, True)
    whole = load((.15, .8))
    np.testing.assert_allclose(whole[5], 600., rtol=1e-5)
    np.testing.assert_allclose(load((.15, .45), (.45, .8)), whole, rtol=1e-6)


@pytest.mark.parametrize('cells', [1, 2, 3])
def test_k7_dc_films_that_meet_in_a_corner_of_a_period_load_one_by_one(cells):
    """They touch in one point, so neither continues the other, however many periods the mesh repeats."""
    films = [(*x, a + k, b + k, 4e4) for k in range(cells)
             for x, a, b in (((3.51, 4.504), 0., .4), ((4.504, 5.495), .4, 1.))]
    np.testing.assert_allclose(_strip_load(films, cells, True)[5], 400., rtol=1e-5)


@pytest.mark.parametrize('moved', [0., 1e-10, .3])
@pytest.mark.parametrize('half,load', [(0., 200.), (7.5e-13, 400.), (-7.5e-13, 400.)])
def test_k7_dc_films_1_5_fm_apart_across_the_face_of_a_period_do_not_meet(half, load, moved):
    """The face lies within 1 fm of both ends, an overlap or a gap of 1.5 fm, and joins nothing."""
    films = [(4., 5., -.4 + moved, half + moved, 4e4), (4., 5., -half + moved, .4 + moved, 4e4)]
    np.testing.assert_allclose(_strip_load(films, 1, True)[5], load, rtol=1e-5)


@pytest.mark.parametrize('periods', [0, 2**14])
@pytest.mark.parametrize('cut', [(), (0.,), (-1.03e-10,)])
def test_k7_dc_films_drawn_many_periods_away_keep_the_gap_between_them(cut, periods):
    """Neither whole periods nor a film elsewhere closes a gap that the coordinates 16 m away just resolve."""
    from types import SimpleNamespace
    from rfx.model.film_geometry import cell_shares
    size, away = .001, periods*.001
    ends = (-.378, *cut, .2)
    films = [(4, -16.000352 + away, -16. + away), (4, -16. + 2.**-49 + away, -15.99973 + away),
             *((8, a*size, b*size) for a, b in zip(ends, ends[1:]))]
    held = np.zeros((len(films), 12, 1), dtype=bool)
    held[range(len(films)), [x for x, _, _ in films], 0] = True
    drawn = [SimpleNamespace(rectangular=True, drawn=((x*size, (x + 1)*size, 0.), (a, b, 0.))) for x, a, b in films]
    shares = cell_shares(held, drawn, (0, 1), [np.arange(12)*size, np.zeros(1)],
                         [np.full(12, size), np.array([size])], (None, size))
    np.testing.assert_array_equal(shares[:2, 4, 0], 1.)


def test_k7_films_near_the_tolerance_meet_alike_in_every_equivalent_drawing():
    """Ends 1 fm apart, give or take a float step: a mirror, another order or a film elsewhere changes no load."""
    from types import SimpleNamespace
    from rfx.model.film_geometry import cell_shares
    rng = np.random.default_rng(306)

    def load(size, films, elsewhere=((0., 1.),)):
        rows = [(4, *pair) for pair in films] + [(8, a * size, b * size) for a, b in elsewhere]
        held = np.zeros((len(rows), 12, 1), dtype=bool)
        held[range(len(rows)), [row[0] for row in rows], 0] = True
        drawn = [SimpleNamespace(rectangular=True, drawn=((x*size, (x + 1)*size, 0.), (a, b, 0.))) for x, a, b in rows]
        return cell_shares(held, drawn, (0, 1), [np.arange(12)*size, np.zeros(1)],
                           [np.full(12, size), np.array([size])], (None, size))[:, 4, 0].sum()

    loads = []
    for _ in range(300):
        size, step = rng.uniform(4e-4, 1.6e-3), rng.uniform(-.45, .45)
        a, b, cut = rng.uniform(.18, .4, 3) * size
        gap = 1e-12*size + step*np.spacing(size)
        films = [(-a, 0.), (gap, b)]
        if rng.random() < .5:
            end = np.spacing(size)*rng.uniform(.4, .9)
            films = [(-a, end), (-a, 0.), (gap + end/2, b)]
        loads.append(load(size, films))
        assert load(size, films, ((0., cut/size), (cut/size, 1.))) == pytest.approx(loads[-1], abs=1e-9)
        assert load(size, films[::-1]) == pytest.approx(loads[-1], abs=1e-9)
        assert load(size, [(-hi, -lo) for lo, hi in films]) == pytest.approx(loads[-1], abs=1e-9)
    assert min(loads) < 1.01 and max(loads) > 2.99


def test_k7_areas_that_pass_a_joint_of_any_length_stay_whole():
    """Chains of boxes hand their area to one holder or to two, through joints 1e-13 to 1 long, in any order."""
    from rfx.model.film_geometry import _areas_of_holders
    rng = np.random.default_rng(64)
    for _ in range(300):
        count = int(rng.integers(3, 8))
        holds = np.zeros(count, dtype=bool)
        holds[rng.choice(count, int(rng.integers(1, 3)), replace=False)] = True
        edges = np.concatenate([[0.], np.sort(rng.random(count - 1)), [1.]])
        areas = [[((lo, hi), (0., 1.))] for lo, hi in zip(edges, edges[1:])]
        lengths = 10.**rng.uniform(-13, 0, count - 1)
        order = rng.permutation(count)
        place = np.argsort(order)
        alike = [[(True, True)]*count for _ in range(count)]

        def shared(new):
            cell = [(bool(holds[n]),) for n in new]
            where = np.argsort(new)
            joints = [((where[n], where[n + 1], 0), length) for n, length in enumerate(lengths)]
            return _areas_of_holders(cell, [areas[n] for n in new], joints, alike)

        drawn = shared(range(count))
        assert drawn[holds].sum() == pytest.approx(1., abs=1e-14)
        np.testing.assert_allclose(shared(order)[place], drawn, rtol=0, atol=1e-14)
        first, last = np.flatnonzero(holds)[[0, -1]]
        if first != last:
            into = 0.
            for n in range(first + 1, last):
                left, right = (1/lengths[first:n]).sum(), (1/lengths[n:last]).sum()
                into += (edges[n + 1] - edges[n]) * right/(left + right)
            assert drawn[first] == pytest.approx(edges[first + 1] + into, rel=1e-12)


@pytest.mark.parametrize('pieces, value', [
    ('two metals', jnp.float32(1.0001e-5)), ('two metals', np.float32(1.0003460374718998e-5)),
    ('two metals', 1.000791962724179e-5), ('one strip', jnp.float32(1.1003345207427628e-5)),
    ('one strip', np.float32(1.100585996027803e-5)), ('whole films above', jnp.float32(1.0003739589592442e-5)),
    ('whole films across', jnp.float32(1.0003739589592442e-5)), ('whole numbers', np.float32(1e-5))])
def test_k7_many_shares_on_one_edge_add_alike_in_a_compiled_call(pieces, value):
    """Many equal films beside another metal in a cell, a strip in 41 pieces, whole films on two that share a cell."""
    mm = .001
    if pieces == 'two metals':
        films = [(4., 4.25, 64000., 1e-5)] + [(4.25, 5., 100., None)]*32
    elif pieces.startswith('whole films'):
        films = [(4., 4.25, 64000., 1e-5), (4.25, 5., 100., 1e-5)] + [
            (4., 5., 100., None) if pieces.endswith('above') else (5., 5., 100., None)]*32
    elif pieces == 'whole numbers':
        films = [(4., 4.24, 64000., 1e-5)] + [(4.24, 5., np.int32(100), None)]*32
    else:
        ends = [4.0625] + [4.9375 - .875*n*.004854044411331415 for n in range(40, -1, -1)]
        films = [(a, b, 20000., None) for a, b in zip(ends, ends[1:])]

    def record(value):
        sim = Simulation(domain=(9*mm, 8*mm, 8*mm), dx=mm, boundary='pec', freq_max=12e9, snap='declared')
        for a, b, sigma, own in films:
            bottom, top = (3.5, 4.5) if a == b else (4., 4.)
            sim.add_thin_conductor(Box((a*mm, 2*mm, bottom*mm), (b*mm, 6*mm, top*mm)), sigma_bulk=sigma,
                                   thickness=value if own is None else own)
        sim.add_source((5*mm, 4*mm, 3*mm), 'ey', amplitude_kind='field', waveform=lambda t: jnp.where(t == 0., 1., 0.))
        sim.add_probe((5*mm, 4*mm, 5*mm), 'ey')
        return sim.forward(n_steps=3, checkpoint=False, skip_preflight=True).time_series[:, 0]

    with jax.enable_x64(pieces == 'whole numbers'):
        plain = np.asarray(record(value))
        assert plain[-1] > 0
        for compiled in (jax.jit(record)(value), jax.vmap(record)(np.array([value]))[0]):
            np.testing.assert_array_equal(compiled, plain)


@pytest.mark.parametrize('end', [4.24, 5.])
@pytest.mark.parametrize('kind', [float, np.int32, np.float64])
def test_k7_numpy_values_of_a_film_leave_the_field_alike_in_a_compiled_call(kind, end):
    """Two waves nearly cancel on the second film, which shares a cell with the first one or stands on whole cells."""
    def record(thickness):
        widths = 1e-3*np.array([1., 1., 1.11, .89, .815, 1.185, 1., 1.])
        sim = Simulation(domain=(.009, .008, .008), dx=.001, dz_profile=widths, boundary='pec', freq_max=12e9,
                         snap='declared', precision='float32')
        for low, high, sigma, t in ((4., end, 64000., 1e-5), (end, 6. if end == 5. else 5., kind(100), thickness)):
            sim.add_thin_conductor(Box((low*1e-3, .002, .004), (high*1e-3, .006, .004)), sigma_bulk=sigma, thickness=t)
        for z, wave in ((.00311, lambda t: jnp.where(t == 0., 1., 0.)),
                        (.004, lambda t: jnp.where((t > 0.) & (t < 2.5e-12), -.036736, 0.))):
            sim.add_source((.005, .004, z), 'ey', amplitude_kind='field', waveform=wave)
        sim.add_probe((.005, .004, .004), 'ey')
        sim.add_energy_windows('w', [(1, 2, None)], loss=('thin_conductor[1]',))
        out = sim.forward(n_steps=2, checkpoint=False, skip_preflight=True)
        return out.time_series[:, 0], out.energy_windows['w'].loss['thin_conductor[1]'][0]

    with jax.enable_x64(True):
        thickness = np.float32(1.3e-5)
        plain, lost = map(np.asarray, record(thickness))
        field, loss = map(np.asarray, jax.jit(record)(thickness))
    assert plain[-1] != 0. and lost.max() > 0.
    np.testing.assert_array_equal(field, plain)
    np.testing.assert_allclose(loss, lost, rtol=1e-6)


def test_k7_a_film_on_another_plane_leaves_every_bit():
    from rfx.model.conductors import realized_conductors

    def load(x, y, films):
        sim = Simulation(domain=(9*x, 8*x, 8*x), dx=x, boundary='pec', freq_max=12e9, snap='declared')
        for a, b, z, sigma, thickness in films:
            sim.add_thin_conductor(Box((a*x, 2*x, z*x), (b*x, 6*x, z*x)), sigma_bulk=sigma, thickness=thickness)
        found = realized_conductors(sim, sim._build_realized_grid(), nonuniform=False).materials.sigma_film
        return np.asarray(found[1])[:, :, y]

    film = 4, 6, 4, 20000., jnp.float32(1.0040201232186519e-5)
    alone, beside = load(.001, 4, [film]), load(.001, 4, [film, (1, 3, 6, 100., 1e-5)])
    assert alone.max() > 0
    np.testing.assert_array_equal(beside, alone)


@pytest.mark.parametrize('end', [.9, .8, 1.3])
def test_k7_dc_films_of_a_2d_model_load_alike_for_any_drawn_height(end):
    def load(top):
        films = [(3.51, 4.504, 0., 1., 8e4), (2.51, 4.504, 0., top, 4e3), (4.504, 5.495, 0., 1., 4e3)]
        return _strip_load(films, 1, False, mode='2d_tmz')
    np.testing.assert_array_equal(load(end), load(1.))


def test_k7_films_along_a_period_of_one_cell_share_alike_wherever_the_period_starts():
    """In random drawings a move along the period keeps every share and a cut never lowers the load."""
    from types import SimpleNamespace
    from rfx.model.film_geometry import cell_shares
    rng, size = np.random.default_rng(5), .001

    def share(films, holds):
        held = np.zeros((len(films), 5, 1), dtype=bool)
        held[:, 2, 0] = holds
        drawn = [SimpleNamespace(rectangular=True, drawn=((x0, x1, 0.), (y0, y1, 0.))) for x0, x1, y0, y1 in films*size]
        return cell_shares(held, drawn, (0, 1), [np.arange(5)*size, np.zeros(1)], [np.full(5, size), np.array([size])],
                           (None, size))[:, 2, 0]

    shared = 0
    for _ in range(500):
        lines = np.round(rng.uniform(.05, .95, 4), 3)
        films = np.array([[*(2 + np.sort(rng.choice(lines, 2))), *np.sort(rng.choice([*lines, .02, .98], 2))]
                          for _ in range(4)])
        films = films[(films[:, 0] < films[:, 1]) & (films[:, 2] < films[:, 3])]
        if not len(films):
            continue
        holds = rng.random(len(films)) < .75
        holds[0] = True
        want = share(films, holds)
        shared += want.sum() < holds.sum() - .01
        np.testing.assert_allclose(share(films + [0., 0., *[rng.uniform(-2., 2.)]*2], holds), want, atol=1e-6)
        x0, x1, y0, y1 = films[0]
        middle = rng.choice([v for v in lines if y0 < v < y1] or [(y0 + y1)/2])
        cut = share(np.vstack([[x0, x1, y0, middle], [x0, x1, middle, y1], films[1:]]), np.r_[True, holds])
        assert cut.sum() >= want.sum() - 1e-6
    assert shared > 50
