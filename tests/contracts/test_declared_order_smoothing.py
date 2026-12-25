"""#2453: declared paint order and distant same-medium union contracts.
A and C in mesh_arrays overlap by 0.15 mm."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation, Sphere
from rfx.errors import RfxUnsupported
from rfx.geometry import smoothing
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.grid import Grid
from rfx.model import NominalProfile
from rfx.model.graded_grid import make_nonuniform_grid


MODES = (True, 'kottke_pec', 'full_tensor')


def grid_for(path='uniform', domain=.012):
    """Node 6 remains at 6 mm on the nonconstant physical widths."""
    if path == 'uniform':
        return Grid(freq_max=20e9, domain=(domain,) * 3, dx=.001, cpml_layers=0)
    profile = np.array([.001] * 4 + [.0008, .0012] * 2 + [.001] * 4)
    return make_nonuniform_grid((domain, domain), profile, .001, cpml_layers=0,
                               cpml_axes='', dx_profile=profile, dy_profile=profile)


def b1_shapes(sphere=False, with_a=True):
    a = (Box((.0013,) * 3, (.0031,) * 3), 4.)
    b = (Box((.0033,) * 3, (.0097,) * 3), 10.2)
    c = (Sphere((.0065,) * 3, .0013) if sphere else
         Box((.0052,) * 3, (.0078,) * 3), 4.)
    return ([a] if with_a else []) + [b, c]


def b3_shapes(sphere=False):
    if sphere:
        a = (Box((.002,) * 3, (.0053, .008, .008)), 4.)
        c = (Sphere((.0068, .005, .005), .0015), 4.)
        d = (Box((.0095,) * 3, (.0105,) * 3), 10.2)
    else:
        a = (Box((.002,) * 3, (.005, .008, .008)), 4.)
        c = (Box((.005, .002, .002), (.0063, .008, .008)), 4.)
        d = (Box((.0084, .002, .002), (.0094, .008, .008)), 10.2)
    return a, c, d


def arrays_for(grid, pairs, mode):
    if mode == 'full_tensor':
        result = compute_node_tensor_eps(grid, pairs)
        return {'diagonal': np.asarray(result.diagonal), 'xi': np.asarray(result.nodes.xi),
                'triplets': np.asarray(result.nodes.triplets)}
    if mode == 'kottke_pec':
        return {'inverse_diagonal': np.asarray(smoothing.compute_inv_eps_tensor_diag(grid, pairs, [], dtype='float32'))}
    build = (smoothing.compute_smoothed_eps_nonuniform if hasattr(grid, 'dx_arr')
             else smoothing.compute_smoothed_eps)
    return {'diagonal': np.asarray(build(grid, pairs, dtype='float32'))}


@pytest.mark.parametrize('path,mode', [('uniform', m) for m in MODES] +
                         [('graded', True), ('graded', 'full_tensor')])
@pytest.mark.parametrize('with_a', [False, True])
def test_b1_box_values(path, mode, with_a):
    arrays = arrays_for(grid_for(path), b1_shapes(with_a=with_a), mode)
    for name, array in arrays.items():
        if name == 'triplets':
            continue
        actual = array[:, 6, 6, 6]
        expected = ([.25, .25, .25, 0., 0., 0.] if name == 'xi' else
                    [.25, .25, .25] if name == 'inverse_diagonal' else [4., 4., 4.])
        np.testing.assert_array_max_ulp(actual, np.asarray(expected, dtype=np.float32), maxulp=1)


@pytest.mark.parametrize('path,mode', [('uniform', m) for m in MODES] +
                         [('graded', True), ('graded', 'full_tensor')])
def test_b1_sphere_remote_arrays(path, mode):
    """The material arrays' leading dimension is component (3/6) or triplet (all eight)."""
    grid = grid_for(path)
    with_a = arrays_for(grid, b1_shapes(sphere=True), mode)
    without_a = arrays_for(grid, b1_shapes(sphere=True, with_a=False), mode)
    line = (np.arange(13) * .001 if path == 'uniform' else
            np.array([0., .001, .002, .003, .004, .005, .006, .007, .008,
                      .0088, .010, .0108, .012]))
    reach = .002 if path == 'uniform' else .0024
    far = ((line[:, None, None] > .0031 + reach) |
           (line[None, :, None] > .0031 + reach) |
           (line[None, None, :] > .0031 + reach))
    for name in with_a:
        np.testing.assert_array_equal(with_a[name][:, far], without_a[name][:, far])


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('sphere', [False, True])
def test_b3_distant_intervening_medium(mode, sphere):
    grid = grid_for(domain=.012 if sphere else .010)
    a, c, d = b3_shapes(sphere)
    adc = arrays_for(grid, [a, d, c], mode)
    acd = arrays_for(grid, [a, c, d], mode)
    for name in adc:
        np.testing.assert_array_equal(adc[name] - acd[name], 0.)


def test_join_uses_latest_member_and_unknown_bounds():
    grid = grid_for()
    a, c, d = b3_shapes()
    unknown = (object(), 2.)
    shapes = [a, d, c, unknown, a]
    groups = smoothing._medium_groups(shapes, grid)
    assert list(groups) == [(0, 4.), (1, 10.2), (2, 2.), (3, 4.)]
    drawn = [(eps, groups.pieces.get(key, group)) for key, (eps, group) in groups.items()]
    assert [[shapes.index((s, eps)) for s in group] for eps, group in drawn] == [[0, 2], [1], [3], [0]]


def test_periodic_images_and_axis_lengths():
    grid = Grid(freq_max=20e9, domain=(.012, .020, .030), dx=.001,
                cpml_layers=0, periodic_axes='y')
    a = (Box((.002, .005, .002), (.004, .006, .004)), 4.)
    d = (Box((.002, .0185, .002), (.004, .0195, .004)), 10.2)
    c = (Box((.002, .0002, .002), (.004, .0012, .004)), 4.)
    assert list(smoothing._medium_groups([a, d, c], grid)) == [(0, 4.), (1, 10.2), (2, 4.)]
    shifted = (Box((.002, .0402, .002), (.004, .0412, .004)), 4.)
    assert list(smoothing._medium_groups([a, d, shifted], grid)) == [(0, 4.), (1, 10.2), (2, 4.)]


def test_realized_graded_maximum_and_traced_bounds():
    """The 2.1 mm gap joins on 1 mm cells and splits when any axis reaches 1.2 mm."""
    a, c, d = b3_shapes()
    assert len(smoothing._medium_groups([a, d, c], grid_for())) == 2
    assert len(smoothing._medium_groups([a, d, c], grid_for('graded'))) == 3

    def count(x):
        traced = (Box((x, .002, .002), (.0063, .008, .008)), 4.)
        return jnp.asarray(len(smoothing._medium_groups([a, d, traced], grid_for())))

    assert int(jax.jit(count)(.005)) == 3


@pytest.mark.parametrize('path,mode', [('uniform', m) for m in MODES] +
                         [('graded', True), ('graded', 'full_tensor')])
def test_join_window_checks_every_later_painted_group(path, mode):
    if path == 'uniform':
        grid = grid_for(domain=.020)
    else:
        profile = np.array([.001] * 8 + [.0008, .0012] * 2 + [.001] * 8)
        grid = make_nonuniform_grid((.020, .020), profile, .001, cpml_layers=0,
                                   cpml_axes='', dx_profile=profile, dy_profile=profile)
    pairs = [(Box((.001,) * 3, (.002,) * 3), 4.),
             (Box((.008,) * 3, (.016,) * 3), 10.2),
             (Box((.001, .001, .017), (.002, .002, .018)), 4.),
             (Box((.0105,) * 3, (.0135,) * 3), 4.)]
    arrays = arrays_for(grid, pairs, mode)
    for name, array in arrays.items():
        if name == 'triplets':
            continue
        expected = ([.25, .25, .25, 0., 0., 0.] if name == 'xi' else
                    [.25, .25, .25] if name == 'inverse_diagonal' else [4., 4., 4.])
        np.testing.assert_array_max_ulp(
            array[:, 12, 12, 12], np.asarray(expected, dtype=np.float32), maxulp=1)


def mesh_arrays(delta, mode, *, nominal=True, adjacent=False, order='ADC',
                nearby=False, membership_only=False, windowed=False):
    """Centres and bounds clear the realized and nominal plane sets by >= 0.03 mm."""
    from types import SimpleNamespace
    from rfx.model.tensor_operands import full_tensor_eps, smoothing_nominal_h_max
    profile = np.array([.001] * 4 + [.0008, .0012] * 2 + [.001] * 4)
    traced = isinstance(delta, jax.core.Tracer)
    widths = jnp.asarray(profile).at[4].add(delta).at[5].add(-delta) if traced else profile
    declaration = NominalProfile(profile, traced_cells=(4, 6)) if windowed else profile
    sim = Simulation(freq_max=20e9, domain=(.012,) * 3, dx=.001, boundary='pec',
                     cpml_layers=0, dx_profile=widths, dy_profile=widths, dz_profile=widths,
                     dt=.2 * .001 / 299792458., dt_min_cell=.0005,
                     nominal_profiles={a: declaration for a in 'xyz'} if traced and nominal else None)
    grid = sim._build_nonuniform_grid()
    a = (Sphere((.00363, .00527, .00533), .00156), 4.)
    c = (Sphere((.00646, .00527, .00533), .00142), 4.)
    d = (Sphere((.01069, .00871, .00933) if nearby else
                (.01107, .00981, .00933), .00061), 10.2)
    entries = {'A': a, 'C': c, 'D': d}
    pairs = [a, c] if adjacent else [entries[key] for key in order]
    maximum = smoothing_nominal_h_max(sim, grid)
    groups = smoothing._medium_groups(pairs, grid, nominal_h_max=maximum)
    membership = jnp.array([next(k[0] for k, (_, members) in groups.items()
                                 if any(shape is s for s in members)) for shape, _ in pairs])
    if membership_only:
        return membership
    if mode == 'full_tensor':
        result = full_tensor_eps(sim, grid, SimpleNamespace(eps_r=jnp.ones((), jnp.float32)), pairs)
        arrays = {'diagonal': jnp.stack(result.diagonal), 'xi': jnp.stack(result.nodes.xi),
                  'triplets': result.nodes.triplets}
    else:
        arrays = {'diagonal': jnp.stack(smoothing.compute_smoothed_eps_nonuniform(
            grid, pairs, nominal_h_max=maximum, dtype='float32'))}
    return membership, arrays


@pytest.mark.parametrize('windowed', [False, True], ids=['plain', 'windowed'])
def test_traced_mesh_nominal_membership(windowed):
    concrete = mesh_arrays(0., True, membership_only=True, windowed=windowed)
    adc = jax.jit(lambda d: mesh_arrays(
        d, True, membership_only=True, windowed=windowed))(0.)
    acd = jax.jit(lambda d: mesh_arrays(
        d, True, order='ACD', membership_only=True, windowed=windowed))(0.)
    np.testing.assert_array_equal(concrete, [0, 1, 0])
    np.testing.assert_array_equal(adc, [0, 1, 0])
    np.testing.assert_array_equal(acd, [0, 0, 1])


@pytest.mark.parametrize('mode', [True, 'full_tensor'])
def test_traced_mesh_nominal_order_arrays(mode):
    _, adc = jax.jit(lambda d: mesh_arrays(d, mode))(0.)
    _, acd = jax.jit(lambda d: mesh_arrays(d, mode, order='ACD'))(0.)
    for name in adc:
        actual, expected = np.asarray(adc[name]), np.asarray(acd[name])
        assert actual.dtype == expected.dtype == np.dtype('float32')
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32),
                                      err_msg=name)


@pytest.mark.parametrize('windowed', [False, True], ids=['plain', 'windowed'])
def test_traced_mesh_nominal_nearby_membership(windowed):
    """The nearby D sphere has a 2.20 mm x-gap, beyond 2*dx and inside 2*max(nominal_profiles)."""
    groups = jax.jit(lambda d: mesh_arrays(
        d, True, nearby=True, membership_only=True, windowed=windowed))(0.)
    np.testing.assert_array_equal(groups, [0, 1, 2])


def test_traced_mesh_without_nominal_names_entries():
    with pytest.raises(RfxUnsupported, match=r'nominal_profiles.*entries 1 .* and 2 '):
        jax.jit(lambda d: mesh_arrays(d, True, nominal=False))(0.)
    groups, _ = jax.jit(lambda d: mesh_arrays(d, True, nominal=False, adjacent=True))(0.)
    np.testing.assert_array_equal(groups, [0, 0])


def test_forward_traced_mesh_requires_nominal_for_join(before_step):
    """Joining two regions across another medium needs the traced mesh's nominal widths."""
    def forward(delta):
        widths = jnp.full(12, .001).at[4].add(delta).at[5].add(-delta)
        sim = Simulation(freq_max=20e9, domain=(.012,) * 3, dx=.001, boundary='pec',
                         dz_profile=widths, dt=.2 * .001 / 299792458., dt_min_cell=.0005)
        sim.add_material('low', eps_r=4.)
        sim.add_material('high', eps_r=10.2)
        for shape, eps in b1_shapes():
            sim.add(shape, material='low' if eps == 4. else 'high')
        return sim.forward(n_steps=2, skip_preflight=True, subpixel_smoothing=True).time_series

    with pytest.raises(RfxUnsupported, match=r'nominal_profiles.*entries 1 .* and 2 '):
        jax.jit(forward)(0.)


def test_periodic_grouping_on_both_sides_of_reach():
    grid = Grid(freq_max=20e9, domain=(.012, .020, .030), dx=.001,
                cpml_layers=0, periodic_axes='y')
    a = (Box((.002, .008, .002), (.004, .009, .004)), 4.)
    b = (Box((.002, .019, .002), (.004, .020, .004)), 10.2)
    reach = 2 * .001
    for gap, expected in ((.95 * reach, 3), (1.05 * reach, 2)):
        c = (Box((.002, gap, .002), (.004, gap + .001, .004)), 4.)
        assert len(smoothing._medium_groups([a, b, c], grid)) == expected
