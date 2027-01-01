"""The launch and observation ladder stay fixed under remote grading."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, DebyePole, RfxUnsupported, Simulation
from rfx._traced_refusal import TracedStructureRefusal
from rfx.model import NominalProfile
from tests.contracts.test_coax_port_model_and_drive import scene

H = 0.0005
BINS = np.array([4e9, 5e9, 6e9], dtype=np.float32)


def profiled(axis, start, delta, *, traced=False, face='top'):
    nominal = np.full(104 if axis == 'z' else 24, H)
    options = {}
    if traced:
        widths = jnp.asarray(nominal).at[start].add(delta).at[start + 1].add(-delta)
        options = dict(nominal_profiles={axis: NominalProfile(nominal, (start, start + 2))},
                       dt=0.7e-12, dt_min_cell=0.0004)
    else:
        widths = nominal.copy()
        widths[start:start + 2] += np.array([delta, -delta])
    return scene(face, **{f'd{axis}_profile': widths}, **options)


@pytest.mark.parametrize('axis,start', [('x', 9), ('y', 13), ('z', 30), ('z', 90)])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_grading_inside_the_feed_is_refused(axis, start, entry):
    sim = profiled(axis, start, H / 8)
    with pytest.raises(RfxUnsupported, match=rf'add_coaxial_port.*graded {axis} cell'):
        getattr(sim, entry)(n_steps=2, skip_preflight=True)


@pytest.mark.parametrize('axis,start', [('x', 10), ('y', 11), ('z', 30), ('z', 90)])
def test_overlap_is_refused_even_at_zero_displacement(axis, start):
    def read(delta):
        sim = profiled(axis, start, delta, traced=True)
        return sim.forward(n_steps=2, port_s11_freqs=BINS, skip_preflight=True).s_params

    with pytest.raises(TracedStructureRefusal, match='add_coaxial_port.*traced_cells'):
        jax.jit(read)(jnp.float32(0))


@pytest.mark.parametrize('face', ['top', 'bottom'])
def test_remote_cells_before_the_port_change_indices_only(face):
    widths = np.r_[H, H * 1.5, H * 1.5, np.full(20, H)]
    uniform = scene(face).realized_geometry().conductors
    graded = scene(face, dx_profile=widths).realized_geometry().conductors
    u, g = uniform.coax_bore_release, graded.coax_bore_release
    assert g.layout == u.layout
    assert g.source_cells and {(i + 1, j, k) for i, j, k in g.source_cells} == set(u.source_cells)
    for a, b in zip(uniform.stamped_entities, graded.stamped_entities, strict=True):
        assert a.entity_id == b.entity_id
        i, j, k = np.nonzero(b.cells)
        np.testing.assert_array_equal(np.array((i + 1, j, k)), np.array(np.nonzero(a.cells)))


@pytest.mark.parametrize('options', [{}, {'interface_eps': 'dual_average'}], ids=['default', 'dual_average'])
def test_constant_grade_delivers_uniform_spectrum(options):
    """Averaging the permittivity over an edge's dual cells must not blend the bore's fill with its metal."""
    reference = scene().run(n_steps=3000, s_param_freqs=BINS)
    actual = scene(dx_profile=np.full(24, H), **options).forward(n_steps=3000, port_s11_freqs=BINS)
    assert hasattr(actual.grid, 'dx_arr')
    assert actual.sparam_read_ids.ids == reference.sparam_read_ids.ids == ('coax_port:0:mode:0',)
    assert actual.sparam_time_records[0].samples.shape == (3000, 12)
    assert np.isfinite(reference.s_params).all() and np.isfinite(actual.s_params).all()
    peak = np.max(np.abs(reference.s_params))
    assert peak > 0
    assert np.max(np.abs(actual.s_params - reference.s_params)) <= 1e-4 * peak
    assert reference.settling_witness['status'] == actual.settling_witness['status'] == 'pass'
    assert actual.settling_witness['scored_port_record_ids'] == ['coax_port:0:mode:0']


@pytest.mark.parametrize('edit,reason', [(3, 'window total changed'), (8, 'outside declared traced_cells')])
def test_a_window_cannot_move_the_feed_or_edit_a_fixed_cell(edit, reason):
    def read(delta):
        nominal = np.full(24, H)
        widths = jnp.asarray(nominal).at[edit].add(delta)
        sim = scene(dx_profile=widths, nominal_profiles={'x': NominalProfile(nominal, (2, 4))},
                    dt=0.7e-12, dt_min_cell=0.0004)
        return sim.forward(n_steps=2, port_s11_freqs=BINS, skip_preflight=True).s_params

    with pytest.raises((ValueError, RuntimeError), match=reason):
        jax.jit(read)(jnp.float32(H / 8)).block_until_ready()


def with_metal(delta, box, *, traced, contact=False):
    nominal = np.full(24, H)
    if traced:
        widths = jnp.asarray(nominal).at[2].add(delta).at[3].add(-delta)
        options = dict(nominal_profiles={'x': NominalProfile(nominal, (2, 4))})
    else:
        widths, options = nominal.copy(), {}
        widths[2:4] += np.array([delta, -delta])
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=H, boundary='cpml', cpml_layers=4,
                     snap='declared', dx_profile=widths, dt=0.7e-12, dt_min_cell=0.0004, **options)
    metal = Box(*box)
    sim.add(metal, material='pec')
    sim.add_coaxial_port((.006, .006, .002), face='top', pin_length=H if contact else 0,
                         terminates=metal if contact else None)
    return sim


def test_a_metal_edge_on_a_moving_node_reaches_the_record():
    plate = ((3 * H, .003, .001), (.0105, .009, .0015))

    def record(delta):
        return with_metal(delta, plate, traced=True, contact=True).forward(
            n_steps=700, port_s11_freqs=BINS, skip_preflight=True).sparam_time_records[0].samples

    moved = with_metal(H / 8, plate, traced=False, contact=True).forward(
        n_steps=700, port_s11_freqs=BINS, skip_preflight=True).sparam_time_records[0].samples
    still = with_metal(0., plate, traced=False, contact=True).forward(
        n_steps=700, port_s11_freqs=BINS, skip_preflight=True).sparam_time_records[0].samples
    actual = np.asarray(jax.jit(record)(jnp.float32(H / 8)))
    peak = np.float32(np.max(np.abs(moved)))
    bar = 9 * np.spacing(peak)
    assert np.max(np.abs(np.asarray(moved) - np.asarray(still))) > 10 * bar
    assert np.max(np.abs(actual - np.asarray(moved))) <= bar


@pytest.mark.parametrize('traced', [False, True])
def test_metal_over_the_aperture_is_refused_by_name(traced):
    cover = ((3 * H, .003, .0015), (.0105, .009, .002))

    def record(delta):
        return with_metal(delta, cover, traced=traced).forward(
            n_steps=2, port_s11_freqs=BINS, skip_preflight=True).s_params

    with pytest.raises(Exception, match='user PEC in front of the reference plane'):
        jax.block_until_ready(jax.jit(record)(jnp.float32(H / 8)) if traced else record(H / 8))


@pytest.mark.parametrize('mesh', [{}, {'dx_profile': np.full(24, H)}], ids=['uniform', 'graded'])
def test_a_far_field_box_beside_the_port_leaves_the_drive_fields_empty(mesh):
    sim = scene(**mesh)
    sim.add_ntff_box((.002, .002, .0005), (.010, .010, .0515), freqs=BINS)
    result = sim.run(n_steps=20, s_param_freqs=BINS, skip_preflight=True)
    assert result.s_params.shape[-1] == len(BINS)
    assert result.ntff_data is not None and result.drive_fields == ()


def on_board(delta, *, traced, mu_r=1., plug=True):
    sim = with_metal(delta, ((3 * H, .003, .001), (.0105, .009, .0015)), traced=traced, contact=True)
    sim.add_material('board', eps_r=3., sigma=.02, mu_r=mu_r)
    sim.add(Box((3 * H, .002, .0015), (.0105, .010, .0035)), material='board')
    if plug:
        sim.add(Cylinder((.006, .006, .00275), .002055, .0015), material='ptfe')
    return sim


def test_a_board_that_follows_the_window_keeps_the_plain_record():
    def record(delta, traced=True):
        return on_board(delta, traced=traced).forward(
            n_steps=700, port_s11_freqs=BINS, skip_preflight=True).sparam_time_records[0].samples

    plain = np.asarray(record(H / 8, traced=False))
    actual = np.asarray(jax.jit(record)(jnp.float32(H / 8)))
    peak = np.float32(np.max(np.abs(plain)))
    assert peak > 0
    assert np.max(np.abs(actual - plain)) <= 1e-5 * peak


@pytest.mark.parametrize('mu_r,words', [(2., 'mu_r != 1 inside the bore'), (1., "'board' .*lossless PTFE")])
def test_a_board_over_the_bore_is_refused_inside_a_trace(mu_r, words):
    def record(delta):
        return on_board(delta, traced=True, mu_r=mu_r, plug=False).forward(
            n_steps=2, port_s11_freqs=BINS, skip_preflight=True).s_params

    with pytest.raises(Exception, match=words):
        jax.block_until_ready(jax.jit(record)(jnp.float32(H / 8)))


def test_a_traced_material_is_refused_beside_a_moving_width():
    """The port writes its own fill over the bore, so a derivative there would read zero."""
    def record(eps_r):
        sim = profiled('x', 2, 0., traced=True)
        sim.add_material('insert', eps_r=eps_r)
        sim.add(Box((.007, .006, .010), (.0075, .0065, .0105)), material='insert')
        return sim.forward(n_steps=2, port_s11_freqs=BINS, skip_preflight=True).s_params

    with pytest.raises(RfxUnsupported, match="traced material 'insert'"):
        jax.jit(record)(jnp.float32(3.))


@pytest.mark.parametrize('options', [{}, {'dx_profile': np.full(24, H)}], ids=['uniform', 'graded'])
def test_a_pole_medium_in_one_bore_cell_is_refused(options):
    """The cell's centre lies in the bore, its low corner's cell does not."""
    sim = scene(**options)
    sim.add_material('polar', eps_r=2., debye_poles=[DebyePole(delta_eps=1., tau=1e-11)])
    sim.add(Box((.0076, .006, .010), (.0081, .0065, .0105)), material='polar')
    with pytest.raises(RfxUnsupported, match="material 'polar' has a Debye pole"):
        sim.run(n_steps=2, skip_preflight=True)


def test_a_float32_profile_builds_the_same_pin():
    def pin(widths):
        sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=H, boundary='cpml',
                         cpml_layers=4, snap='declared', dx_profile=widths)
        sim.add_coaxial_port((.006, .006, .002), face='top', pin_length=1.5 * H)
        extension, = [e for e in sim.realized_geometry().conductors.stamped_entities
                      if e.entity_id.endswith('pin_extension')]
        return np.argwhere(extension.cells)

    np.testing.assert_array_equal(pin(np.full(24, H, np.float32)), pin(np.full(24, H)))


@pytest.mark.parametrize('options', [{}, {'dx_profile': np.full(24, H)}], ids=['uniform', 'graded'])
def test_a_negative_pin_length_is_refused(options):
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=H, boundary='cpml',
                     cpml_layers=4, snap='declared', **options)
    sim.add_coaxial_port((.006, .006, .002), face='top', pin_length=-.04)
    with pytest.raises(ValueError, match='pin_length must be zero or positive'):
        sim.run(n_steps=2, skip_preflight=True)


def test_a_host_reader_gets_the_fixed_end_width_beside_a_window():
    nominal = np.full(24, H)

    def ends(delta):
        widths = jnp.asarray(nominal).at[2].add(delta).at[3].add(-delta)
        grid = scene(dx_profile=widths, nominal_profiles={'x': NominalProfile(nominal, (2, 4))},
                     dt=0.7e-12, dt_min_cell=0.0004)._build_nonuniform_grid()
        read = [grid.boundary_cell('x', side) for side in ('lo', 'hi')]
        assert read == [H, H] and all(type(width) is float for width in read)
        return grid.dx_arr

    widths = np.asarray(jax.jit(ends)(jnp.float32(H / 8)))
    assert widths[4 + 2] > H > widths[4 + 3]


def test_the_derivative_of_s11_follows_the_solved_difference():
    """The plate's edge moves by a quarter of a cell to either side; on a shorter step the float32 rounding of S11 shows."""
    plate = ((3 * H, .003, .001), (.0105, .009, .0015))

    def power(delta, traced):
        s11 = with_metal(delta, plate, traced=traced, contact=True).forward(
            n_steps=700, port_s11_freqs=BINS, skip_preflight=True).s_params.reshape(-1)
        return jnp.stack([s11.real, s11.imag]) @ jnp.asarray([1., 2., 3.], jnp.float32)

    _, slope = jax.jvp(lambda d: power(d, True), (jnp.float32(0),), (jnp.float32(1),))
    solved = (np.asarray(power(H / 4, False), float) - np.asarray(power(-H / 4, False), float)) / (H / 2)
    print('dS11/dx', np.asarray(slope).tolist(), 'solved', solved.tolist())
    assert np.max(np.abs(np.asarray(slope) - solved)) <= 1e-2 * np.max(np.abs(solved))


@pytest.mark.parametrize('height', [.001, .0015], ids=['sheet', 'block'])
def test_a_far_field_box_is_judged_against_metal_on_a_moving_width(height):
    plate = ((3 * H, .0085, .001), (.0105, .0105, height))

    def far(delta, far_side=.011, **options):
        sim = with_metal(delta, plate, traced=True)
        sim.add_ntff_box((.001, .001, .0005), (.011, far_side, .0515), freqs=BINS)
        return jnp.abs(jax.tree.leaves(sim.forward(n_steps=300, port_s11_freqs=BINS, **options).ntff_data)[0])

    ends = (jnp.float32(0.),), (jnp.float32(1.),)
    checked = jax.jvp(far, *ends)
    skipped = jax.jvp(lambda delta: far(delta, skip_preflight=True), *ends)
    assert np.max(np.abs(skipped[1])) > 0
    jax.tree.map(np.testing.assert_array_equal, checked, skipped)
    with pytest.raises(ValueError, match='NTFF face y_hi at 9.50mm lies on or inside PEC'):
        jax.jvp(lambda delta: far(delta, .0095), *ends)
