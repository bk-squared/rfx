"""A device post may start at the reference plane of a coaxial port without a pin."""
import jax
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxUnsupported
from tests.contracts.test_coax_port_model_and_drive import capture

DX = .0005


def post_scene(face, pin_length, *, half_width=.0005, offset=0., named=True, graded=False):
    options = dict(dx_profile=np.r_[DX, .0006, .0004, np.full(18, DX), .0004, .0006, DX]) if graded else {}
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=DX, boundary='cpml',
                     cpml_layers=4, snap='declared', **options)
    ref = .002 if face == 'top' else .050
    low, high = (ref - .001, ref) if face == 'top' else (ref, ref + .001)
    post = Box((.006 + offset - half_width, .006 - half_width, low),
               (.006 + offset + half_width, .006 + half_width, high))
    sim.add(post, material='pec')
    sim.add_coaxial_port((.006, .006, ref), face=face, pin_length=pin_length,
                         terminates=post if named else None)
    return sim


@pytest.mark.parametrize('entry', ['run', 'forward'])
@pytest.mark.parametrize('face', ['top', 'bottom'])
def test_post_on_the_plane_builds_what_a_one_cell_pin_builds(monkeypatch, face, entry):
    bare, pinned = (capture(monkeypatch, post_scene(face, length), entry) for length in (0., DX))
    for name in ('pec_edge_masks', 'materials', 'sources', 'mag_sources'):
        a, b = (jax.tree_util.tree_leaves(seen[name]) for seen in (bare, pinned))
        assert len(a) == len(b) > 0, name
        assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b)), name


@pytest.mark.parametrize('face', ['top', 'bottom'])
@pytest.mark.parametrize('options', [dict(named=False), dict(half_width=.00025, offset=.00125)],
                         ids=['unnamed', 'named-beside-the-pin'])
def test_metal_that_does_not_join_the_line_is_still_refused(monkeypatch, face, options):
    with pytest.raises(RfxUnsupported, match='user PEC in front of the reference plane'):
        capture(monkeypatch, post_scene(face, 0., **options), 'run')


@pytest.mark.parametrize('face', ['top', 'bottom'])
@pytest.mark.parametrize('half_width,short', [(.0005, False), (.003, True)], ids=['post', 'plate'])
def test_preflight_names_a_plate_from_pin_to_shell_as_a_short(face, half_width, short):
    codes = [item.code for item in post_scene(face, 0., half_width=half_width).preflight()]
    assert ('coax_declared_short' in codes) is short


@pytest.mark.parametrize('face', ['top', 'bottom'])
def test_post_on_the_plane_of_a_graded_mesh(face):
    """The graded path admits the post and records what it records with a one-cell pin."""
    def voltages(pin_length):
        sim = post_scene(face, pin_length, graded=True)
        result = sim.forward(n_steps=300, port_s11_freqs=np.array([5e9]), skip_preflight=True)
        return np.asarray(result.sparam_time_records[0].samples)
    bare = voltages(0.)
    assert np.abs(bare).max() > 0
    assert np.array_equal(bare, voltages(DX))
