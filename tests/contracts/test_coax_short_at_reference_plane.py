"""A short drawn against a coaxial port's reference plane conducts on that plane."""
import numpy as np
import pytest

from rfx import Box, PolylineWire, RfxRefusal, RfxUnsupported, Simulation
from tests.contracts.test_coax_port_model_and_drive import Captured, capture

DX = .0005


def drawn(face, kind, *, graded=False):
    options = dict(dx_profile=np.r_[DX, .0006, .0004, np.full(18, DX), .0004, .0006, DX]) if graded else {}
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=DX, boundary='cpml',
                     cpml_layers=4, snap='declared', **options)
    ref, out = (.002, -1) if face == 'top' else (.050, 1)
    half = .0005 if kind == 'post' else .003
    low, high = sorted((ref, ref if kind == 'sheet' else ref + out * DX))
    metal = Box((.006 - half, .006 - half, low), (.006 + half, .006 + half, high))
    sim.add(metal, material='pec')
    sim.add_coaxial_port((.006, .006, ref), face=face, pin_length=DX if kind == 'plate-and-pin' else 0.,
                         terminates=metal)
    return sim


def live_edges(sim, monkeypatch):
    """Live transverse edges between pin and shell on the reference node and one node into the line."""
    seen = capture(monkeypatch, sim, 'run')
    grid, port = seen['grid'], sim._coaxial_ports[0]
    layout = seen['conductors'].coax_bore_release.layout
    line = 1 if port.face == 'top' else -1
    ex, ey = (np.asarray(mask) for mask in seen['pec_edge_masks'][:2])
    x, y = (np.arange(grid.shape[a]) - getattr(grid, f'pad_{"xy"[a]}_lo') for a in (0, 1))
    radius_ex = np.hypot((x[:, None] + .5) * DX - .006, y[None, :] * DX - .006)
    radius_ey = np.hypot(x[:, None] * DX - .006, (y[None, :] + .5) * DX - .006)
    inside = [(r > port.pin_radius) & (r < port.outer_radius) for r in (radius_ex, radius_ey)]
    return [sum(int(np.count_nonzero(~mask[:, :, k] & gap)) for mask, gap in zip((ex, ey), inside))
            for k in (layout.reference_index, layout.reference_index + line)]


@pytest.mark.parametrize('face', ['top', 'bottom'])
@pytest.mark.parametrize('kind', ['plate-and-pin', 'plate', 'sheet'])
def test_drawn_short_closes_the_reference_plane(monkeypatch, face, kind):
    on_plane, in_line = live_edges(drawn(face, kind), monkeypatch)
    assert on_plane == 0 < in_line


@pytest.mark.parametrize('face,ref', [('top', .002), ('bottom', .050)])
@pytest.mark.parametrize('axis,entry', [(0, 'run'), (1, 'forward')])
def test_wire_bridges_the_gap_only_on_the_declared_plane(monkeypatch, face, ref, axis, entry):
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=DX, boundary='cpml', cpml_layers=4)
    center = (.006, .006, ref)
    start, end = list(center), list(center)
    start[axis], end[axis] = .003, .009
    wire = PolylineWire((tuple(start), tuple(end)), radius=0.)
    sim.add(wire, material='pec')
    sim.add_coaxial_port(center, face=face, pin_length=0., terminates=wire)
    seen = capture(monkeypatch, sim, entry)
    grid = seen['grid']
    edges = np.moveaxis(np.asarray(seen['pec_edge_masks'][axis]), axis, 0)
    transverse = grid.index_of(1 - axis, .006)
    z = grid.index_of(2, ref)
    bridge = edges[grid.index_of(axis, .003):grid.index_of(axis, .009), transverse]
    assert bridge[:, z].all()
    assert not bridge[:, z + (1 if face == 'top' else -1)].all()


@pytest.mark.parametrize('face', ['top', 'bottom'])
def test_post_leaves_the_aperture_open(monkeypatch, face):
    on_plane, in_line = live_edges(drawn(face, 'post'), monkeypatch)
    assert on_plane == in_line > 0


@pytest.mark.parametrize('face', ['top', 'bottom'])
def test_drawn_short_on_a_graded_mesh(face):
    sim = drawn(face, 'plate', graded=True)
    result = sim.forward(n_steps=3000, port_s11_freqs=np.array([5e9]), skip_preflight=True)
    np.testing.assert_allclose(np.asarray(result.coax_port_metadata['coax_port:0:mode:0']['native_gamma']),
                               -1., atol=2e-3)


def test_calculator_short_faces_its_reference_plane(monkeypatch):
    seen = {}

    def kernel(grid, materials, n_steps, **kwargs):
        seen.update(cells=np.asarray(kwargs['conductors'].pec_cells), grid=grid)
        raise Captured

    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=DX, boundary='cpml', cpml_layers=4)
    sim.add_coaxial_port((.006, .006, .002), face='top', pin_length=0.)
    monkeypatch.setattr('rfx.sparams._coax_oneport_record.run_reflection_record', kernel)
    with pytest.raises(Captured):
        sim.compute_coaxial_line_reflection(termination='short', n_steps=3, dut_offset_cells=4)
    grid = seen['grid']
    centre = (grid.pad_x_lo + 12 + 3, grid.pad_y_lo + 12)
    reference = grid.pad_z_lo + 4
    assert seen['cells'][centre][reference - 1] and not seen['cells'][centre][reference]


@pytest.mark.parametrize('face', ['top', 'bottom'])
@pytest.mark.parametrize('named', [True, False], ids=['named', 'ground'])
@pytest.mark.parametrize('kind', ['sheet', 'wire'])
def test_sheet_on_the_plane_with_a_pin_through_it(monkeypatch, face, named, kind):
    ref, out = (.002, -1) if face == 'top' else (.050, 1)
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=DX, boundary='cpml', cpml_layers=4, snap='declared')
    contact = (Box((.003, .003, ref), (.009, .009, ref)) if kind == 'sheet'
               else PolylineWire(((.003, .006, ref), (.009, .006, ref)), radius=0.))
    sim.add(contact, material='pec')
    sim.add_coaxial_port((.006, .006, ref), face=face, pin_length=DX, terminates=contact if named else None)
    if named:
        with pytest.raises(RfxUnsupported, match='leave it out of terminates='):
            sim.run(n_steps=3, skip_preflight=True)
    else:
        on_plane, in_line = live_edges(sim, monkeypatch)
        assert on_plane == in_line > 0


@pytest.mark.parametrize('termination,refused', [('short', True), ('open', False)])
def test_calculator_short_needs_a_cell_outside_the_absorber(monkeypatch, termination, refused):
    def kernel(*args, **kwargs):
        raise Captured

    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=DX, boundary='cpml', cpml_layers=4)
    sim.add_coaxial_port((.006, .006, .002), face='top', pin_length=0.)
    monkeypatch.setattr('rfx.sparams._coax_oneport_record.run_reflection_record', kernel)
    with pytest.raises(RfxRefusal if refused else Captured, match='dut_offset_cells >= 1' if refused else None):
        sim.compute_coaxial_line_reflection(termination=termination, n_steps=3, dut_offset_cells=0)
