"""The thru's drive must stay in the realized transverse TEM subspace."""

from rfx.geometry.rasterize_grid import unpadded_high_walls

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import MU_0, curl_h, init_materials, init_state
from rfx.stepping.yee import update_h
from tests.unit.sparams.test_coax_two_port_smatrix import _sim


@pytest.mark.parametrize("geometry", ["centered", "off_center", "narrow_annulus"])
def test_thru_source_does_not_drive_longitudinal_fields(monkeypatch, geometry):
    """A cheaper TEM invariant than fitting a time-domain thru at three planes.

    In this homogeneous PEC guide, a TEM transverse profile produces neither
    Hz through Faraday's law nor Ez through Ampere's law. Check the actual
    E/H source tables and the actual shorted edges handed to the runner,
    using the runner's Yee curl operators. Sampling analytic 1/r on cell
    indices fails this invariant at the staircased walls (#1356).
    A one-step source table holds only the zero at t=0.
    """
    class SourceChecked(Exception):
        pass

    def inspect_source(grid, materials, n_steps, **kw):
        """The pulse starts at zero, so read the first sample above 1e-3 of the table's peak."""
        shape = (grid.nx, grid.ny, 1)
        fields = {c: np.zeros(shape, dtype=np.float32)
                  for c in ("ex", "ey", "hx", "hy")}
        SOURCE_SAMPLE_PEAK_FRACTION = 1e-3
        for source in kw["sources"] + kw["mag_sources"]:
            table = np.abs(np.asarray(source.waveform))
            n_on = int(np.argmax(table > SOURCE_SAMPLE_PEAK_FRACTION * table.max()))
            fields[source.component][source.i, source.j, 0] += float(source.waveform[n_on])
        k = kw["sources"][0].k
        masks = [np.asarray(m)[:, :, k:k + 1] for m in kw["pec_edge_masks"]]
        for comp, mask in zip(("ex", "ey"), masks):
            fields[comp][mask] = 0.0
        for pair in (("ex", "ey"), ("hx", "hy")):
            scale = max(float(np.max(np.abs(fields[c]))) for c in pair)
            assert scale > 0.0
            for c in pair:
                fields[c] = jnp.asarray(fields[c] / scale)

        DIMENSIONLESS_DX = 1.0
        state = init_state(shape)._replace(ex=fields["ex"], ey=fields["ey"])
        h = update_h(state, init_materials(shape), dt=MU_0, dx=DIMENSIONLESS_DX, high_wall=unpadded_high_walls(grid))
        _, _, ez_curl = curl_h(fields["hx"], fields["hy"], state.hz,
                               dx=DIMENSIONLESS_DX, periodic=(False, False, False))
        hz_error = float(jnp.max(jnp.abs(h.hz)))
        ez_error = float(np.max(np.abs(np.asarray(ez_curl)[~masks[2]])))
        assert hz_error < 2e-6, f"TEM source creates longitudinal H: {hz_error}"
        assert ez_error < 2e-6, f"TEM source creates longitudinal E: {ez_error}"
        raise SourceChecked

    sim = _sim()
    port = sim._coaxial_ports[0]
    dx = float(sim._build_grid().dx)
    NARROW_ANNULUS_RADIAL_CELLS = 2.5
    if geometry == "off_center":
        sim._coaxial_ports[0] = port._replace(
            position=(port.position[0] + 0.3 * dx,
                      port.position[1] - 0.2 * dx, port.position[2]),
        )
    elif geometry == "narrow_annulus":
        sim._coaxial_ports[0] = port._replace(outer_radius=port.pin_radius + NARROW_ANNULUS_RADIAL_CELLS * dx)

    monkeypatch.setattr("rfx.simulation.run", inspect_source)
    PULSE_END_TAU_MULTIPLIER = 4.5
    wf = sim._coaxial_ports[0].excitation
    n_steps = int(np.ceil((wf.t0 + PULSE_END_TAU_MULTIPLIER * wf.tau) / float(sim._build_grid().dt))) + 1
    with pytest.raises(SourceChecked):
        sim.compute_coaxial_two_port(n_steps=n_steps, freqs=np.array([8e9]))


@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
def test_grid_tem_builder_preserves_periodic_conductor_cells(monkeypatch, axis):
    from rfx.boundaries import pec
    from rfx.sources.coaxial_port import build_coaxial_tem_plane_source_specs
    sim = _sim(dx=.0004, boundary={a: 'periodic' if a == axis else 'cpml' for a in 'xyz'})
    grid = sim._build_grid()
    cells = jnp.zeros(grid.shape, dtype=bool)
    cell = [3, 3, 3]
    cell['xyz'.index(axis)] = grid.shape['xyz'.index(axis)] - 1
    cells = cells.at[tuple(cell)].set(True)
    original = pec.realized_pec_edge_masks
    class ReachedPeriodicMask(Exception):
        pass
    def check(values, **kwargs):
        """On a periodic transverse axis, the last cell is real and owns both its last-node edge and the wrapped node-zero edge."""
        masks = original(values, **kwargs)
        component = 1 if axis == 'x' else 0
        assert kwargs.get('periodic') == tuple(a == axis for a in 'xyz')
        assert bool(masks[component][tuple(cell)])
        cell['xyz'.index(axis)] = 0
        assert bool(masks[component][tuple(cell)])
        raise ReachedPeriodicMask
    monkeypatch.setattr(pec, 'realized_pec_edge_masks', check)
    with pytest.raises(ReachedPeriodicMask):
        build_coaxial_tem_plane_source_specs(grid=grid, port=sim._coaxial_ports[0],
            n_steps=2, pec_cell_mask=cells)


@pytest.mark.parametrize('face,e_offset,h_offset', [('top', 1, 0), ('bottom', 0, -1)])
@pytest.mark.parametrize('offset', [-2, 2])
def test_reference_plane_offset_moves_source_and_reference_node(offset, face, e_offset, h_offset):
    from rfx.model.coax_stamp import _coaxial_port_geometry
    from rfx.sources.coaxial_port import build_coaxial_tem_plane_source_specs

    sim = _sim()
    grid = sim._build_grid()
    port = sim._coaxial_ports[0]._replace(face=face)
    pin_center = _coaxial_port_geometry(grid, port)[3]
    expected = grid.position_to_index(pin_center)[2] + offset
    spec = build_coaxial_tem_plane_source_specs(
        grid=grid, port=port, n_steps=2,
        reference_plane_axial_index_offset=offset)
    assert spec.plane_axial_index == expected
    assert spec.electric_sources and spec.magnetic_sources
    assert {source.k for source in spec.electric_sources} == {expected + e_offset}
    assert {source.k for source in spec.magnetic_sources} == {expected + h_offset}
