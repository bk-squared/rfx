"""Wire-port spacing and sheet placement must both survive the same mesh."""

import numpy as np
import pytest

from rfx import Box
from rfx.errors import EdgeAwareProfileRefusal
from rfx.mesh_edges import (EDGE_OFFSET, SheetEdge, edge_aware_profile,
                            edge_aware_profiles)

DX = 0.5e-3
S = 0.35e-3
PORT = 20e-3
BLOCK = (PORT - 2 * S, PORT + 2 * S, S)
FACES = [(20.0 + j * 0.35) * 1e-3 for j in range(-2, 3)]
GAPS = (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2)


def _edges(gap):
    lower_top = 20.0 - 2.4 / 2 - gap
    return [
        SheetEdge((lower_top - 2.4) * 1e-3, 1),
        SheetEdge(lower_top * 1e-3, -1),
        SheetEdge((20.0 - 2.4 / 2) * 1e-3, 1),
        SheetEdge((20.0 + 2.4 / 2) * 1e-3, -1),
    ]


def _check_block(cells, nodes, block):
    lo, hi, size = block
    start = np.argmin(abs(nodes - lo))
    stop = np.argmin(abs(nodes - hi))
    assert abs(nodes[start] - lo) <= 1e-12
    assert abs(nodes[stop] - hi) <= 1e-12
    assert stop - start == round((hi - lo) / size)
    assert cells.dtype == np.float64
    assert np.all(cells[start:stop] == size)
    assert np.all(abs(np.diff(nodes[start:stop + 1]) - size) <= 1e-12)


@pytest.mark.parametrize("gap", GAPS)
def test_whole_wire_stencil_with_neighbouring_strip(gap):
    edges = _edges(gap)
    prof = edge_aware_profile(0., 40e-3, DX, faces=FACES, sheet_edges=edges,
                              boundary_cell=DX, uniform_blocks=[BLOCK])
    cells, nodes, ends, widths = prof
    _check_block(cells, nodes, BLOCK)
    assert cells[0] == cells[-1] == DX
    assert np.all((cells > 0) & (cells <= DX * (1 + 1e-9)))
    ratios = cells[1:] / cells[:-1]
    assert np.all(np.maximum(ratios, 1 / ratios) <= 1.3 + 1e-9)
    for face in [0., *FACES, 40e-3]:
        assert np.min(abs(nodes - face)) <= 1e-12
    assert len(ends) == len(widths) == len(edges)
    for edge, end, width in zip(edges, ends, widths):
        i = np.searchsorted(nodes, edge.position) - 1
        assert abs(cells[i] - width) <= 1e-12
        assert abs(nodes[i + int(edge.metal_side == 1)] - end) <= 1e-12
        assert abs(end - edge.metal_side * EDGE_OFFSET * width - edge.position) <= 1e-12



def test_sliver_refusal_names_block_and_nearest_face():
    face = BLOCK[1] + 0.01 * S
    with pytest.raises(EdgeAwareProfileRefusal) as caught:
        edge_aware_profile(0., 40e-3, DX, faces=[face], uniform_blocks=[BLOCK])
    assert str(BLOCK) in str(caught.value)
    assert f"face at {face}" in str(caught.value)
    assert caught.value.blocked_runs[0]["lo"] == BLOCK[1]
    assert caught.value.blocked_runs[0]["hi"] == face


@pytest.mark.parametrize("blocks, options, reason", [
    ([(2, 3.1, 0.5)], {}, "integer"),
    ([(2, 4, 0)], {}, "cell"),
    ([(2, 4, -0.5)], {}, "cell"),
    ([(2, 4, 2)], {}, "cell"),
    ([(-1, 1, 0.5)], {}, "inside"),
    ([(9, 11, 0.5)], {}, "inside"),
    ([(2, 4, 0.5)], {"sheet_edges": [SheetEdge(3, 1)]}, "sheet edge"),
    ([(2, 4, 0.5)], {"sheet_edges": [SheetEdge(4, -1)]}, "sheet edge"),
    ([(3, 5, 1), (2, 4, 0.5)], {}, "overlaps"),
    ([(2, 4, 0.5)], {"faces": [3 + 2e-12]}, "face"),
    ([(2, 4, 0.5)], {"min_cell": 0.2}, "min_cell"),
])
def test_invalid_block_names_its_constraint(blocks, options, reason):
    with pytest.raises(ValueError, match=rf"uniform block .*{reason}") as caught:
        edge_aware_profile(0., 10., 1., uniform_blocks=blocks, **options)
    assert type(caught.value) is ValueError
    assert str(tuple(map(float, blocks[0]))) in str(caught.value)


def test_box_forwards_block_without_stencil_faces_only_on_requested_axis():
    sheet = Box((0., 18.8e-3, 1e-3), (40e-3, 21.2e-3, 1e-3))
    profiles = edge_aware_profiles((40e-3, 40e-3, 3e-3), DX, sheets=[sheet],
                                   uniform_blocks={"y": [BLOCK]})
    cells = profiles["dy_profile"]
    _check_block(cells, np.r_[0., np.cumsum(cells)], BLOCK)
    assert len(profiles["dx_profile"]) == 80


def test_blocks_cannot_be_lost_in_an_axis_or_floor_selection():
    with pytest.raises(ValueError, match="uniform block .*axis 'z'"):
        edge_aware_profiles((10.,) * 3, 1., uniform_blocks={"z": [(2, 4, 1)]})
    with pytest.raises(ValueError, match="uniform block .*min_cell"):
        edge_aware_profiles((10.,) * 3, 1., uniform_blocks={"y": [(2, 4, 1)]},
                            min_cell={"y": 0.1})


def test_adjacent_blocks_can_include_the_pinned_end():
    blocks = [(2., 3.6, 0.8), (0., 2., 1.)]
    prof = edge_aware_profile(0., 10., 1., boundary_cell=1., faces=[2.8 + 5e-13],
                              uniform_blocks=blocks)
    for block in blocks:
        _check_block(prof.cells, prof.nodes, block)
    assert prof.cells[-1] == 1.


def test_conflicting_end_pin_is_not_silently_replaced():
    with pytest.raises(EdgeAwareProfileRefusal, match="uniform block .*boundary_cell"):
        edge_aware_profile(0., 10., 1., boundary_cell=1.,
                           uniform_blocks=[(0., 2., 0.5)])
