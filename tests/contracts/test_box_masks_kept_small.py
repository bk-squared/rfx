"""Inspecting a model keeps each drawn body by its index box, not by a mask of the whole grid."""
import numpy as np
import jax
import pytest

from rfx import Box, Simulation, Sphere
from rfx.boundaries._cell_mask import CellMask, kept_mask

MM = 1e-3
SIDE = 24


def _model(count, material, graded=False):
    mesh = {f"d{a}_profile": np.full(SIDE, MM) for a in "xyz"} if graded else {}
    sim = Simulation(freq_max=10e9, domain=(SIDE * MM,) * 3, dx=MM, boundary="cpml", cpml_layers=4, **mesh)
    sim.add_material("glass", eps_r=4.0)
    for n in range(count):
        low = [(3 + 3 * v) * MM for v in (n % 6, n // 6, 1)]
        sim.add(Box(tuple(low), tuple(v + MM for v in low)), material=material)
    sim.add_source((2 * MM,) * 3, "ez")
    sim.add_probe((20 * MM,) * 3, "ez")
    return sim


def _held_bytes(value):
    """Bytes of the distinct array buffers that ``value`` reaches."""
    seen, buffers, stack = set(), {}, [value]
    while stack:
        item = stack.pop()
        if item is None or isinstance(item, (str, bytes, int, float, type)) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, np.ndarray):
            root = item
            while isinstance(root.base, np.ndarray):
                root = root.base
            buffers[root.__array_interface__["data"][0]] = root.nbytes if 0 not in item.strides else 1
        elif isinstance(item, jax.Array):
            buffers[item.unsafe_buffer_pointer()] = item.nbytes
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif type(item).__module__.startswith("rfx"):
            stack.extend(getattr(item, "__dict__", {}).values())
            stack.extend(getattr(item, name, None) for name in getattr(type(item), "__slots__", ()))
    return sum(buffers.values())


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("material", ["glass", "pec"])
def test_kept_memory_does_not_grow_with_the_grid_per_box(material, graded):
    held = {}
    for count in (2, 12):
        sim = _model(count, material, graded)
        sim.preflight()
        record = sim.realized_geometry()
        assert len(record.entities) == count
        held[count] = _held_bytes(sim)
        nodes = record.entities[0].mask.size
    assert held[2] > nodes
    assert (held[12] - held[2]) / 10 < nodes / 20


def test_record_hands_out_the_same_read_only_arrays():
    sim = _model(3, "pec")
    sim.add(Sphere((12 * MM,) * 3, 3 * MM), material="glass")
    record = sim.realized_geometry()
    total = np.zeros_like(record.edge_masks[0])
    for entity in record.entities:
        for mask in (entity.mask, *entity.edge_masks):
            assert type(mask) is np.ndarray and mask.dtype == bool and not mask.flags.writeable
        assert entity.mask is entity.mask
        if entity.kind == "volume":
            assert entity.mask.sum() == 1 and [m.sum() for m in entity.edge_masks] == [4, 4, 4]
            total |= entity.edge_masks[0]
    np.testing.assert_array_equal(total, record.edge_masks[0])


def _shapes():
    rng = np.random.default_rng(3)
    filled = np.zeros((7, 6, 5), dtype=bool)
    filled[2:5, 1:3, 4:5] = True
    ragged = np.zeros((7, 6, 5), dtype=bool)
    ragged[1:6, 2:5, 1:4] = rng.random((5, 3, 3)) > 0.5
    return {"filled": filled, "ragged": ragged, "empty": np.zeros((7, 6, 5), dtype=bool),
            "whole": np.ones((7, 6, 5), dtype=bool), "random": rng.random((7, 6, 5)) > 0.5}


@pytest.mark.parametrize("name", list(_shapes()))
def test_kept_mask_answers_as_the_array(name):
    dense = _shapes()[name]
    kept = kept_mask(dense)
    assert isinstance(kept, CellMask)
    np.testing.assert_array_equal(np.asarray(kept), dense)
    assert kept.shape == dense.shape and kept.size == dense.size and len(kept) == len(dense)
    for axis in (None, 0, 1, 2, -1, (0, 1), (0, 2), (1, 2), (0, 1, 2)):
        for reduce in (np.any, np.all, np.sum):
            got, want = reduce(kept, axis=axis), reduce(dense, axis=axis)
            np.testing.assert_array_equal(got, want)
            assert np.asarray(got).dtype == np.asarray(want).dtype
    for got, want in zip(np.nonzero(kept), np.nonzero(dense), strict=True):
        np.testing.assert_array_equal(got, want)
    for index in (3, -1, (2, 1, 4), (slice(None), 2), (slice(None), slice(None), 4), (slice(1, 5), 2, slice(None, None, 2)),
                  (Ellipsis, 1), (None, 2), dense):
        np.testing.assert_array_equal(kept[index], dense[index])
    for axis in range(3):
        np.testing.assert_array_equal(np.take(kept, 1, axis=axis), np.take(dense, 1, axis=axis))
    np.testing.assert_array_equal(kept & ~dense, np.zeros_like(dense))
    np.testing.assert_array_equal(dense | kept, dense)
    assert np.count_nonzero(kept) == dense.sum()
    with pytest.raises(IndexError):
        kept[7]
