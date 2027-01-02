"""Refuse a run whose traced cell widths put a body on other cells than ``nominal_profiles`` does.

A body keeps the metres it was drawn in, and a cell belongs to it when its centre lies inside. A face of a Box
therefore sits on its nearest node, the lower one at a tie, as a probe or a port does. While the nodes move less than
that, the body moves with its cells; past it, the run would solve a body with a cell more or less. A thin metal sheet
or wire is not judged: it is resolved on the nominal mesh and stays on its nodes. Metal that the nominal mesh cannot
hold, or that gets no cell on the mesh of the run, is refused as on a concrete mesh.

A trace needs ``nominal_profiles`` for an axis to be judged on it; without them there is nothing to compare with.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._grid_metric import node_tie_tol
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.geometry.coverage import box_axis_volume
from rfx.geometry.csg import Box

REMEDY = ("so the run would solve another body than the one drawn. Set nominal_profiles to the cell widths of this "
          "run and draw the body at the place it has now.")


class _Nominal(NamedTuple):
    """The declared mesh of a traced one: ``axes`` are those with declared widths, the others keep the run's."""

    grid: object
    axes: tuple


def nominal_mesh(grid):
    """The declared mesh behind a traced one, or None where no traced axis has ``nominal_profiles``."""
    from rfx.model.graded_admission import nominal_cells

    if not hasattr(grid, "_axis_store"):
        return None
    fields, axes = {}, []
    for axis, (store, exact) in enumerate((("dx_arr", "dx_arr_f64"), ("dy_arr", "dy_arr_f64"), ("dz", "dz_f64"))):
        widths = nominal_cells(grid, axis, padded=True)
        if widths is not None:
            fields[store] = fields[exact] = widths
            axes.append(axis)
    return _Nominal(grid._replace(**fields), tuple(axes)) if axes else None


def _interior(grid, axis, *, cells):
    """Entries between the walls: the padding takes its material from the last cell inside."""
    _, size, low, high = grid._axis_layout(axis)
    return slice(low, size - high - int(cells and "xyz"[axis] not in grid.periodic_axes))


def _moved(line, nominal, widths):
    """Samples that lie farther from their nominal place than rounding explains."""
    return abs(line - nominal) > node_tie_tol(nominal, widths, line.dtype)


def _changed(mask, nominal, moved):
    """How many samples changed sides, of those that moved. ``moved`` holds a line per axis, None where it is fixed.

    Only the block of ``nominal`` that holds the body enters the compiled program.
    """
    any_moved = jnp.zeros((1,) * np.ndim(mask), bool)
    for axis, line in enumerate(moved):
        if line is not None:
            any_moved = any_moved | line.reshape([-1 if a == axis else 1 for a in range(np.ndim(mask))])
    if is_tracer(nominal):
        return jnp.sum((mask != nominal) & any_moved)
    held = np.asarray(nominal)
    spans = [np.flatnonzero(held.any(axis=tuple(b for b in range(held.ndim) if b != a))) for a in range(held.ndim)]
    block = tuple(slice(int(s[0]), int(s[-1]) + 1) if len(s) else slice(0, 0) for s in spans)
    live = mask & any_moved
    moved_block = jnp.broadcast_to(any_moved, mask.shape)[block]
    return jnp.sum(live) - jnp.sum(live[block]) + jnp.sum((mask[block] != held[block]) & moved_block)


def _traced_shape(shape):
    return any(is_tracer(leaf) for part in (shape, getattr(shape, "declared", shape))
               for leaf in jax.tree.leaves(getattr(part, "__dict__", {})))


def _named(shape, name):
    return f"the {type(getattr(shape, 'declared', shape)).__name__} of {name!r}"


class MovedBodies:
    """The volumes of one assembly, judged together before the first step.

    A Box is compared on the host from the mesh lines alone, so it adds nothing to the compiled program.
    """

    def __init__(self, grid, coords, centres, cell_sizes, domain_faces):
        self.nominal = nominal_mesh(grid)
        self.live = grid, coords, centres, cell_sizes, domain_faces
        self.metal: list = []
        self.unsized: list = []
        self.boxes: list = []
        self.counts: list = []
        self.names: list = []
        if self.nominal is None:
            return
        from rfx.geometry.rasterize_grid import (
            cell_sizes_from_nonuniform_grid, centres_from_nonuniform_grid, coords_from_nonuniform_grid,
            volume_domain_faces)
        drawn = self.nominal.grid
        nodes = coords_from_nonuniform_grid(drawn)
        self.drawn = (drawn, nodes, centres_from_nonuniform_grid(drawn, nodes),
                      cell_sizes_from_nonuniform_grid(drawn), volume_domain_faces(drawn, nodes))

    def add_metal(self, shape, mask, name, part=None):
        """A metal volume: the size rules of a concrete mesh on the nominal one, and a cell at least in the run."""
        grid = self.live[0]
        if mask is None or not (hasattr(grid, "is_traced") and any(grid.is_traced(a) for a in "xyz")):
            return
        if not _traced_shape(shape):
            if self.nominal is not None:
                from rfx.geometry.rasterize_grid import classify_pec_entry
                drawn, nodes, middles, sizes, faces = self.drawn
                classify_pec_entry(shape, nodes, middles, sizes, name=name, part=part,
                                   grid=drawn if drawn.periodic_axes else None, domain_faces=faces)
            if getattr(shape, "points", None) is None and (self.nominal is None or any(map(is_tracer, self.drawn[3]))):
                self.unsized.append((shape, name, part))
        self.metal.append((_named(shape, name), jnp.any(mask)))
        self.add(shape, mask, name)

    def add(self, shape, mask, name):
        """Compare the cells ``mask`` of a volume with those it has on the nominal mesh."""
        if self.nominal is None or mask is None:
            return
        body = _named(shape, name)
        if type(shape) is Box and not _traced_shape(shape):
            self.boxes.extend((body, axis, float(shape.corner_lo[axis]), float(shape.corner_hi[axis]))
                              for axis in self.nominal.axes)
            return
        from rfx.geometry.rasterize_grid import _material_cell_mask
        grid, _, centres, _, _ = self.live
        drawn, nodes, middles, sizes, faces = self.drawn
        here = tuple(_interior(grid, a, cells=True) if a in self.nominal.axes else slice(None) for a in range(3))
        with nullcontext() if _traced_shape(shape) else jax.ensure_compile_time_eval():
            nominal = _material_cell_mask(shape, nodes, middles, grid=drawn if drawn.periodic_axes else None,
                                          cell_sizes=sizes, domain_faces=faces, name=name, refuse_empty=False)
        moved = [_moved(centres[a], middles[a], sizes[a])[here[a]] if a in self.nominal.axes else None for a in range(3)]
        self.counts.append(_changed(mask[here], nominal[here], moved))
        self.names.append(body)

    def refuse(self):
        """Stop the run in every calling mode when a body changed its cells, or a metal volume has none."""
        if self.unsized:
            from rfx.geometry.rasterize_grid import _refuse_subcell, _subcell_axes
            from rfx.materials.thin_conductor import sheet_bounds
            thin = tuple((*sheet_bounds(shape), shape, name, part) for shape, name, part in self.unsized)

            grid, nodes, _, sizes, _ = self.live

            def size(nodes, sizes):
                for low, high, *body in thin:
                    if low is not None and (short := _subcell_axes(low, high, nodes, sizes, grid)):
                        _refuse_subcell(short, *body)

            _stop("size of a metal volume", size, (nodes.x, nodes.y, nodes.z), tuple(sizes))
        if self.metal:
            metal, held = zip(*self.metal)

            def judge(*held):
                for body, any_cell in zip(metal, held):
                    if not any_cell:
                        raise TracedStructureRefusal(
                            f"traced mesh: {body} holds no cell of the mesh the run built, so the metal would be missing. "
                            "Resolve it with cells no wider than its smallest thickness, or draw a zero-thickness Box "
                            "for a sheet and a PolylineWire for a wire.")

            _stop("metal volume", judge, *held)
        if not (self.boxes or self.counts):
            return
        boxes, names, axes = tuple(self.boxes), tuple(self.names), self.nominal.axes
        grid, _, *live = self.live
        _, _, *drawn = self.drawn
        here = {a: _interior(grid, a, cells=True) for a in axes}

        def lines(mesh):
            centres, sizes, faces = mesh
            return {a: (centres[a], sizes[a], None if faces is None else faces[a]) for a in axes}

        nominal = lines(drawn)

        def check(built, counts):
            for body, axis, low, high in boxes:
                run, plan = ((line, box_axis_volume(line, low, high, sizes, face)[here[axis]])
                             for line, sizes, face in (built[axis], nominal[axis]))
                moved = _moved(run[0], plan[0], nominal[axis][1])[here[axis]]
                if not np.any((run[1] != plan[1]) & moved):
                    continue
                if not (np.any(plan[1]) and np.any(run[1])):
                    raise TracedStructureRefusal(
                        f"traced mesh: {body} between {'xyz'[axis]}={low:.9g} and {high:.9g} m holds no cell on "
                        f"{'the mesh the run built' if np.any(plan[1]) else 'the declared nominal_profiles= profile'}, "
                        f"but holds one on the other of the two meshes, {REMEDY}")
                was, now = ((np.argmax(cells), len(cells) - np.argmax(cells[::-1])) for cells in (plan[1], run[1]))
                side = int(now[0] == was[0])
                raise TracedStructureRefusal(
                    f"traced mesh: {body} has its {('low', 'high')[side]} face at {'xyz'[axis]}={(low, high)[side]:.9g} m on "
                    f"interior node {was[side]} of the declared nominal_profiles= profile, but on node {now[side]} "
                    f"of the mesh the run built, {REMEDY}")
            for body, count in zip(names, counts):
                if count:
                    raise TracedStructureRefusal(
                        f"traced mesh: {body} holds other cells than on the declared nominal_profiles= profile "
                        f"({int(count)} differ), {REMEDY}")

        _stop("body cells", check, lines(live), tuple(self.counts))


def refuse_moved_sheet(grid, name, sample):
    """Refuse a sheet on a traced mesh that covers other places than on the nominal one.

    ``sample(grid)`` gives what the sheet covers on a mesh, as pairs of a mask and a flag per axis that tells cells or
    edges from nodes. A mask has length one along an axis it does not resolve.
    """
    nominal = nominal_mesh(grid)
    if nominal is None:
        return
    moved, count = jnp.zeros((), bool), jnp.zeros((), int)
    for axis in nominal.axes:
        widths = nominal.grid._axis_store(axis)
        moved = moved | jnp.any(_moved(grid._axis_store(axis), widths, widths))
    for (mask, cells), (drawn, _) in zip(sample(grid), sample(nominal.grid), strict=True):
        here = tuple(_interior(grid, a, cells=cells[a]) if a in nominal.axes and mask.shape[a] > 1 else slice(None)
                     for a in range(3))
        count = count + jnp.sum(mask[here] != drawn[here])

    def check(count):
        if count:
            raise TracedStructureRefusal(
                f"traced mesh: the sheet {name!r} covers other mesh cells or edges than on the declared "
                f"nominal_profiles= profile ({int(count)} differ), {REMEDY} A sheet edge between two nodes, "
                "or a metal sheet, which keeps its nodes, allows a larger move.")

    _stop("sheet cells", check, jnp.where(moved, count, 0))


def _stop(what, check, *values):
    from rfx._traced_check import traced_check

    traced_check("traced mesh", what, check, *values)
