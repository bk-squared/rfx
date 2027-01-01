"""RLC scalar solves followed by one field scatter per component."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.lumped import rlc_element_values


def coupled_edges(cell, axis, shape, periodic):
    """Edges of the other two directions that meet this edge at its end nodes, as ``(axis, cell)``."""
    found = []
    for end in (0, 1):
        node = [n + end * (a == axis) for a, n in enumerate(cell)]
        for other in range(3):
            if other == axis:
                continue
            for back in (0, 1):
                edge = tuple((n - back * (a == other)) % shape[a] if periodic[a] else n - back * (a == other)
                             for a, n in enumerate(node))
                if all(0 <= n < size for n, size in zip(edge, shape)) and (other, edge) not in found:
                    found.append((other, edge))
    return tuple(found)


@partial(jax.jit, static_argnames=("axis", "others", "periodic", "boundary"))
def _response(current, cell, cells, nodes, eps, sigma, dt, *, axis, others, periodic, boundary):
    from rfx.core.node_tensor import add_node_increment
    zeros = tuple(jnp.zeros_like(e) for e in eps)
    curls = tuple(z.at[tuple(cell)].set(jnp.asarray(current, z.dtype)) if a == axis else z for a, z in enumerate(zeros))
    field = add_node_increment(zeros, zeros, curls, nodes, eps, sigma, dt, periodic=periodic, boundary=boundary)
    return jnp.stack([field[other][tuple(edge)] for other, edge in zip(others, cells)])


def _coupled_response(cell, axis, denominator, materials, dt, *, periodic, boundary):
    """Edges that may couple to this one, and the V/m on each per V/m that a current in this edge adds to it."""
    tensor = materials.components.tensor
    edges = coupled_edges(cell, axis, tensor.eps[axis].shape, periodic)
    response = _response(denominator, jnp.asarray(cell, dtype=jnp.int32), jnp.asarray([edge for _, edge in edges], dtype=jnp.int32),
                         tensor.node_smoothing, tensor.eps, materials.components.sigma_update, dt, axis=axis,
                         others=tuple(other for other, _ in edges), periodic=tuple(periodic), boundary=boundary)
    return edges, response


def coupled_drive_columns(sources, materials, dt, *, periodic, boundary=None, grid=None):
    """What a port or a current source adds to the edges the node tensor couples to its own.

    Its current stands beside the curl of H in Ampere's law and passes through the same matrix. Put on its
    own edge alone, a source and a receiver could not change places. A source declared as a
    field sets its own edge only. Rows for :func:`rfx.core.drives.drive_layout`.
    """
    from rfx._internal._uniform_specs import FieldSourceSpec
    from rfx.model.floquet_source import FloquetSheet
    from rfx.sources.msl_mode_launch import ModeSheet
    from rfx.lumped import edge_update_denominator
    tensor = materials.components.tensor if materials.components is not None else None
    if tensor is None or tensor.node_smoothing is None:
        return ()
    rows = []
    for n, source in enumerate(sources):
        if isinstance(source, (FieldSourceSpec, FloquetSheet, ModeSheet)):
            continue
        cell, component = tuple(int(v) for v in source[:3]), source[3]
        edges, response = _coupled_response(
            cell, "xyz".index(component[1]), edge_update_denominator(materials, cell, component, dt, tuple(periodic), grid=grid),
            materials, dt, periodic=periodic, boundary=boundary)
        if not is_tracer(response):
            response = np.asarray(response)
            if not response.any():
                continue
        for other in range(3):
            if picks := [p for p, (found, _) in enumerate(edges) if found == other]:
                rows.append((n, "e" + "xyz"[other], [edges[p][1] for p in picks], response[np.asarray(picks)]))
    return tuple(rows)


def element_columns(metas, materials, dt, *, periodic, boundary=None):
    """What a solved element's correction of its own edge adds to the edges the node tensor couples to it.

    An element's current enters the field through the same matrix as the curl, so with off-diagonal
    couplings it also acts on the edges that share a node with its own. Without them the
    work the field loses is not the work the element takes, and a lossless inductor can feed the field.
    One entry per element: ``((axis, cells, V/m per V/m of the element's own correction), ...)``, read
    from the step's own operator (:func:`rfx.core.node_tensor.add_node_increment`) with a current on
    the element's edge alone. Two solved elements on edges that couple need one common solve and are refused.
    """
    tensor = materials.components.tensor if materials.components is not None else None
    if tensor is None or tensor.node_smoothing is None:
        return None
    solved = {("xyz".index(m.component[1]), (int(m.i), int(m.j), int(m.k))): n
              for n, m in enumerate(metas) if m.is_series or m.has_inductor}
    columns: list[tuple] = [() for _ in metas]
    for (axis, cell), n in solved.items():
        edges, response = _coupled_response(cell, axis, metas[n].D0, materials, dt, periodic=periodic, boundary=boundary)
        others = tuple(other for other, _ in edges)
        cells = jnp.asarray([edge for _, edge in edges], dtype=jnp.int32)
        known = not is_tracer(response)
        for value, edge in zip(response, edges):
            if edge in solved and not (known and float(value) == 0.0):
                raise RfxUnsupported(
                    f"subpixel_smoothing='full_tensor' couples the {metas[n].component} edge of cell {cell} to the "
                    f"{metas[solved[edge]].component} edge of cell {edge[1]}, and each carries a lumped element that "
                    "is solved with its own edge. Two such solves on coupled edges act on a field the other one "
                    "changes in the same step. Put the elements on edges that do not share a node, or use "
                    "subpixel_smoothing=True, which has no coupling between field components"
                    + ("." if known else "; under jax.jit the coupling is not known, so any two that share a node are refused."))
        if known and not bool(jnp.any(response)):
            continue
        columns[n] = tuple(
            (other, tuple(cells[jnp.asarray(picks)].T), response[jnp.asarray(picks)])
            for other in range(3) if (picks := [p for p, found in enumerate(others) if found == other]))
    return tuple(columns)


def update_rlc_elements(state, rlc_states, metas, e_prevs, columns=None):
    """Read every element from the pre-RLC field, then publish all writes.

    Only solved elements (series, or parallel with an inductor) write their
    edge; folded elements write nothing. Admission already refuses two solved
    elements on one edge, so the written edges are disjoint and one
    scatter equals the old element-by-element writes. ``columns``
    (:func:`element_columns`) carries each correction to the edges the node tensor couples to it.
    """
    updated_states = []
    writes = {}
    carried = []
    for n, (rlc_state, meta, e_prev) in enumerate(zip(rlc_states, metas, e_prevs, strict=True)):
        field = getattr(state, meta.component)
        cell = (meta.i, meta.j, meta.k)
        value, updated = rlc_element_values(field[cell], rlc_state, meta, e_prev)
        updated_states.append(updated)
        if meta.is_series or meta.has_inductor:
            indices, values = writes.setdefault(meta.component, ([], []))
            if cell in indices:
                raise NotImplementedError(
                    f"two solved RLC elements share the {meta.component} edge "
                    f"of cell {cell}; refuse_stacked_solved_elements "
                    "must run before the step is built.")
            indices.append(cell)
            values.append(value.astype(field.dtype))
            if columns is not None:
                carried.append((value - field[cell], columns[n]))
    fields = {}
    for component, (indices, values) in writes.items():
        index = jnp.asarray(indices, dtype=jnp.int32)
        field = getattr(state, component)
        fields[component] = field.at[tuple(index[:, axis] for axis in range(3))].set(
            jnp.stack(values))
    for correction, column in carried:
        for axis, cells, share in column:
            component = "e" + "xyz"[axis]
            field = fields.get(component, getattr(state, component))
            fields[component] = field.at[cells].add((correction * share).astype(field.dtype))
    return state._replace(**fields), updated_states
