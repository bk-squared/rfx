"""Admit a rectangular guide mode only on a realized conducting aperture."""

from rfx.errors import RfxRefusal
from rfx.model.graded_admission import host_cells
import jax
import jax.numpy as jnp

from rfx._internal._precision import resolve_field_dtype
import numpy as np

from rfx.boundaries.depths import Kind, grid_face_depths
from rfx.model.operands import realized_operands


_DEFAULT = object()


def refuse_bare_waveguide_edges(sim, grid, *, lane, conformal_weights=_DEFAULT):
    """Read production PEC operands before dispatch hands off to one device.

    An aperture edge is a line of tangential electric edges on the source
    plane. A PEC domain face at that node plane, realized PEC edges, or a
    conformal wall must cover the entire line. A clamped length lbar < 1
    means PEC cuts the edge or an incident H face constrains it through
    the SC clamp. Dispatch judges
    the weights run() forms by default; run_uniform judges the ones it
    formed. Distance names the nearest parallel conductor plane covering
    that same span, not a conductor touching only its corner.
    """
    from rfx.model.conductors import realized_conductors

    with jax.ensure_compile_time_eval():
        root = realized_conductors(sim, grid, nonuniform=sim._uses_nonuniform_mesh)
        if conformal_weights is _DEFAULT:
            conformal_weights = default_conformal_weights(sim, grid, root)
        operands = realized_operands(grid, None, {
            "pec_mask": root.pec_cells, "pec_edge_masks": root.pec_edges,
            "conformal_weights": conformal_weights}, ())
        masks = {}
        for record in operands:
            if isinstance(record.array, jax.core.Tracer):
                raise RfxRefusal(
                    f"{lane}: waveguide aperture conductor check cannot judge traced "
                    f"PEC operand {record.name}; provide static PEC walls.")
            if record.name.startswith("pec_edge_masks."):
                edges = np.asarray(record.array, dtype=bool)
            elif record.name.startswith("conformal_weights."):
                edges = np.asarray(record.array) < 1.0
            else:
                continue
            masks[record.component] = masks.get(record.component, False) | edges
        _check_edges(sim, grid, masks, lane)


def refuse_walls_missing_from_reference(sim, grid, reference, *, normalize):
    """Refuse ``normalize=True`` or ``"flux"`` where the empty guide it divides by would not be a guide.

    That reference keeps the walls of the domain and nothing that was drawn. *reference* builds it; it is
    asked for only when the domain faces alone do not close every aperture.
    """
    with jax.ensure_compile_time_eval():
        if not any(_bare_edges(sim, grid, {})):
            return
    try:
        refuse_bare_waveguide_edges(reference(), grid, lane="reference")
    except ValueError:
        name, bare = next(_bare_edges(sim, grid, {}))
        way = ("Make the domain as wide as the guide and declare its faces PEC, or use a uniform mesh with "
               "normalize=False." if sim._uses_nonuniform_mesh else
               "Use normalize=False, or normalize='flux' with port_reference_sims=[...]: one model per port that "
               "keeps that port's guide walls, carried straight through, and leaves out the device. Where the guides "
               "at the ports differ in width there is no such model; use normalize=False.")
        raise RfxRefusal(
            f"compute_waveguide_s_matrix(normalize={normalize!r}) divides by a second run of the empty guide, "
            f"and that run has only the walls of the domain. Waveguide port {name!r} is closed by metal drawn "
            "inside the domain (" + "; ".join(edge.partition(",")[0] for edge in bare)
            + f"), so the reference wave would spread past those walls and S would be wrong. {way}") from None


def default_conformal_weights(sim, grid, root=None):
    """Weights run() forms when ``conformal_pec`` follows Boundary(conformal=True)."""
    if sim._uses_nonuniform_mesh or not sim._boundary_spec.conformal_faces():
        return None
    if root is None:
        from rfx.model.conductors import realized_conductors
        root = realized_conductors(sim, grid)
    pec_shapes = root.assembly[4]
    if not pec_shapes:
        return None
    dtype = jnp.promote_types(resolve_field_dtype(sim._precision) or jnp.float32, jnp.float32)
    if sim._dt_pin is not None:
        from rfx.geometry.cell_table import build_cell_table
        from rfx.model.conformal_rules import conformal_fractions_from_table
        table = build_cell_table(grid, pec_shapes, include_trailing_node=True)
        return conformal_fractions_from_table(table, grid, "cut_cell_floor", pec_shapes=pec_shapes, field_dtype=dtype)[0]
    from rfx.geometry.conformal import clamp_conformal_weights
    from rfx.geometry.conformal_cells import compute_conformal_fractions
    lengths = compute_conformal_fractions(grid, pec_shapes, field_dtype=dtype)[0]
    return clamp_conformal_weights(*lengths, 0.1)


def _check_edges(sim, grid, masks, lane):
    for name, bare in _bare_edges(sim, grid, masks):
        raise ValueError(
            f"{lane}: Waveguide port {name!r} has bare aperture edges: "
            + "; ".join(bare)
            + ". Draw a PEC wall on each aperture edge, or make the domain cross-section "
            "equal to the aperture and declare its transverse faces PEC. The TE mode "
            "requires conductors at its aperture edges on both meshes.")


def _bare_edges(sim, grid, masks):
    """Name of each port with an aperture edge that no conductor covers, and those edges."""
    from rfx.geometry.rasterize_grid import _axis_node_positions
    from rfx.model.graded_grid import position_to_index
    from rfx.runners.nonuniform import _range_to_slice_nu

    faces = {face.name: face for face in grid_face_depths(grid, spec=sim._boundary_spec)}
    nodes = {axis: np.asarray(_axis_node_positions(
        host_cells(grid, axis), getattr(grid, f"pad_{axis}_lo"))) for axis in "xyz"}
    for number, entry in enumerate(sim._waveguide_ports):
        normal = "xyz".index(entry.direction[1])
        transverse = [a for a in range(3) if a != normal]
        point = [0., 0., 0.]
        point[normal] = entry.x_position
        source = (position_to_index(grid, tuple(point)) if sim._uses_nonuniform_mesh
                  else grid.position_to_index(tuple(point)))[normal]
        spans = {}
        for a in transverse:
            axis = "xyz"[a]
            if sim._uses_nonuniform_mesh:
                spans[a], _ = _range_to_slice_nu(grid, axis, getattr(entry, f"{axis}_range"))
            else:
                spans[a], _ = sim._waveguide_axis_slice(entry, grid, axis)
        bare = []
        for a in transverse:
            axis = "xyz"[a]
            tangent = next(b for b in transverse if b != a)
            cut = [slice(None)] * 3
            cut[normal] = source
            cut[tangent] = slice(spans[tangent][0], spans[tangent][1] - 1)
            mask = masks.get("xyz"[tangent])
            conductor = np.zeros(grid.shape[a], dtype=bool)
            if mask is not None:
                line = mask[tuple(cut)]
                conductor = np.all(line, axis=0 if tangent < a else 1)
            for side, index in (("lo", 0), ("hi", grid.shape[a] - 1)):
                face = faces[f"{axis}_{side}"]
                if face.kind == Kind.PEC and getattr(grid, f"pad_{axis}_{side}") == 0:
                    conductor[index] = True
            for side, plane in (("lo", spans[a][0]), ("hi", spans[a][1] - 1)):
                if conductor[plane]:
                    continue
                locations = nodes[axis][conductor]
                distance = (f"{np.min(np.abs(locations - nodes[axis][plane])) * 1e3:.9g} mm"
                            if locations.size else "none (no conductor covers this span)")
                bare.append(f"{axis}_{side} node plane {nodes[axis][plane] * 1e3:.9g} mm, "
                            f"nearest conductor distance {distance}")
        if bare:
            yield entry.name or number, bare
