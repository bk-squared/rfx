"""Host placement of a fixed microstrip line on a moving mesh."""

import jax

from rfx._declarations import declaration_variant
from rfx._traced_refusal import TracedStructureRefusal
from rfx.model.line_port_mesh import (
    admit_line_port_window, line_port_layout_grid, traced_line_axes,
)


def msl_layout_declaration(sim):
    """Resolve host-only geometry without replacing any width in the solve."""
    axes = traced_line_axes(sim)
    if not axes:
        return sim
    if any(getattr((sim._nominal_profiles or {}).get(axis), "traced_cells", None) is None
           for axis in axes):
        raise TracedStructureRefusal(
            "MSL on a traced mesh needs nominal_profiles= with explicit traced_cells.")
    return declaration_variant(
        sim, _nominal_profiles=None,
        **{f"_d{axis}_profile": sim._nominal_profiles[axis].cells for axis in axes},
    )


def checked_on_nominal_mesh(sim, check, *args):
    """Run a geometry check on the nominal widths of a moving mesh; False on a concrete one."""
    layout = msl_layout_declaration(sim)
    if layout is sim:
        return False
    with jax.ensure_compile_time_eval():
        check(layout, *args)
    return True


def msl_geometry_edges(sim, grid, edges, periodic):
    """Read the metal at a port on the host when a solid's cells are compiled.

    A solid takes its cells from live node positions, so a compiled call holds
    its edge masks as traced arrays. The port's own nodes cannot move
    (:func:`admit_msl_mesh`), so the same drawing on the nominal nodes gives
    the metal that the attachment check reads. Stepping keeps the live masks.
    """
    from rfx.core.jax_utils import is_tracer
    if edges is None or not traced_line_axes(sim) or not any(is_tracer(m) for m in edges):
        return edges
    from rfx.model.conductors import realized_conductors
    with jax.ensure_compile_time_eval():
        return realized_conductors(
            msl_layout_declaration(sim), line_port_layout_grid(sim, grid, feature="MSL"),
            nonuniform=True, periodic=periodic).pec_edges


def msl_launch_permittivity(entry, value):
    """The feed permittivity that shapes a launch solved on the host."""
    from rfx.core.jax_utils import is_tracer
    if is_tracer(value):
        raise TracedStructureRefusal(
            f"MSL port {entry.name!r}: mode={entry.mode!r} shapes the launch with a "
            "field solve on the host, and the permittivity at the feed is traced "
            "(one traced material makes the whole permittivity array traced). The "
            "derivative of that field solve is not implemented. Use mode='uniform', "
            "or pass eps_r_sub=, which holds the launch and the line that S is "
            "referred to at that value.")
    return float(value)


def msl_fixture_permittivity(sim, eps, cell, entry):
    """Use the same drawn cell as the concrete launch and check it on every call."""
    from rfx._traced_check import traced_check
    from rfx.core.jax_utils import is_tracer
    value = eps[cell]
    if not is_tracer(value) or not traced_line_axes(sim):
        return msl_launch_permittivity(entry, value)
    with jax.ensure_compile_time_eval():
        fixed = msl_layout_declaration(sim)._msl_assemble_once()
        if fixed is None or is_tracer(fixed[1].eps_r):
            raise TracedStructureRefusal(
                "MSL on a moving mesh needs a fixed feed material or explicit eps_r_sub.")
        reference = float(fixed[1].eps_r[cell])

    def check(actual):
        if float(actual) != reference:
            raise TracedStructureRefusal(
                "MSL on a moving mesh changed the feed material. Specify eps_r_sub.")

    traced_check("MSL", "fixed feed material", check, value)
    return reference


def admit_msl_current_loop(sim, entries, spans, trace_planes):
    """A thick metal trace can put the top of the H loop above the feed."""
    if "z" not in traced_line_axes(sim):
        return
    from rfx.model.graded_admission import refuse_window_cells
    grid = sim._build_nonuniform_grid()
    for entry, span, (_, top) in zip(entries, spans, trace_planes, strict=True):
        refuse_window_cells(
            grid, "z", slice(max(0, span["k_lo"] - 1), top + 2),
            f"MSL {entry.name!r} current loop",
        )


def admit_msl_mesh(sim):
    """Protect the launch, rear stub, full probe ladder and H neighbours."""
    from rfx.sources.msl_port import (
        compute_msl_mode_profile, msl_cross_section_span, msl_port_from_entry,
    )

    with jax.ensure_compile_time_eval():
        live = sim._build_nonuniform_grid()
        grid = line_port_layout_grid(sim, live, feature="MSL")
        for entry in sim._msl_ports:
            port = msl_port_from_entry(entry)
            span = msl_cross_section_span(grid, port, require_contiguous_width=True)
            axis = span["prop_axis"]
            width = span["width_axis"]
            end = span["i_feed"] + int(span["sign"]) * (
                entry.n_probe_offset + (entry.n_probes - 1) * entry.n_probe_spacing)
            along = slice(None, end + 2) if span["sign"] > 0 else slice(max(0, end - 1), None)
            lo, hi = span["w_lo"], span["w_hi"]
            bottom, top = span["n_lo"], span["n_hi"]
            if entry.mode == "laplace" and any(ax != axis for ax in traced_line_axes(sim)):
                if entry.eps_r_sub is None:
                    raise TracedStructureRefusal(
                        "MSL with a traced transverse axis needs explicit eps_r_sub.")
                cells = compute_msl_mode_profile(grid, port, float(entry.eps_r_sub))["cell_indices"]
                for cell in cells:
                    lo = min(lo, cell[span["width_idx"]])
                    hi = max(hi, cell[span["width_idx"]])
                    top = max(top, cell[span["normal_idx"]])
            protected = {
                axis: along, width: slice(max(0, lo - 2), hi + 3),
                span["normal_axis"]: slice(max(0, bottom - 1), top + 3),
            }
            admit_line_port_window(sim, live, feature=f"MSL {entry.name!r}", protected=protected)
