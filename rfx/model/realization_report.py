"""Build requested diagnostic arrays from current declarations, never a snapshot."""

from dataclasses import replace


def rebuild_view(sim, solved, smoothing, conformal=None):
    import copy
    from rfx._declarations import release_inspection
    from rfx.model.conductors import PreparedSolve, preview_port_stages
    from rfx.model.realization_table import finish_table
    from rfx.realized_geometry import record_from_conductors

    reader = copy.copy(sim)
    release_inspection(reader)
    root = PreparedSolve(reader, realization_options=(smoothing, conformal), report_only=True).take()
    if solved.lane == "run_subgridded":
        from rfx.runners.subgridded import _run_subgridded_once
        root.grid._prepared_conductors = root
        root = _run_subgridded_once(reader, root.grid, root.materials,
            root.pec_cells, 0, _warn_experimental=False, _prepare_only=True)
    else:
        root = preview_port_stages(reader, root)
        root = preview_coax_port(reader, root, solved.lane)
    _integrals(reader, root, solved.realization_table, smoothing, conformal)
    rebuilt = finish_table(reader, root, lane=solved.lane)
    table = solved.realization_table
    if rebuilt.realization_table.rows != table.rows:
        raise ValueError(
            "Realization rows differ from the solved table; current declarations "
            "or reporter preparation cannot reproduce this solve. Run again "
            "with the current declarations before requesting diagnostic arrays.")
    if root.kernel_context is not None:
        reader._geometry, reader._thin_conductors = [], []
    record = record_from_conductors(reader, root, lane=solved.lane, compact=False)
    record = replace(record, realization_table=table, dt=solved.dt)
    object.__setattr__(root, "realization_table", table)
    object.__setattr__(record, "_conductors", getattr(solved, "_conductors")
                       if solved.conductors is not None
                       and not getattr(solved.conductors, "_dense_released", False) else root)
    object.__setattr__(record, "_report_grid", root.grid)
    return record


def smoothed_rows(sim, mode):
    """The size rows of the dielectrics as a run with this ``subpixel_smoothing`` solves them, by label.

    Each comes with the bodies judged together with it. The run's own averages are formed on a fresh assembly, and a
    smoothing mode that the run refuses for this model is refused here too.
    """
    import copy
    from types import SimpleNamespace
    from rfx._declarations import release_inspection
    from rfx.geometry.composite import entry_labels
    from rfx.model.conductors import PreparedSolve, preview_port_stages
    from rfx.model.realization_withheld import AVERAGED
    from rfx.model.realization_integrals import quantities, read_rows
    from rfx.runners._smoothing_admission import refuse_forward_smoothing

    refuse_forward_smoothing(sim, subpixel_smoothing=mode, eps_override=None, pec_occupancy=None, design_occupancy=None)
    code = {True: 1, "full_tensor": 2, "kottke_pec": 3}[mode]
    reader = copy.copy(sim)
    release_inspection(reader)
    root = PreparedSolve(reader, realization_options=(code, False), report_only=True).take()
    root = preview_port_stages(reader, root)
    _integrals(reader, root, SimpleNamespace(rows=()), code, conformal=False)
    labels = entry_labels(reader)
    groups = quantities(root.grid).get("groups", {})
    return {row.label: (row, tuple(labels[k] for k in groups.get(labels.index(row.label), ()) if labels[k] != row.label))
            for row in read_rows(root.realization_table.rows, root.grid, reader)
            if row.family == "material" and row.model == AVERAGED}


def with_smoothed_rows(rows, solved):
    """The size rows with those of the averaged dielectrics in the place of the whole-cell ones."""
    return tuple(solved[row.label][0] if row.label in solved else row for row in rows)


def use_smoothed_rows(sim, table, mode):
    """Put the sizes of the averaged dielectrics into a table."""
    object.__setattr__(table, "rows", with_smoothed_rows(table.rows, smoothed_rows(sim, mode)))


def _integrals(sim, root, table, smoothing, conformal=None):
    """Use the solver's producers for optional fill and open-area quantities."""
    if conformal is None:
        conformal = any(row.open_area_m2 is not None for row in table.rows)
    if not smoothing and not conformal:
        return
    mode = {0: False, 1: True, 2: "full_tensor", 3: "kottke_pec"}[smoothing]
    if root.lane == "nonuniform":
        from rfx.geometry._smoothing_refusal import refuse_unsmoothable_dielectrics
        from rfx.geometry.smoothing import smoothed_shape_pairs
        from rfx.model.realization_integrals import begin
        from rfx.model.tensor_operands import smoothed_eps
        pairs, _ = smoothed_shape_pairs(sim, root.grid)
        if smoothing:
            refuse_unsmoothable_dielectrics(pairs, sim, root.grid)
        begin(sim, root.grid, shapes=pairs, smoothing=mode)
        smoothed_eps(sim, root.grid, root.materials, pairs, mode, sigma_given=not mode)
    else:
        from rfx.model.tensor_operands import form_tensor_operands
        shapes = root.assembly[4]
        form_tensor_operands(sim, root.grid, root.materials,
            subpixel_smoothing=mode, conformal=conformal,
            conformal_min_weight=.1, pec_shapes=shapes)


def preview_coax_port(sim, root, lane):
    """Assemble diagnostic ports without publishing calculator caches."""
    if sim._coaxial_ports and lane in ('run_uniform', 'fwd_uniform', 'run_nonuniform', 'fwd_nonuniform', 'nonuniform'):
        import copy
        from rfx.model.coax_port import assemble_coax_port
        from rfx.sources.port_drive import PortSourceQueue
        reader = copy.copy(sim)
        _, root, _ = assemble_coax_port(reader, root.grid, root.materials,
            root, PortSourceQueue(), [], n_steps=1)
    return root
