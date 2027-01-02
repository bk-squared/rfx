"""Isolated port drives with the main solve's numerical options, on both meshes."""

from copy import copy
from dataclasses import replace

import jax.numpy as jnp

from rfx.sources.port_drive import isolated_port
from rfx.measurement.record_readers import realized_port_metadata
from rfx.model.conductors import prepare_solve
from rfx.sparams._record_selection import SReadPorts, s_read_records


def graded_drives(sim):
    """Yield isolated declarations in the wire-first order of the port records."""
    ids = sorted((i for i, p in enumerate(sim._ports) if p.is_port),
                 key=lambda i: sim._ports[i].extent is None)
    for column, selected in enumerate(ids):
        drive = copy(sim)
        drive._ports = list(sim._ports)
        for index in ids:
            drive._ports[index] = isolated_port(sim._ports[index], index == selected, sim._freq_max)
        yield column, selected, drive


def drive_evidence(drive, record):
    """Keep only the channels used by this column for the concrete tail check."""
    records = s_read_records(record)
    pairs = [(kind, meta) for kind in ("wire", "lumped")
             for meta, _ in getattr(record, f"{kind}_port_sparams") or ()]
    metadata = realized_port_metadata(records, pairs)
    end = drive._settling_source_end(record, records=drive._ports)
    return records, metadata, end, record.settling_echo_bound


def _alone_column(sim):
    return next(axis for axis, selected, _ in graded_drives(sim) if sim._ports[selected].excite)


def _uniform_columns(sim, call):
    """The record of a single declared drive is that port's column; each other port gets a solve of its own."""
    options = call.keywords
    inputs, = options["_setup_inputs"]
    assembled = replace(options["conductors"], _prepared_owner=None)
    alone = sum(p.is_port and p.excite for p in sim._ports) == 1
    planes: list | None = [[] for p in sim._ports if p.is_port] if any(p.reference_plane_cells for p in sim._ports) else None
    sections: dict = {}
    main = call(_matrix_main=not alone, _every_port_drives=True,
                **({"_plane_records": planes[_alone_column(sim)], "_plane_sections": sections} if alone and planes else {}))
    records = []
    for axis, selected, drive in graded_drives(sim):
        if alone and sim._ports[selected].excite:
            records.append((axis, sim, main))
            continue
        index = sum(not p.is_soft_source for p in sim._ports[:selected])
        records.append((axis, drive, call(
            _setup_inputs=[inputs], conductors=replace(assembled), _sparam_drive_idx=index,
            **({"_plane_records": planes[axis], "_plane_sections": sections} if planes else {}))))
    return main, records, planes and [found for found, in planes], sections


def _with_matrix(sim, main, columns, drives, extractor):
    from rfx.model.wall_loss import band_centre_diagnostics
    from rfx.sparams.passivity_warning import warn_if_singular_value_exceeds_one

    matrix = jnp.stack(columns, axis=1)
    warn_if_singular_value_exceeds_one(matrix, main.freqs, extractor=extractor)
    return main._replace(
        s_params=matrix, sparam_read_ids=SReadPorts(drives=tuple(drives)),
        diagnostics=tuple(main.diagnostics) + band_centre_diagnostics(sim, main.freqs, matrix))


def solve_forward(sim, call, *, lane):
    from rfx.runners._admission import port_matrix

    distributed = lane == "fwd_distributed_nu"
    options = call.keywords
    bins = options["s_param_freqs" if distributed else "port_s11_freqs"]
    if bins is None or not port_matrix(sim):
        return call()
    if lane == "fwd_uniform":
        main, records, planes, sections = _uniform_columns(sim, call)
        columns = [record.s_params[:, axis] for axis, _, record in records]
        evidence = [drive_evidence(drive, record) for _, drive, record in records]
        if planes:
            from rfx.probes.refplane import plane_s_from_records
            from rfx.measurement.wire_line import solve_wire_lines
            matrix = plane_s_from_records(planes, bins, main.dt, float(main.grid.cells("x")[0]),
                                          solve_wire_lines(sections, bins))
            columns = [matrix[:, axis] for axis in range(len(records))]
            evidence = [(record.sparam_time_records, None, end, echo)
                        for (_, _, record), (_, _, end, echo) in zip(records, evidence, strict=True)]
        return _with_matrix(sim, main, columns, evidence, "forward(uniform)")

    main = call(_matrix_main=True)
    columns = []
    drives = []
    for axis, _, drive in graded_drives(sim):
        assembly = prepare_solve(
            drive, distributed=distributed, realization_options=(
                options["subpixel_smoothing"], bool(drive._boundary_spec.conformal_faces())))
        if distributed:
            record = drive._forward_distributed_nonuniform_from_materials(
                **dict(options, assembly=assembly), _drive_scan=True)
        else:
            record = drive._forward_nonuniform_from_materials(
                **dict(options, conductors=assembly.take()), _drive_scan=True)
        columns.append(record.s_params[:, axis])
        drives.append(drive_evidence(drive, record))

    return _with_matrix(sim, main, columns, drives, "forward(graded)")
