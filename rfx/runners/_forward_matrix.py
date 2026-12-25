"""Graded isolated port drives with the main solve's numerical options."""

from copy import copy
from dataclasses import replace

import jax.numpy as jnp

from rfx.measurement.calculator_drive import calculator_drive
from rfx.measurement.record_readers import realized_port_metadata
from rfx.model.conductors import prepare_solve
from rfx.sparams._record_selection import SReadPorts, s_read_records


def graded_drives(sim):
    """Yield isolated declarations in the wire-first order of the graded reader."""
    from rfx.sources.sources import GaussianPulse

    ids = sorted((i for i, p in enumerate(sim._ports) if p.is_port),
                 key=lambda i: sim._ports[i].extent is None)
    for column, selected in enumerate(ids):
        drive = copy(sim)
        drive._ports = list(sim._ports)
        for index in ids:
            port = sim._ports[index]
            pulse = port.waveform
            if index == selected and pulse is None:
                pulse = GaussianPulse(f0=sim._freq_max / 2, bandwidth=0.8)
            drive._ports[index] = replace(
                port, excite=calculator_drive(index == selected), waveform=pulse)
        yield column, selected, drive


def drive_evidence(drive, record):
    """Keep only the channels used by this column for the concrete tail check."""
    records = s_read_records(record)
    pairs = [(kind, meta) for kind in ("wire", "lumped")
             for meta, _ in getattr(record, f"{kind}_port_sparams") or ()]
    metadata = realized_port_metadata(records, pairs)
    end = drive._settling_source_end(record, records=drive._ports)
    return records, metadata, end, record.settling_echo_bound


def solve_forward(sim, call, *, lane):
    from rfx.model.wall_loss import band_centre_diagnostics
    from rfx.runners._admission import graded_port_matrix
    from rfx.sparams.passivity_warning import warn_if_singular_value_exceeds_one

    distributed = lane == "fwd_distributed_nu"
    options = call.keywords
    bins = options["s_param_freqs" if distributed else "port_s11_freqs"]
    if bins is None or not graded_port_matrix(sim):
        return call()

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

    matrix = jnp.stack(columns, axis=1)
    warn_if_singular_value_exceeds_one(matrix, main.freqs, extractor="forward(graded)")
    return main._replace(
        s_params=matrix, sparam_read_ids=SReadPorts(drives=tuple(drives)),
        diagnostics=tuple(main.diagnostics) + band_centre_diagnostics(sim, main.freqs, matrix))
