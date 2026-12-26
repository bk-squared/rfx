"""Adapt eager port-probe records and drives to the uniform step builder."""
from __future__ import annotations

from rfx.measurement.calculator_drive import calculator_drive

import jax.numpy as jnp

from rfx._internal._grid_metric import field_index
from rfx.core.drives import StepDrives, drive_layout
from .sequence import HookPoint


def make_probe_step(grid, materials, ports, driven, *, use_cpml,
                    cpml_params, cpml_axes, debye, lorentz, pec_edge_masks,
                    curl_boundary, wire=False, drive_materials=None):
    """Keep eager port source arithmetic and probe objects around a uniform step.

    This interface accumulates directly; Simulation.run() and
    Simulation.forward() use compensated accumulation. ``drive_materials``
    carries the poles of a dispersive model: the step divides the source by
    the coefficient of its own E update, poles included.
    """
    drive_materials = materials if drive_materials is None else drive_materials
    from rfx.stepping.vector_pad import refuse_if_forced
    refuse_if_forced("eager port-probe loop")
    from rfx._internal._uniform_specs import _StepContext
    from rfx.stepping.uniform_setup import make_core_step
    from rfx.boundaries.cpml import apply_cpml_h, apply_cpml_e
    from rfx.probes import probes as observers
    from rfx.sources.sources import _wire_port_live_cells
    from rfx.sources.port_drive import stamped_drive, port_drive_waveform

    from rfx.model.pole_stability import refuse_subluminal_cells
    refuse_subluminal_cells(materials, grid, grid.dt)

    port, = (p for idx, p in enumerate(ports) if calculator_drive(idx == driven))
    if wire:
        cells, live, _ = _wire_port_live_cells(grid, port, pec_edge_masks)
        cells = [cell for cell, enabled in zip(cells, live) if enabled]
        counts = [_wire_port_live_cells(grid, p, pec_edge_masks)[2] for p in ports]
    else:
        cells = [field_index(grid, port.position, port.component)]
    layout = drive_layout([(*cell, port.component) for cell in cells], jnp.float32)

    def source_values(t):
        return jnp.stack([port_drive_waveform(
            grid, cell, port.component, port.excitation, None, drive_materials,
            sigma_port=stamped_drive(port, cell)[0],
            unit_field=stamped_drive(port, cell)[1], time=t, dtype=jnp.float32) for cell in cells])

    def before_sources(frame):
        frame.carry = dict(frame.carry)
        update = (observers.update_wire_drive_ref_probe if wire
                  else observers.update_lumped_drive_ref_probe)
        kwargs = {"pec_edge_masks": pec_edge_masks} if wire else {}
        frame.carry["sprobes"] = tuple(update(probe, frame.st, grid, p, grid.dt, **kwargs)
                                       for probe, p in zip(frame.carry["sprobes"], ports))

    def after_sources(frame):
        update = observers.update_wire_sparam_probe if wire else observers.update_sparam_probe
        frame.carry["sprobes"] = tuple(update(
            probe, frame.st, grid, p, grid.dt,
            **({"n_live": counts[i], "pec_edge_masks": pec_edge_masks} if wire else {}))
            for i, (probe, p) in enumerate(zip(frame.carry["sprobes"], ports)))

    def step_end(frame):
        frame.extras["sprobes"] = frame.carry["sprobes"]

    ctx = _StepContext(
        grid=grid, materials=materials, dt=grid.dt, dx=float(grid.cells('x')[0]),
        periodic=(False, False, False), pec_axes="xyz", stencil_order=2,
        use_fast_he=False, use_cpml=use_cpml, use_tfsf=False,
        use_debye=debye is not None, use_lorentz=lorentz is not None,
        use_ntff=False, use_dft_planes=False, use_flux_monitors=False,
        use_waveguide_ports=False, use_pec_faces=True, use_pmc_faces=False,
        use_aniso_inv=False, aniso_inv_eps_smooth=False,
        use_pec_edges=pec_edge_masks is not None, use_pec_occupancy=False,
        use_conformal=False, use_wire_sparams=False, use_lumped_sparams=False,
        use_lumped_rlc=False, use_kerr=False, use_snapshot=False,
        use_monitor=False, use_flux_window=False,
        drives=StepDrives(layout, None), pec_edge_masks=pec_edge_masks,
        pec_faces_frozen=frozenset(f"{a}_{s}" for a in "xyz" for s in ("lo", "hi")),
        cpml_params=cpml_params, cpml_axes=cpml_axes,
        apply_cpml_h=apply_cpml_h, apply_cpml_e=apply_cpml_e,
        debye_coeffs=debye[0] if debye is not None else None,
        lorentz_coeffs=lorentz[0] if lorentz is not None else None,
        curl_boundary=curl_boundary,
    )
    return make_core_step(ctx, hooks={
        HookPoint.BEFORE_SOURCES: (before_sources,),
        HookPoint.AFTER_SOURCES: (after_sources,),
        HookPoint.STEP_END: (step_end,),
    }), source_values


def resolve_extractor_axes(grid, cpml_axes):
    """The eager extractors have only the non-periodic curl operator."""
    if getattr(grid, "dz", None) is not None:
        from rfx.errors import RfxUnsupported
        raise RfxUnsupported(
            "the eager S-parameter loop (extract_s_matrix, extract_s_matrix_wire) "
            "steps a uniform Grid only; it was given a "
            f"{type(grid).__name__}, whose cells it would step with the scalar dx. "
            "Declare the ports on a Simulation, which dispatches a non-uniform mesh "
            "to the graded update.")
    from rfx.boundaries.axes import resolve_cpml_axes
    if getattr(grid, "periodic_axes", ""):
        raise NotImplementedError("the S-parameter extractors do not wrap periodic axes")
    return resolve_cpml_axes(grid, cpml_axes)


def run_probe_loop(grid, materials, ports, driven, *, n_steps, dt, state, sprobes,
                   cpml_state, debye_state, lorentz_state, use_cpml,
                   cpml_params, cpml_axes, debye, lorentz, pec_edge_masks,
                   curl_boundary, wire=False, drive_materials=None):
    """Build and run the legacy eager loop, preserving its source schedule.

    This interface accumulates directly; Simulation.run() and
    Simulation.forward() use compensated accumulation.
    """
    core, source_values = make_probe_step(
        grid, materials, ports, driven, use_cpml=use_cpml,
        cpml_params=cpml_params, cpml_axes=cpml_axes,
        debye=debye, lorentz=lorentz, pec_edge_masks=pec_edge_masks,
        curl_boundary=curl_boundary, wire=wire, drive_materials=drive_materials)
    carry = {"fdtd": state, "sprobes": tuple(sprobes)}
    if use_cpml:
        carry["cpml"] = cpml_state
    if debye is not None:
        carry["debye"] = debye_state
    if lorentz is not None:
        carry["lorentz"] = lorentz_state
    for step in range(n_steps):
        carry, _, extras = core(carry, jnp.int32(step), source_values(step * dt), jnp.zeros(0))
        sprobes = extras["sprobes"]
        carry["sprobes"] = sprobes
    return carry, sprobes
