"""Graded Yee kernels and observations attached to the physical sequence.

The step is one pass over STEP_SEQUENCE. A kernel is the graded lane's own
arithmetic for one physical stage and may be absent. A hook point is a fixed
time in the step at which measurements or an adjoint attach, and where no
lane arithmetic runs. The frame carries the arrays of this step only.
Conductors, including the model's published occupancy weight, act on the
updated E before sheets, lumped elements and sources. A source's occupancy
weight is already in its stored drive table, so the loop only adds it.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from rfx.measurement.port_registration import GRADED_PORT_SPECTRA
from rfx.measurement.plane_records import update_plane_records

import jax
import jax.numpy as jnp
import numpy as np

from rfx.boundaries.pec import apply_edge_keep, apply_pec_edges, apply_pec_faces
from rfx.core.drives import inject_drives
from rfx.core.yee import CurlBoundary, curl_h
from rfx.materials.debye import close_debye_polarization
from rfx.stepping.metric import graded_spacing
from rfx.stepping.yee import update_e_nu, update_h_nu
from .sequence import HookPoint, Kernel, compose

if TYPE_CHECKING:
    from rfx.boundaries.cpml import CPMLAxisParams
    from rfx.current_moments import CurrentMomentMonitor
    from rfx.farfield import NTFFBox
    from rfx.model.graded_grid import NonUniformGrid
    from rfx.sources.tfsf import TFSFConfig


@dataclass(frozen=True)
class GradedStepContext:
    """Static step inputs; lattice-sized operands remain in invariants."""

    use_lumped_rlc: bool
    rlc_metas: tuple
    use_current_moments: bool
    _slab_e_snapshot: Callable | None
    current_moments: CurrentMomentMonitor | None
    dt: float | jax.Array
    inv_dy_h: jax.Array
    inv_dz_h: jax.Array
    grid: NonUniformGrid
    use_tfsf: bool
    tfsf_cfg: TFSFConfig | None
    use_waveguide_ports: bool
    waveguide_meta: tuple
    waveguide_port_metrics: tuple
    use_cpml: bool
    apply_cpml_h: Callable
    cpml_params: CPMLAxisParams | None
    cpml_grid: NonUniformGrid | None
    cpml_axes_eff: str | None
    use_pmc_faces: bool
    _pmc_faces_frozen: frozenset[str]
    use_sheet_impedance: bool
    use_design_box: bool
    use_debye: bool
    use_lorentz: bool
    inv_dy: jax.Array
    inv_dz: jax.Array
    curl_boundary: CurlBoundary
    apply_cpml_e: Callable
    _pec_faces_frozen: frozenset[str]
    use_pec_edges: bool
    use_pec_occupancy: bool
    use_wire_ports: bool
    wp_meta: list
    sp_freqs: jax.Array | None
    use_dft_planes: bool
    dft_meta: tuple
    use_flux_monitors: bool
    flux_meta: tuple
    use_ntff: bool
    ntff_box: NTFFBox | None
    _accumulate_cm: Callable | None
    emit_time_series: bool
    x_face_frame: Mapping[str, tuple[int, int]] | None = None
    port_record_specs: tuple | None = None
    port_acc_indices: tuple = ()
    cpml_spacings: tuple | None = None
    wall_loss_faces: frozenset = frozenset()
    slab_rlc: tuple | None = None
    _record_port_s: bool = True
    rlc_columns: tuple | None = None


@dataclass
class GradedFrame:
    """One step's transient fields, input carry, and observer outputs."""

    carry: dict[str, Any]
    xs: tuple
    invariants: dict[str, Any]
    materials: Any = None
    pec_edge_masks: Any = None
    _cpml_inv_eps_r: Any = None
    debye_coeffs: Any = None
    lorentz_coeffs: Any = None
    aniso_eps: Any = None
    sheet_impedance: Any = None
    sheet_coeffs: Any = None
    design_box_coeffs: Any = None
    loop_coefficients: Any = None
    step_idx: Any = None
    src_vals: Any = None
    st: Any = None
    rlc_e_prev: Any = None
    e_prev_slab: Any = None
    tfsf_h_state: Any = None
    cpml_new: Any = None
    e_prev_sheet: Any = None
    e_added: Any = None
    st_prev_design: Any = None
    lorentz_new: Any = None
    new_rlc_states: Any = None
    new_waveguide_port_accs: Any = None
    new_wire_sp: Any = None
    new_wire_comp: Any = None
    port_samples: Any = None
    port_refs: Any = None
    new_port_refs: Any = None
    new_dft_planes: Any = None
    new_flux_monitors: Any = None
    plane_samples: Any = None
    new_ntff: Any = None
    new_cm: Any = None
    tfsf_new: Any = None
    probe_out: Any = None


def make_graded_step(
    ctx: GradedStepContext,
    *,
    magnetic_count: int = 0,
    hooks: Mapping[HookPoint, tuple[Callable[[GradedFrame], None], ...]] | None = None,
) -> Callable:
    """Bind graded kernels and measurements, then user hooks at each point."""
    from rfx.stepping.graded_setup import _update_e_nu_dispersive
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    high_wall = getattr(ctx.grid, "high_wall", unpadded_high_walls(ctx.grid))
    dy_cells, dz_cells = ctx.grid.dy_arr, ctx.grid.dz
    from rfx.measurement.projector import port_table, project, port_owners
    port_specs = ctx.port_record_specs if ctx.port_record_specs is not None else tuple(
        (m[3], m[13], 'wire', m[:3], i) for i, m in enumerate(ctx.wp_meta))
    acc_indices = ctx.port_acc_indices if ctx.port_record_specs is not None else tuple(range(len(ctx.wp_meta)))
    from rfx.measurement.port_sampler import (
        pre_injection_samples, _ref_dft_update_compensated,
        _wire_dft_update_compensated, stack_samples)
    port_tables = {}

    def graded_port_table(frame: GradedFrame):
        table = frame.invariants.get('port_table')
        dtype = frame.st.ex.dtype
        if table is None and dtype not in port_tables:
            with jax.ensure_compile_time_eval():
                port_tables[dtype] = port_table(ctx.grid, port_specs, nu=True,
                                                boundary=ctx.curl_boundary, dtype=dtype)
        return port_tables[dtype] if table is None else table

    def graded_port_samples(frame: GradedFrame):
        """Sample lumped and wire V/I after injection, then append the earlier V_ref.

        measurement.ports.lumped_wire_owner sets the signed transverse H
        weights for current. Only a wire also records V_port before V_ref.
        """
        port_values = project(frame.st, graded_port_table(frame))
        return stack_samples(port_values, port_specs, frame.port_refs)

    def before_sources(frame: GradedFrame):
        frame.port_refs = pre_injection_samples(frame.st, port_specs, None, table=graded_port_table(frame))
        frame.new_port_refs = [_ref_dft_update_compensated(
            accs[4], frame.carry['_graded_sparam_comp'][p][4], frame.port_refs[acc_indices[p]], frame.step_idx, ctx.sp_freqs, ctx.dt)
            for p, accs in enumerate(frame.carry.get(GRADED_PORT_SPECTRA, ()))]

    def prepare(frame: GradedFrame):
        frame.materials = frame.invariants.get("step_materials", frame.invariants["materials"])
        frame.loop_coefficients = frame.invariants.get("loop_coefficients")
        frame.pec_edge_masks = frame.invariants["pec_edge_masks"]
        frame._cpml_inv_eps_r = frame.invariants["cpml_inv_eps_r"]
        frame.debye_coeffs = frame.invariants["debye_coeffs"]
        frame.lorentz_coeffs = frame.invariants["lorentz_coeffs"]
        frame.aniso_eps = frame.invariants["aniso_eps"]
        frame.sheet_impedance = frame.invariants["sheet_impedance"]
        frame.sheet_coeffs = frame.invariants["sheet_coeffs"]
        frame.design_box_coeffs = frame.invariants["design_box_coeffs"]
        frame.step_idx, frame.src_vals = frame.xs
        frame.st = frame.carry["fdtd"]
        frame.rlc_e_prev = (
            tuple(getattr(frame.st, m.component)[m.i, m.j, m.k] for m in ctx.rlc_metas)
            if ctx.use_lumped_rlc and ctx.slab_rlc is None else ())
        if ctx.use_lumped_rlc and ctx.slab_rlc is not None:
            from rfx.stepping.slab_lumped import read
            frame.rlc_e_prev = read(frame.st, ctx.rlc_metas, *ctx.slab_rlc)

        if ctx.use_current_moments:
            frame.e_prev_slab = ctx._slab_e_snapshot(frame.st, ctx.current_moments)

    def spacing(frame: GradedFrame):
        return graded_spacing((frame.invariants["inv_dx"], ctx.inv_dy, ctx.inv_dz),
                              (frame.invariants["inv_dx_h"], ctx.inv_dy_h, ctx.inv_dz_h))

    def slab_ends(frame: GradedFrame):
        """This slab's physical x rows and the domain ends it holds, for the curls and walls at x."""
        return dict(frame=ctx.x_face_frame, owned=frame.invariants.get("owns_x"))

    def h_update(frame: GradedFrame):
        frame.st = update_h_nu(frame.st, frame.materials, ctx.dt, *spacing(frame).h,
                         cell_sizes=(frame.invariants["dx_arr"], dy_cells, dz_cells),
                         high_wall=high_wall, periodic=ctx.curl_boundary.periodic)

    def h_boundary(frame: GradedFrame):
        frame.tfsf_h_state = None
        if ctx.use_tfsf:
            from rfx.stepping.tfsf import apply_tfsf_h
            frame.st = apply_tfsf_h(frame.st, ctx.tfsf_cfg, frame.carry["tfsf"], ctx.grid.dx, ctx.dt)
        if ctx.use_waveguide_ports:
            from rfx.stepping.waveguide_source import apply_waveguide_port_h as _apply_wg_h_nu
            for cfg_meta, _m in zip(ctx.waveguide_meta,
                                    ctx.waveguide_port_metrics):
                frame.st = _apply_wg_h_nu(frame.st, cfg_meta, frame.step_idx, ctx.dt, _m[0])
        if ctx.use_cpml and 'cpml_x' in frame.invariants:
            from rfx.stepping.slab_cpml import apply
            frame.st, frame.cpml_new = apply(ctx.apply_cpml_h, ctx, frame.invariants,
                frame.st, frame.carry['cpml'], materials=frame.materials)
        elif ctx.use_cpml:
            frame.st, frame.cpml_new = ctx.apply_cpml_h(frame.st, ctx.cpml_params, frame.carry["cpml"],
                                         ctx.cpml_grid, ctx.cpml_axes_eff,
                                         materials=frame.materials)
        else:
            frame.cpml_new = None
        if ctx.use_tfsf:
            from rfx.sources.tfsf import update_tfsf_1d_h
            frame.tfsf_h_state = update_tfsf_1d_h(ctx.tfsf_cfg, frame.carry["tfsf"], ctx.grid.dx, ctx.dt)

    def magnetic_drives(frame: GradedFrame):
        frame.st = inject_drives(frame.st, frame.invariants["mag_drives"],
                                 frame.src_vals[-magnetic_count:])

    def e_update(frame: GradedFrame):
        frame.e_prev_sheet = (frame.st.ex, frame.st.ey, frame.st.ez) if ctx.use_sheet_impedance else None
        frame.st_prev_design = frame.st if ctx.use_design_box else None

        frame.lorentz_new = None
        if ctx.use_debye or ctx.use_lorentz:
            frame.st, _, frame.lorentz_new = _update_e_nu_dispersive(
                frame.st, frame.materials, ctx.dt, *spacing(frame).e,
                debye=(frame.debye_coeffs, frame.carry["debye"]) if ctx.use_debye else None,
                lorentz=(frame.lorentz_coeffs, frame.carry["lorentz"]) if ctx.use_lorentz else None,
                boundary=ctx.curl_boundary, **slab_ends(frame),
            )
        elif frame.aniso_eps is not None:
            from rfx.stepping.yee import update_e_nu_aniso
            _eex, _eey, _eez = frame.aniso_eps
            frame.st = update_e_nu_aniso(
                frame.st, frame.materials, _eex, _eey, _eez, ctx.dt,
                *spacing(frame).e, boundary=ctx.curl_boundary,
                high_wall=high_wall,
            )
        else:
            frame.st = update_e_nu(frame.st, frame.materials, ctx.dt, *spacing(frame).e,
                             boundary=ctx.curl_boundary, high_wall=high_wall, coeffs=frame.loop_coefficients, **slab_ends(frame))

        if ctx.use_design_box:
            from rfx.stepping.yee import _update_e_box_small_loss
            frame.st = _update_e_box_small_loss(
                frame.st, frame.st_prev_design, frame.design_box_coeffs.bounds,
                frame.design_box_coeffs.a, frame.design_box_coeffs.cb, spacing(frame).e,
                boundary=ctx.curl_boundary,
            )

    def e_boundary(frame: GradedFrame):
        updated = frame.st
        if ctx.use_tfsf:
            from rfx.stepping.tfsf import apply_tfsf_e
            frame.st = apply_tfsf_e(frame.st, ctx.tfsf_cfg, frame.tfsf_h_state, ctx.grid.dx, ctx.dt)
        if ctx.use_waveguide_ports:
            from rfx.stepping.waveguide_source import apply_waveguide_port_e as _apply_wg_e_nu
            for cfg_meta, _m in zip(ctx.waveguide_meta,
                                    ctx.waveguide_port_metrics):
                frame.st = _apply_wg_e_nu(frame.st, cfg_meta, frame.step_idx, ctx.dt, _m[1])
        if ctx.use_cpml and 'cpml_x' in frame.invariants:
            from rfx.stepping.slab_cpml import apply
            from rfx.boundaries.cpml import apply_cpml_e
            from rfx.boundaries.electric_coefficient import loss_terms, dispersive_curl, in_loop_loss
            means = (frame.materials.components.eps_update,
                     frame.materials.components.sigma_update)
            if frame._cpml_inv_eps_r is not None:
                loss = in_loop_loss(frame.invariants['e_loss'], ctx.dt)
                inverse = frame._cpml_inv_eps_r
            else:
                loss = loss_terms(means, ctx.dt) if means[0] else None
                inverse = tuple(1 / e for e in means[0]) or None
            frame.st, frame.cpml_new = apply(apply_cpml_e, ctx, frame.invariants,
                frame.st, frame.cpml_new, materials=frame.materials,
                e_loss=loss, inv_eps_r_update=inverse,
                boundary=ctx.curl_boundary,
                e_curl_coeff=dispersive_curl(frame.debye_coeffs, frame.lorentz_coeffs, ctx.dt))
        elif ctx.use_cpml:
            before, loss = frame.loop_coefficients, frame.invariants["e_loss"]
            operands = (dict(materials=frame.materials, e_loss=loss, e_curl_coeff=frame.invariants.get("cpml_face_curl"))
                        if before is None else dict(materials=frame.materials, e_loss=None, e_curl_coeff=before[1]))
            frame.st, frame.cpml_new = ctx.apply_cpml_e(frame.st, ctx.cpml_params, frame.cpml_new,
                                         ctx.cpml_grid, ctx.cpml_axes_eff, **operands,
                                         inv_eps_r_update=frame._cpml_inv_eps_r,
                                         boundary=ctx.curl_boundary, debye=frame.debye_coeffs, lorentz=frame.lorentz_coeffs)
        if ctx.use_sheet_impedance:
            from rfx.stepping.conductors import added_e, sheet_takes_added
            if sheet_takes_added(frame.sheet_coeffs):
                frame.e_added = added_e(updated, frame.st)

    def pec(frame: GradedFrame):
        """Enforce realized conductor edges and occupancy before sheets."""
        if ctx.use_pec_edges:
            frame.st = apply_pec_edges(frame.st, frame.pec_edge_masks)
        if ctx.use_pec_occupancy:
            frame.st = apply_edge_keep(frame.st, frame.materials.edge_keep)

    def constitutive(frame: GradedFrame):
        """Apply sheets, then domain faces."""
        if ctx.use_sheet_impedance:
            frame.st = apply_pec_faces(frame.st, ctx.wall_loss_faces)
            from rfx.stepping.conductors import (
                apply_sheet_impedance_e as _apply_sheet_e)
            _scd = jnp.promote_types(frame.st.ex.dtype, jnp.float32)
            _curls = curl_h(
                frame.st.hx.astype(_scd), frame.st.hy.astype(_scd), frame.st.hz.astype(_scd),
                spacing(frame).e, boundary=ctx.curl_boundary, **slab_ends(frame))
            frame.st = _apply_sheet_e(frame.st, frame.e_prev_sheet, _curls,
                                frame.sheet_impedance, frame.sheet_coeffs, frame.e_added)

        frame.st = apply_pec_faces(frame.st, ctx._pec_faces_frozen,
                                   normal_ghost_faces=ctx.wall_loss_faces, **slab_ends(frame))

    def sources(frame: GradedFrame):
        """Inject the electric drives, then solve the lumped elements with the field that includes them."""
        frame.st = inject_drives(frame.st, frame.invariants["drives"], frame.src_vals)
        frame.new_rlc_states = None
        if ctx.use_lumped_rlc:
            from rfx.stepping.lumped import update_rlc_elements
            from rfx.stepping.slab_lumped import update
            solve = update_rlc_elements if ctx.slab_rlc is None else update
            frame.st, frame.new_rlc_states = solve(
                frame.st, frame.carry["rlc_states"], ctx.rlc_metas, frame.rlc_e_prev,
                *((ctx.rlc_columns,) if ctx.slab_rlc is None else ctx.slab_rlc))

    def after_sources(frame: GradedFrame):
        frame.new_waveguide_port_accs = None
        if ctx.use_waveguide_ports:
            from rfx.measurement.modal import write_waveguide_record
            waveguide_values = project(frame.st, frame.invariants['waveguide_table'])
            frame.new_waveguide_port_accs = []
            for port, (accs, cfg_meta, _m) in enumerate(zip(
                frame.carry["waveguide_port_accs"], ctx.waveguide_meta,
                ctx.waveguide_port_metrics,
            )):
                cfg = cfg_meta._replace(
                    v_probe_t=accs[0],
                    v_ref_t=accs[1],
                    i_probe_t=accs[2],
                    i_ref_t=accs[3],
                    v_inc_t=accs[4],
                    n_steps_recorded=accs[5],
                )
                cfg_updated = write_waveguide_record(cfg, waveguide_values[4*port:4*port+4], frame.st.step, ctx.dt)
                frame.new_waveguide_port_accs.append((
                    cfg_updated.v_probe_t,
                    cfg_updated.v_ref_t,
                    cfg_updated.i_probe_t,
                    cfg_updated.i_ref_t,
                    cfg_updated.v_inc_t,
                    cfg_updated.n_steps_recorded,
                ))

        frame.new_wire_sp = None
        if port_specs:
            frame.new_wire_sp, frame.new_wire_comp = [], []
            frame.port_samples = graded_port_samples(frame)
            graded_port_spectra = frame.carry.get(GRADED_PORT_SPECTRA, ())
            for p, accs in enumerate(graded_port_spectra):
                port_index = acc_indices[p]
                kind = port_specs[port_index][2]
                sample = frame.port_samples[port_index]
                v, i_val = sample[:2]
                v_port = sample[2] if kind == 'wire' else v
                v_ref, ref_comp, phase = frame.new_port_refs[p]
                totals, comps = _wire_dft_update_compensated(
                    accs, frame.carry['_graded_sparam_comp'][p], (v, i_val, v_port),
                    frame.step_idx, ctx.sp_freqs, ctx.dt, phase)
                frame.new_wire_sp.append((*totals, v_ref))
                frame.new_wire_comp.append((*comps, ref_comp))

        from rfx.measurement.accumulators import planes, flux
        frame.new_dft_planes = frame.new_flux_monitors = None
        if ctx.use_dft_planes:
            frame.new_dft_planes, frame.plane_samples = planes(
                frame.st, frame.carry["dft_planes"], ctx.dft_meta, ctx.dt, frame.step_idx)
        if ctx.use_flux_monitors:
            frame.new_flux_monitors = flux(frame.st, frame.carry["flux_monitors"], ctx.flux_meta, ctx.dt, frame.step_idx)

        frame.new_ntff = None
        if ctx.use_ntff:
            from rfx.farfield import accumulate_ntff
            frame.new_ntff = accumulate_ntff(frame.carry["ntff"], frame.st, ctx.ntff_box, ctx.dt, frame.step_idx)

        frame.new_cm = None
        if ctx.use_current_moments:
            frame.new_cm = ctx._accumulate_cm(
                frame.carry["current_moments"], frame.st, frame.e_prev_slab, ctx.current_moments,
                ctx.dt, frame.step_idx)

        frame.tfsf_new = None
        if ctx.use_tfsf:
            from rfx.sources.tfsf import update_tfsf_1d_e
            t_tfsf = frame.step_idx.astype(jnp.float32) * ctx.dt
            frame.tfsf_new = update_tfsf_1d_e(ctx.tfsf_cfg, frame.tfsf_h_state, ctx.grid.dx, ctx.dt, t_tfsf)

        if ctx.emit_time_series and frame.invariants["probe_table"].n_channels:
            frame.probe_out = project(frame.st, frame.invariants["probe_table"])
        else:
            frame.probe_out = jnp.zeros(0)

    def finish(frame: GradedFrame):
        new_carry = {"fdtd": frame.st}
        if "coax_table" in frame.invariants:
            from rfx.measurement.coax_port import update_coax
            new_carry.update(update_coax(frame.carry, frame.st, frame.step_idx, ctx.dt,
                frame.invariants["coax_table"], frame.invariants["coax_freqs"]))
        if "dft_time_records" in frame.carry:
            new_carry["dft_time_records"] = update_plane_records(
                frame.carry["dft_time_records"], frame.plane_samples, frame.step_idx)
        if "sparam_time_records" in frame.carry:
            assert len(frame.carry["sparam_time_records"]) == len(frame.port_samples)
            new_carry["sparam_time_records"] = tuple(
                record.at[frame.step_idx].set(sample)
                for record, sample in zip(frame.carry["sparam_time_records"], frame.port_samples))
        if ctx.use_cpml:
            new_carry["cpml"] = frame.cpml_new
        if ctx.use_debye:
            from rfx.stepping.graded_setup import _polarization_relax
            coeffs = frame.debye_coeffs if ctx.use_lorentz else frame.debye_coeffs._replace(
                relax=_polarization_relax(frame.debye_coeffs, frame.carry["debye"].px))
            new_carry["debye"] = close_debye_polarization(
                coeffs, frame.carry["debye"], frame.carry["fdtd"], frame.st)
        if ctx.use_lorentz and frame.lorentz_new is not None:
            new_carry["lorentz"] = frame.lorentz_new
        if ctx.use_wire_ports and frame.new_wire_sp is not None:
            new_carry[GRADED_PORT_SPECTRA] = tuple(frame.new_wire_sp)
            new_carry["_graded_sparam_comp"] = tuple(frame.new_wire_comp)
        if ctx.use_dft_planes and frame.new_dft_planes is not None:
            new_carry["dft_planes"] = tuple(frame.new_dft_planes)
        if ctx.use_flux_monitors and frame.new_flux_monitors is not None:
            new_carry["flux_monitors"] = tuple(frame.new_flux_monitors)
        if ctx.use_lumped_rlc and frame.new_rlc_states is not None:
            new_carry["rlc_states"] = tuple(frame.new_rlc_states)
        if ctx.use_ntff and frame.new_ntff is not None:
            new_carry["ntff"] = frame.new_ntff
        if ctx.use_current_moments and frame.new_cm is not None:
            new_carry["current_moments"] = frame.new_cm
        if ctx.use_waveguide_ports and frame.new_waveguide_port_accs is not None:
            new_carry["waveguide_port_accs"] = tuple(frame.new_waveguide_port_accs)
        if ctx.use_tfsf and frame.tfsf_new is not None:
            new_carry["tfsf"] = frame.tfsf_new
        return new_carry, frame.probe_out

    attachments: dict[HookPoint, tuple] = {point: () for point in HookPoint}
    attachments[HookPoint.AFTER_H] = (magnetic_drives,) if magnetic_count else ()
    attachments[HookPoint.BEFORE_SOURCES] = (before_sources,) if port_specs else ()
    slab = ctx.x_face_frame is not None
    attachments[HookPoint.AFTER_SOURCES] = () if slab else (after_sources,)
    attachments[HookPoint.STEP_END] = (after_sources,) if slab else ()
    for point, extra in (hooks or {}).items():
        attachments[point] = (tuple(extra) + attachments[point] if slab
                              else attachments[point] + tuple(extra))
    advance = compose({
        Kernel.H_UPDATE: h_update,
        Kernel.H_BOUNDARY: h_boundary,
        Kernel.E_UPDATE: e_update,
        Kernel.E_BOUNDARY: e_boundary,
        Kernel.PEC: pec,
        Kernel.CONSTITUTIVE: constitutive,
        Kernel.SOURCES: sources,
    }, attachments)

    def step_fn(carry, xs, invariants):
        frame = GradedFrame(carry, xs, invariants)
        prepare(frame)
        advance(frame)
        return finish(frame)

    step_fn.context = ctx
    step_fn.port_owners = port_owners(ctx.grid, port_specs, nu=True, boundary=ctx.curl_boundary)
    step_fn.port_acc_indices = acc_indices
    return step_fn


def graded_probe_table(prb_meta, grid_shape, *, dtype):
    """Compile the graded point probes in their original record order."""
    from rfx.measurement.plan import Node, Owner, field_channel
    from rfx.measurement.projector import sample_table

    channels = []
    for number, (i, j, k, component) in enumerate(prb_meta):
        indices = []
        for axis, index, size in zip('xyz', (i, j, k), grid_shape, strict=True):
            if not -size <= index < size:
                raise IndexError(f'Probe {number} ({component}, {(i, j, k)}): '
                                 f'{axis} index {index} outside [-{size}, {size})')
            indices.append(index + size if index < 0 else index)
        channels.append(field_channel(component, (Node(component, *indices, 1.0),)))
    return sample_table((Owner('probes', 'probe', tuple(channels)),), dtype=dtype)
