"""Uniform Yee kernels and observations attached to the physical sequence.

The step is one pass over STEP_SEQUENCE. A kernel is the lane's own arithmetic
for one physical stage and may be absent. A hook point is a fixed time in the
step at which measurements or an adjoint attach, and where no lane arithmetic
runs. The frame carries the arrays of this step only. Conductors, the occupancy
weight (the model's published array) included, act on the updated E before sheets, lumped elements and sources;
a source's own occupancy weight is already in its stored drive table, so the
loop only adds it.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, TYPE_CHECKING

from rfx.measurement.plane_records import update_plane_records

import jax
import jax.numpy as jnp

from rfx.core.yee import FDTDState, update_he_fast
from rfx.boundaries.pec import (
    PEC_INV_THRESHOLD,
    apply_edge_keep,
    apply_pec_occupancy_box,
)
from rfx.materials.debye import close_debye_polarization
from rfx.probes import probes as observers
from .scan import separate_h
from .sequence import HookPoint, Kernel, compose

if TYPE_CHECKING:
    from rfx._internal._uniform_specs import _StepContext


def apply_pec_faces(state, faces, *, normal_ghost_faces=(), **frame):
    """Retain both the lane and boundary-module wall observation points.

    ``frame`` (only from a high-padded step) bounds each padded axis's rows.
    """
    from rfx.boundaries import pec as pec_walls
    if frame:
        return pec_walls.apply_pec_faces(state, faces, normal_ghost_faces=normal_ghost_faces, **frame)
    return pec_walls.apply_pec_faces(state, faces, normal_ghost_faces=normal_ghost_faces)


@dataclass
class UniformFrame:
    """One step's transient fields, input carry, and observer outputs."""

    st: FDTDState
    carry: dict[str, Any]
    step_idx: jax.Array
    src_vals: jax.Array
    mag_src_vals: jax.Array
    cm_new: Any = None
    cpml_new: Any = None
    design_record: Any = None
    kerr_new: Any = None
    e_prev_sheet: Any = None
    e_added: Any = None
    e_prev_slab: Any = None
    extras: Any = None
    lorentz_new: Any = None
    lumped_ref_samples: Any = None
    new_dft_planes: Any = None
    new_flux_accs: Any = None
    new_lumped_accs: Any = None
    new_lumped_refs: Any = None
    new_refplane_accs: Any = None
    new_rlc_states: Any = None
    new_waveguide_port_accs: Any = None
    new_wire_accs: Any = None
    new_wire_refs: Any = None
    new_wire_comps: Any = None
    new_lumped_comps: Any = None
    new_refplane_comps: Any = None
    ntff_new: Any = None
    plane_samples: Any = None
    port_samples: Any = None
    probe_out: Any = None
    refplane_samples: Any = None
    rlc_e_prev: Any = None
    st_prev_design: Any = None
    t: Any = None
    tfsf_h_state: Any = None
    tfsf_new: Any = None
    wire_ref_samples: Any = None


def make_uniform_step(
    ctx: _StepContext,
    invariants: dict[str, Any],
    *,
    design_hook: Callable | None = None,
    hooks: Mapping[HookPoint, tuple[Callable[[UniformFrame], None], ...]] | None = None,
) -> Callable:
    """Bind uniform physics and observations to the five physical hook points.

    ``design_hook`` retains the adjoint's (previous, updated) -> (state, record)
    contract, immediately after the E/design-box update. Additional ``hooks``
    consume the same transient frame after the built-in attachments at each
    point, or before them when slab invariants are present. The slab E
    exchange follows the PEC mask and sources because a neighbour's next H
    update reads the completed seam plane. The returned callable retains the
    simulation runner's signature. Under a pad, attached hooks receive the
    padded state and must address physical cells only, as the adjoint's plane
    hooks do.
    Full-tensor curls use a spacing operand so the differentiated loop and
    the plain loop both divide without folding a rounded reciprocal.
    """
    from rfx.boundaries import pec as pec_walls
    from rfx.core import drives as core_drives
    from rfx.stepping.yee import update_h, _update_e_box_small_loss
    from rfx.stepping.uniform_loop import _update_e_with_optional_dispersion
    drives = None if ctx.drives is None else ctx.drives.electric
    mag_drives = None if ctx.drives is None else ctx.drives.magnetic
    if mag_drives is not None and not mag_drives.nodes:
        mag_drives = None
    materials = ctx.materials
    dt = ctx.dt
    dx = ctx.dx
    curl_dx = invariants.get("curl_dx", dx)
    periodic = ctx.periodic
    from rfx.core.jax_utils import is_tracer
    bloch_args = (dict(bloch=None, bloch_operand=ctx.bloch)
                  if ctx.bloch is not None and any(is_tracer(p) for p in ctx.bloch)
                  else dict(bloch=ctx.bloch))
    grid = ctx.grid
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    high_wall = unpadded_high_walls(grid)
    slab = 'owns_x' in invariants
    pad_plan = getattr(ctx, "pad_plan", None)
    pad_frame = {} if pad_plan is None else dict(frame=pad_plan.frame)
    if pad_plan is not None and slab:
        raise NotImplementedError("vector padding: a slab step not padded yet")
    from rfx.stepping.vector_pad import physical_state
    view = ((lambda st: st) if pad_plan is None else
            (lambda st: physical_state(st, pad_plan)))
    face_args = (dict(frame=ctx.x_face_frame, owned=invariants['owns_x'])
                 if slab else pad_frame)
    if slab:
        high_wall = (False, *high_wall[1:])
    tensor = materials.components.tensor
    if tensor is not None and tensor.node_smoothing is not None:
        curl_dx = jax.lax.optimization_barrier(jnp.asarray(dx))
    aniso_eps, aniso_inv_eps = (tensor.eps, tensor.inv_eps) if tensor else (None, None)
    cpml_inv_eps_r = invariants["cpml_inv_eps_r"]
    _sheet_coeffs = invariants["sheet_coeffs"]
    from rfx.boundaries.electric_coefficient import dispersive_curl, in_loop_loss

    def absorb(kernel, state, psi, **kwargs):
        if 'cpml_x' in invariants:
            from rfx.stepping.slab_cpml import apply
            return apply(kernel, ctx, invariants, state, psi, **kwargs)
        return kernel(state, ctx.cpml_params, psi, grid, ctx.cpml_axes, **kwargs, **pad_frame)

    if ctx.use_sheet_impedance:
        from rfx.stepping.conductors import (
            added_e as _added_e, apply_sheet_impedance_e as _apply_sheet_e, sheet_takes_added,
        )
    _sheet_takes_added = ctx.use_sheet_impedance and sheet_takes_added(_sheet_coeffs)

    if ctx.use_current_moments:
        from rfx.current_moments import slab_e_snapshot as _slab_e_snapshot

    def prepare(frame: UniformFrame):
        """Retain E at n for reactive elements and current-moment observations."""
        frame.st = frame.carry["fdtd"]
        frame.tfsf_h_state = None
        frame.rlc_e_prev = (
            tuple(getattr(frame.st, m.component)[m.i, m.j, m.k]
                  for m in ctx.rlc_meta)
            if ctx.use_lumped_rlc else ())

        if ctx.use_current_moments:
            frame.e_prev_slab = _slab_e_snapshot(view(frame.st), ctx.current_moments)

    def he_update(frame: UniformFrame):
        """Advance H and E together with conductor faces baked into coefficients."""
        frame.st = update_he_fast(
            frame.st, ctx.fast_coeffs, boundary=ctx.curl_boundary)

    def h_update(frame: UniformFrame):
        """Advance H to n+1/2 using the lane magnetic curl."""
        if not ctx.use_fast_he:
            frame.st = update_h(frame.st, materials, dt, curl_dx, periodic=periodic,
                high_wall=high_wall, stencil_order=ctx.stencil_order, **bloch_args,
                boundary=ctx.curl_boundary if ctx.stencil_order == 4 else None,
                magnetic_factors=invariants["magnetic_factors"],
                h_row_factors=invariants["h_row_factors"], **({} if metal is None else dict(free=metal)))

    def h_boundary(frame: UniformFrame):
        """Correct incident H, absorb outgoing H, and damp conductor cells."""
        if not ctx.use_fast_he:
            if ctx.use_tfsf:
                frame.st = ctx.apply_tfsf_h(frame.st, ctx.tfsf_cfg, frame.carry["tfsf"], dx, dt)
            if ctx.use_waveguide_ports:
                from rfx.stepping.waveguide_source import apply_waveguide_port_h as _apply_wg_h
                for cfg_meta in ctx.waveguide_meta:
                    frame.st = _apply_wg_h(frame.st, cfg_meta, frame.step_idx, dt, dx)
            if ctx.use_cpml:
                frame.st, frame.cpml_new = absorb(
                    ctx.apply_cpml_h, frame.st, frame.carry["cpml"],
                    materials=materials, periodic=periodic,
                    h_row_factors=invariants["h_row_factors"])
            if ctx.use_aniso_inv:
                from rfx.boundaries.pec import apply_pec_h_mask, undriven_h_masks
                _inv_xx, _inv_yy, _inv_zz = aniso_inv_eps
                _xx0 = (_inv_xx < PEC_INV_THRESHOLD)
                _yy0 = (_inv_yy < PEC_INV_THRESHOLD)
                _zz0 = (_inv_zz < PEC_INV_THRESHOLD)
                undriven = undriven_h_masks(
                    (_xx0, _yy0, _zz0), periodic, ctx.stencil_order)
                if ctx.aniso_inv_eps_smooth:
                    old = (_xx0 & _yy0 & _zz0,) * 3
                else:
                    old = (_yy0 & _zz0, _xx0 & _zz0, _xx0 & _yy0)
                zero_hx, zero_hy, zero_hz = tuple(
                    mask & u for mask, u in zip(old, undriven))
                frame.st = apply_pec_h_mask(
                    frame.st, mask_hx=zero_hx, mask_hy=zero_hy, mask_hz=zero_hz)
            if ctx.use_tfsf:
                if ctx.tfsf_is_2d:
                    frame.tfsf_h_state = ctx.update_tfsf_2d_h(ctx.tfsf_cfg, frame.carry["tfsf"], dx, dt)
                else:
                    frame.tfsf_h_state = ctx.update_tfsf_1d_h(ctx.tfsf_cfg, frame.carry["tfsf"], dx, dt)

    def magnetic_drives(frame: UniformFrame):
        """Inject magnetic currents into the completed H half step.

        Magnetic waveform values are added to H unscaled, so each must already be the increment -dt/mu * M that takes H to n+1/2.
        """
        if mag_drives is not None:
            frame.st = core_drives.inject_drives(frame.st, mag_drives, frame.mag_src_vals)

    def e_update(frame: UniformFrame):
        """Advance E to n+1, including dispersive and design-box updates."""
        if not ctx.use_fast_he:
            if not ctx.use_cpml and not slab:
                frame.st = separate_h(frame.st)
            frame.e_prev_sheet = (
                (frame.st.ex, frame.st.ey, frame.st.ez) if ctx.use_sheet_impedance else None)
            frame.st_prev_design = frame.st if ctx.use_design_box else None

            frame.st, _, frame.lorentz_new = _update_e_with_optional_dispersion(
                frame.st,
                materials,
                dt,
                curl_dx,
                debye=(ctx.debye_coeffs, frame.carry["debye"]) if ctx.use_debye else None,
                lorentz=(ctx.lorentz_coeffs, frame.carry["lorentz"]) if ctx.use_lorentz else None,
                periodic=periodic,
                high_wall=high_wall,
                aniso_eps=aniso_eps,
                aniso_inv_eps=aniso_inv_eps,
                stencil_order=ctx.stencil_order,
                **bloch_args,
                boundary=ctx.curl_boundary,
                free=metal,
                **face_args,
            )

            if ctx.use_design_box:
                frame.st = _update_e_box_small_loss(
                    frame.st, frame.st_prev_design, ctx.design_box.bounds,
                    ctx.design_box.a, ctx.design_box.cb, dx,
                    periodic=periodic,
                    stencil_order=ctx.stencil_order,
                    bloch=ctx.bloch,
                    boundary=ctx.curl_boundary,
                    free=metal,
                    **pad_frame,
                )

    def design(frame: UniformFrame):
        """Expose the linear E update to the design adjoint before E treatment."""
        if design_hook is not None:
            frame.st, frame.design_record = design_hook(frame.st_prev_design, frame.st)

    def e_boundary(frame: UniformFrame):
        """Apply incident E and the electric absorber."""
        if not ctx.use_fast_he:
            updated = frame.st
            if ctx.use_tfsf:
                frame.st = ctx.apply_tfsf_e(frame.st, ctx.tfsf_cfg, frame.tfsf_h_state, dx, dt)
            if ctx.use_waveguide_ports:
                from rfx.stepping.waveguide_source import apply_waveguide_port_e as _apply_wg_e
                for cfg_meta in ctx.waveguide_meta:
                    frame.st = _apply_wg_e(frame.st, cfg_meta, frame.step_idx, dt, dx)
            if ctx.use_cpml:
                frame.st, frame.cpml_new = absorb(
                    ctx.apply_cpml_e, frame.st, frame.cpml_new,
                    materials=materials,
                    inv_eps_r_update=cpml_inv_eps_r,
                    e_loss=in_loop_loss(invariants["e_loss"], dt),
                    e_curl_coeff=invariants.get("cpml_face_curl") or dispersive_curl(
                        ctx.debye_coeffs if ctx.use_debye else None,
                        ctx.lorentz_coeffs if ctx.use_lorentz else None, dt),
                    boundary=ctx.curl_boundary)
            if _sheet_takes_added:
                frame.e_added = _added_e(updated, frame.st)

    def partly_metal(st):
        """``st`` with E scaled by the free share that the conductor occupancy leaves on each edge."""
        given = st
        if ctx.use_pec_occupancy:
            st = apply_edge_keep(st, materials.edge_keep)
        if ctx.use_design_occupancy:
            st = apply_pec_occupancy_box(st, given, ctx.design_occupancy.write, ctx.design_occupancy.keep)
        return st

    def open_edges():
        """The share of each E edge that metal inside the box leaves open, for the wide curls."""
        if ctx.stencil_order != 4 or not (ctx.use_pec_edges or ctx.use_pec_occupancy
                                          or ctx.use_design_occupancy or ctx.use_sheet_impedance):
            return None
        kept = (*(materials.edge_keep if ctx.use_pec_occupancy else ()),
                *(ctx.design_occupancy.keep if ctx.use_design_occupancy else ()))
        one = jnp.ones(grid.shape, jnp.result_type(jnp.float32, *kept))
        st = partly_metal(FDTDState(one, one, one, None, None, None, None))
        if ctx.use_pec_edges:
            st = pec_walls.apply_pec_edges(st, ctx.pec_edge_masks)
        if ctx.use_sheet_impedance:
            st = pec_walls.apply_pec_edges(
                st, tuple(getattr(ctx.sheet_impedance, "mask_e" + a) for a in "xyz"))
        return st.ex, st.ey, st.ez

    metal = open_edges()

    def pec(frame: UniformFrame):
        """Enforce frozen cells, realized edges and occupancy before sheets."""
        if not ctx.use_fast_he:
            if ctx.use_aniso_inv:
                _inv_xx_r, _inv_yy_r, _inv_zz_r = aniso_inv_eps
                frame.st = frame.st._replace(
                    ex=jnp.where(_inv_xx_r < PEC_INV_THRESHOLD, 0.0, frame.st.ex),
                    ey=jnp.where(_inv_yy_r < PEC_INV_THRESHOLD, 0.0, frame.st.ey),
                    ez=jnp.where(_inv_zz_r < PEC_INV_THRESHOLD, 0.0, frame.st.ez),
                )

            if ctx.use_conformal and not ctx.use_aniso_inv:
                from rfx.stepping.conductors import apply_conformal_pec
                frame.st = apply_conformal_pec(frame.st, *invariants["conformal_zero_masks"])
            if ctx.use_pec_edges:
                frame.st = pec_walls.apply_pec_edges(frame.st, ctx.pec_edge_masks)

            frame.st = partly_metal(frame.st)

    def constitutive(frame: UniformFrame):
        """Apply sheets, then domain faces."""
        if not ctx.use_fast_he:
            if ctx.use_sheet_impedance:
                frame.st = apply_pec_faces(frame.st, ctx.wall_loss_faces)
                from rfx.core.yee import curl_h as _curl_h
                _scd = jnp.promote_types(frame.st.ex.dtype, jnp.float32)
                _curls = _curl_h(
                    frame.st.hx.astype(_scd), frame.st.hy.astype(_scd),
                    frame.st.hz.astype(_scd), dx, periodic,
                    ctx.stencil_order, ctx.bloch, boundary=ctx.curl_boundary, free=metal)
                frame.st = _apply_sheet_e(
                    frame.st, frame.e_prev_sheet, _curls, ctx.sheet_impedance,
                    _sheet_coeffs, frame.e_added)

            if ctx.use_pec_faces:
                if slab:
                    frame.st = pec_walls.apply_pec_faces(
                        frame.st, ctx.pec_faces_frozen, **face_args)
                else:
                    frame.st = apply_pec_faces(frame.st, ctx.pec_faces_frozen,
                                               normal_ghost_faces=ctx.wall_loss_faces, **pad_frame)

    def before_sources(frame: UniformFrame):
        """Sample drive references before electric source injection."""
        st = frame.st if not (ctx.use_kerr and port_specs) else kerr(frame)[0]
        refs = pre_injection_samples(view(st), port_specs, lambda component, mid: dx,
                                     table=invariants.get('port_table'))
        frame.wire_ref_samples = [ref for spec, ref in zip(port_specs, refs) if spec[2] == 'wire']
        frame.lumped_ref_samples = [ref for spec, ref in zip(port_specs, refs) if spec[2] == 'lumped']
        if ctx.use_wire_sparams:
            frame.new_wire_refs = []
            for accs, comps, wp_meta, v_ref in zip(
                    frame.carry["wire_sparam_accs"], frame.carry["_wire_sparam_comp"],
                    ctx.wire_sparam_meta, frame.wire_ref_samples):
                frame.new_wire_refs.append(_ref_dft_update_compensated(
                    accs[4], comps[4], v_ref, frame.step_idx, wp_meta.freqs, dt))

        if ctx.use_lumped_sparams:
            frame.new_lumped_refs = []
            for accs, comps, lp_meta, v_ref_l in zip(
                    frame.carry["lumped_sparam_accs"], frame.carry["_lumped_sparam_comp"],
                    ctx.lumped_sparam_meta, frame.lumped_ref_samples):
                frame.new_lumped_refs.append(_ref_dft_update_compensated(
                    accs[2], comps[2], v_ref_l, frame.step_idx, lp_meta.freqs, dt))

    if ctx.use_kerr:
        from rfx.stepping.kerr import kerr_step
        kerr_geometry = dict(periodic=periodic, high_wall=high_wall, shape=grid.shape, scale=ctx.kerr_scale,
                             falling=ctx.kerr_falling)
        kerr_law = partial(kerr_step, **kerr_geometry)
        if ctx.recompute_kerr:
            kerr_law = jax.checkpoint(kerr_law, prevent_cse=False)

    def kerr(frame: UniformFrame):
        """The Kerr law for the field as it stands, with the displacement of the last step. An edge that is partly metal
        loses the same share of both."""
        stored = frame.carry["kerr"]
        if ctx.use_pec_occupancy or ctx.use_design_occupancy:
            scaled = partly_metal(frame.st._replace(ex=stored[0], ey=stored[1], ez=stored[2]))
            stored = (scaled.ex, scaled.ey, scaled.ez)
        return kerr_law(frame.st, stored, ctx.kerr_chi3, ctx.kerr_strength)

    def sources(frame: UniformFrame):
        """Inject the electric drives into E, then solve the lumped elements: an element's voltage holds the field
        that the step ends with, its edge's own drive included. The Kerr law comes last, for the sum of all that
        entered E."""
        if drives is not None:
            inject = ctx.electric_injector or core_drives.inject_drives
            frame.st = inject(frame.st, drives, frame.src_vals)
        if ctx.use_lumped_rlc:
            frame.st, frame.new_rlc_states = ctx.update_rlc_elements(
                frame.st, frame.carry["rlc_states"], ctx.rlc_meta, frame.rlc_e_prev)
        if ctx.use_kerr:
            frame.st, frame.kerr_new = kerr(frame)

    from rfx.measurement.projector import port_table, project
    from rfx.measurement.time_records import uniform_specs
    from rfx.measurement.port_sampler import (
        pre_injection_samples, stack_samples, _ref_dft_update_compensated,
        _wire_dft_update_compensated, _lumped_dft_update_compensated,
        _refplane_dft_update_compensated)
    port_specs = uniform_specs(ctx)
    port_tables = {}

    def after_sources(frame: UniformFrame):
        """Read the completed physical fields for ports and observers."""
        st = view(frame.st)
        if ctx.use_wire_refplanes:
            from rfx.probes.refplane import wire_refplane_step_vi
            frame.new_refplane_accs, frame.new_refplane_comps = [], []
            frame.refplane_samples = []
            for accs, comps, rp_meta in zip(frame.carry["wire_refplane_accs"],
                    frame.carry["_wire_refplane_comp"], ctx.wire_refplane_meta):
                values = wire_refplane_step_vi(st, rp_meta, dx)
                frame.refplane_samples.append(jnp.stack(values))
                totals, comps = _refplane_dft_update_compensated(
                    accs, comps, values, frame.step_idx, rp_meta.freqs, dt)
                frame.new_refplane_accs.append(totals)
                frame.new_refplane_comps.append(comps)

        frame.port_samples = []
        if port_specs:
            dtype = st.ex.dtype
            table = invariants.get('port_table')
            if table is None and dtype not in port_tables:
                port_tables[dtype] = port_table(grid, port_specs, nu=False,
                                               boundary=ctx.curl_boundary, dtype=dtype)
            port_values = project(st, port_tables[dtype] if table is None else table)
            refs = (*frame.wire_ref_samples, *frame.lumped_ref_samples)
            if not ctx.port_record_vref:
                refs = tuple(jnp.zeros_like(a) for a in refs)
            frame.port_samples = stack_samples(port_values, port_specs, refs)
        if ctx.use_wire_sparams:
            frame.new_wire_accs, frame.new_wire_comps = [], []
            for accs, comps, wp_meta, (v_ref_new, ref_comp, phase) in zip(
                    frame.carry["wire_sparam_accs"], frame.carry["_wire_sparam_comp"],
                    ctx.wire_sparam_meta, frame.new_wire_refs):
                offset = 3 * len(frame.new_wire_accs)
                totals, updated = _wire_dft_update_compensated(
                    accs, comps, port_values[offset:offset + 3],
                    frame.step_idx, wp_meta.freqs, dt, phase)
                frame.new_wire_accs.append((*totals, v_ref_new))
                frame.new_wire_comps.append((*updated, ref_comp))

        if ctx.use_lumped_sparams:
            frame.new_lumped_accs, frame.new_lumped_comps = [], []
            for accs, comps, lp_meta, (v_ref_new_l, ref_comp, phase_l) in zip(
                    frame.carry["lumped_sparam_accs"], frame.carry["_lumped_sparam_comp"],
                    ctx.lumped_sparam_meta, frame.new_lumped_refs):
                offset = 3 * sum(p[2] == 'wire' for p in port_specs) + 2 * len(frame.new_lumped_accs)
                totals, updated = _lumped_dft_update_compensated(
                    accs, comps, port_values[offset:offset + 2],
                    frame.step_idx, lp_meta.freqs, dt, phase_l)
                frame.new_lumped_accs.append((*totals, v_ref_new_l))
                frame.new_lumped_comps.append((*updated, ref_comp))

        if ctx.use_waveguide_ports:
            from rfx.measurement.modal import write_waveguide_record
            waveguide_values = project(st, invariants['waveguide_table'])

            frame.new_waveguide_port_accs = []
            for port, (accs, cfg_meta) in enumerate(zip(frame.carry["waveguide_port_accs"], ctx.waveguide_meta)):
                cfg = cfg_meta._replace(
                    v_probe_t=accs[0],
                    v_ref_t=accs[1],
                    i_probe_t=accs[2],
                    i_ref_t=accs[3],
                    v_inc_t=accs[4],
                    n_steps_recorded=accs[5],
                )
                cfg_updated = write_waveguide_record(cfg, waveguide_values[4*port:4*port+4], frame.st.step, dt)
                frame.new_waveguide_port_accs.append(
                    (
                        cfg_updated.v_probe_t,
                        cfg_updated.v_ref_t,
                        cfg_updated.i_probe_t,
                        cfg_updated.i_ref_t,
                        cfg_updated.v_inc_t,
                        cfg_updated.n_steps_recorded,
                    )
                )

        if 'probe_table' in invariants:
            frame.probe_out = project(st, invariants['probe_table'])
        else:
            samples = [getattr(st, pc)[pi, pj, pk]
                       for pi, pj, pk, pc in ctx.prb_meta]
            frame.probe_out = jnp.stack(samples) if samples else jnp.zeros(0)

        if ctx.use_ntff:
            frame.ntff_new = ctx.accumulate_ntff(
                frame.carry["ntff"], st, ctx.ntff, dt, frame.step_idx)

        if ctx.use_current_moments:
            frame.cm_new = ctx.accumulate_current_moments(
                frame.carry["current_moments"], st, frame.e_prev_slab,
                ctx.current_moments, dt, frame.step_idx)

        from rfx.measurement.accumulators import planes, flux
        if ctx.use_dft_planes:
            frame.new_dft_planes, frame.plane_samples = planes(
                st, frame.carry["dft_planes"], ctx.dft_meta, dt, frame.step_idx)
        if ctx.use_flux_monitors:
            frame.new_flux_accs = flux(st, frame.carry["flux_monitors"], ctx.flux_meta, dt,
                                 frame.step_idx)

    def step_end(frame: UniformFrame):
        """Advance auxiliary incident E and expose end-of-step extras."""
        frame.t = frame.step_idx.astype(jnp.float32) * dt
        if ctx.use_tfsf:
            if ctx.tfsf_is_2d:
                frame.tfsf_new = ctx.update_tfsf_2d_e(ctx.tfsf_cfg, frame.tfsf_h_state, dx, dt, frame.t)
            else:
                frame.tfsf_new = ctx.update_tfsf_1d_e(ctx.tfsf_cfg, frame.tfsf_h_state, dx, dt, frame.t)

        frame.extras: dict = {}
        if ctx.use_snapshot:
            frame.extras["snap_fields"] = ctx.snapshot_extractor(view(frame.st))
        if ctx.use_monitor:
            frame.extras["monitor_val"] = getattr(view(frame.st), ctx.monitor_component)[
                ctx.mon_idx[0], ctx.mon_idx[1], ctx.mon_idx[2]]

    def finish(frame: UniformFrame):
        """Assemble the existing runner carry and per-step outputs."""
        new_carry: dict = {"fdtd": frame.st}
        if "dft_time_records" in frame.carry:
            new_carry["dft_time_records"] = update_plane_records(
                frame.carry["dft_time_records"], frame.plane_samples, frame.step_idx)
        if ctx.use_wire_refplanes:
            frame.port_samples.extend(frame.refplane_samples)
        if "sparam_time_records" in frame.carry:
            assert len(frame.carry["sparam_time_records"]) == len(frame.port_samples)
            new_carry["sparam_time_records"] = tuple(
                record.at[frame.step_idx].set(sample)
                for record, sample in zip(frame.carry["sparam_time_records"], frame.port_samples))
        if 'coax_table' in invariants:
            from rfx.measurement.coax_port import update_coax
            new_carry.update(update_coax(frame.carry, view(frame.st), frame.step_idx, dt,
                                        invariants['coax_table'], invariants['coax_freqs']))
        if ctx.use_cpml:
            new_carry["cpml"] = frame.cpml_new
        if ctx.use_debye:
            new_carry["debye"] = close_debye_polarization(
                ctx.debye_coeffs, frame.carry["debye"], frame.carry["fdtd"], frame.st)
        if ctx.use_lorentz:
            new_carry["lorentz"] = frame.lorentz_new
        if ctx.use_kerr:
            new_carry["kerr"] = frame.kerr_new
        if ctx.use_tfsf:
            new_carry["tfsf"] = frame.tfsf_new
        if ctx.use_ntff:
            new_carry["ntff"] = frame.ntff_new
        if ctx.use_current_moments:
            new_carry["current_moments"] = frame.cm_new
        if ctx.use_dft_planes:
            new_carry["dft_planes"] = tuple(frame.new_dft_planes)
        if ctx.use_flux_monitors:
            new_carry["flux_monitors"] = tuple(frame.new_flux_accs)
        if ctx.use_waveguide_ports:
            new_carry["waveguide_port_accs"] = tuple(frame.new_waveguide_port_accs)
        if ctx.use_wire_sparams:
            new_carry["wire_sparam_accs"] = tuple(frame.new_wire_accs)
            new_carry["_wire_sparam_comp"] = tuple(frame.new_wire_comps)
        if ctx.use_lumped_sparams:
            new_carry["lumped_sparam_accs"] = tuple(frame.new_lumped_accs)
            new_carry["_lumped_sparam_comp"] = tuple(frame.new_lumped_comps)
        if ctx.use_wire_refplanes:
            new_carry["wire_refplane_accs"] = tuple(frame.new_refplane_accs)
            new_carry["_wire_refplane_comp"] = tuple(frame.new_refplane_comps)
        if ctx.use_lumped_rlc:
            new_carry["rlc_states"] = tuple(frame.new_rlc_states)

        if design_hook is not None:
            frame.extras["design_record"] = frame.design_record
        return new_carry, frame.probe_out, frame.extras

    attachments = {
        HookPoint.AFTER_H: (magnetic_drives,) if mag_drives is not None else (),
        HookPoint.AFTER_E_UPDATE: (design,) if design_hook is not None else (),
        HookPoint.BEFORE_SOURCES: ((before_sources,) if port_specs else ()),
        HookPoint.AFTER_SOURCES: () if slab else (after_sources,),
        HookPoint.STEP_END: (after_sources, step_end) if slab else (step_end,),
    }
    for point, extra in (hooks or {}).items():
        attachments[point] = (tuple(extra) + attachments[point] if slab
                              else attachments[point] + tuple(extra))
    kernels = {
        Kernel.H_UPDATE: h_update,
        Kernel.H_BOUNDARY: h_boundary,
        Kernel.E_UPDATE: e_update,
        Kernel.E_BOUNDARY: e_boundary,
        Kernel.CONSTITUTIVE: constitutive,
        Kernel.SOURCES: sources,
        Kernel.PEC: pec,
    }
    if ctx.use_fast_he:
        for phase in (Kernel.H_UPDATE, Kernel.H_BOUNDARY, Kernel.E_UPDATE, Kernel.PEC):
            del kernels[phase]
        kernels[Kernel.HE_UPDATE] = he_update
    advance = compose(kernels, attachments)

    def core_step(carry, step_idx, src_vals, mag_src_vals):
        frame = UniformFrame(carry["fdtd"], carry, step_idx, src_vals, mag_src_vals)
        prepare(frame)
        advance(frame)
        return finish(frame)

    return core_step
