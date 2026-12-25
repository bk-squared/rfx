from __future__ import annotations

from rfx.measurement.accumulators import plane_carry, flux_carry

from rfx._internal._uniform_specs import (
    DesignBoxSpec,
    DesignOccupancySpec,
    ProbeSpec,
    SimResult,
    SnapshotSpec,
    SourceSpec,
    _StepContext,
    _nearest_divisor,
    resolve_periodic,
)

from rfx.measurement import init_uniform_records, uniform_records
from dataclasses import replace
from functools import partial
from typing import Any, Callable, NamedTuple
from rfx._internal import _realized, _grid_metric
import jax
import jax.numpy as jnp
from rfx.core.drives import StepDrives, drive_layout
from rfx.measurement import AUTO_END, finish_decay, make_decay_stop, one_step_xs
from rfx.model.host_assembly import on_target_device
from rfx.model.source_coefficients import drive_table
from rfx.model.terminal_readback import active_terminal_preparation
from rfx.model import with_edge_keep
import numpy as np
from rfx.boundaries.axes import drop_periodic_axes, resolve_cpml_axes
from rfx.grid import Grid
from rfx.stepping.scan import recorded_scan
from rfx.stepping.step_count import uniform_step_dt
from rfx.core.yee import FDTDState, MaterialArrays, init_state, curl_h, CurlBoundary, precompute_coeffs
from rfx.stepping.yee import update_e, update_e_aniso, update_e_aniso_inv
from rfx.boundaries.pec import resolve_wall_faces, kottke_fenced_edge_masks, realized_pec_edge_masks
from rfx.stepping.progress import ProgressReporter, check_not_traced, concat_chunks, validate_report_every
from rfx.stepping.progress_scan import scan_with_progress
from rfx.snapshots import plan_snapshot_pieces, snapshot_axes, snapshot_extractor, validate_snapshot_spec
from rfx.model import design_box_bounds
from rfx.model.design_box import _resolve_small_loss_design_box

class _DesignOccupancyKeep(NamedTuple):
    """Resolved write window and ``1 - M`` factors, built once outside the scan."""
    write: tuple
    keep: tuple


def _update_e_with_optional_dispersion(
    state: FDTDState,
    materials: MaterialArrays,
    dt: float,
    dx: float,
    *,
    high_wall: tuple[bool, bool, bool],
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    periodic: tuple = (False, False, False),
    aniso_eps: tuple | None = None,
    aniso_inv_eps: tuple | None = None,
    stencil_order: int = 2,
    bloch: tuple | None = None,
    bloch_operand=None,
    boundary=None,
    frame=None,
    owned=None,
) -> tuple[FDTDState, object | None, object | None]:
    """Update E with standard, Debye, Lorentz, or mixed dispersion.

    Parameters
    ----------
    aniso_eps : (eps_ex, eps_ey, eps_ez) or None
        Per-component relative permittivity arrays for subpixel smoothing.
        Only used when no dispersion model is active.
    aniso_inv_eps : (inv_xx, inv_yy, inv_zz) or None
        Stage 2 unified path: per-component inverse-permittivity tensor
        diagonal. When set, takes precedence over ``aniso_eps`` and
        dispatches to ``update_e_aniso_inv``. Numerically stable in the
        PEC limit (inv = 0); see derivation §5.
    stencil_order : int
        2 (default, byte-identical) or 4 ((2,4) wide stencil). Only the
        plain vacuum/dielectric branch honours order=4 — the dispersion
        (debye/lorentz) and anisotropic (aniso_eps/aniso_inv_eps) branches
        are fenced against order=4 upstream in ``_build_step_setup`` and
        keep their 2nd-order kernels regardless.
    """
    if debye is None and lorentz is None:
        if aniso_inv_eps is not None:
            inv_xx, inv_yy, inv_zz = aniso_inv_eps
            return update_e_aniso_inv(state, materials, inv_xx, inv_yy, inv_zz,
                                      dt, dx, periodic=periodic, bloch=bloch, bloch_operand=bloch_operand,
                                      boundary=boundary, high_wall=high_wall), None, None
        if aniso_eps is not None:
            eps_ex, eps_ey, eps_ez = aniso_eps
            return update_e_aniso(state, materials, eps_ex, eps_ey, eps_ez,
                                  dt, dx, periodic=periodic, bloch=bloch, bloch_operand=bloch_operand,
                                  boundary=boundary, high_wall=high_wall), None, None
        return update_e(state, materials, dt, dx, periodic=periodic,
                        stencil_order=stencil_order, bloch=bloch, bloch_operand=bloch_operand, boundary=boundary, high_wall=high_wall,
                        frame=frame, owned=owned), None, None

    if debye is not None and lorentz is None:
        from rfx.stepping.poles import update_e_debye

        debye_coeffs, debye_state = debye
        new_state, new_debye = update_e_debye(
            state, debye_coeffs, debye_state, dt, dx, periodic=periodic, boundary=boundary,
            frame=frame, owned=owned, bloch=bloch, bloch_operand=bloch_operand)
        return new_state, new_debye, None

    if lorentz is not None and debye is None:
        from rfx.stepping.poles import update_e_lorentz

        lorentz_coeffs, lorentz_state = lorentz
        new_state, new_lorentz = update_e_lorentz(
            state, lorentz_coeffs, lorentz_state, dt, dx, periodic=periodic, boundary=boundary,
            frame=frame, owned=owned, bloch=bloch, bloch_operand=bloch_operand)
        return new_state, None, new_lorentz

    from rfx.materials.debye import DebyeState
    from rfx.materials.lorentz import LorentzState

    debye_coeffs, debye_state = debye
    lorentz_coeffs, lorentz_state = lorentz

    _fdtype = state.ex.dtype
    _dpdtype = jnp.promote_types(debye_state.px.dtype, _fdtype)
    _lpdtype = jnp.promote_types(lorentz_state.px.dtype, _fdtype)

    hx, hy, hz = state.hx, state.hy, state.hz

    if bloch_operand is not None:
        bloch = bloch_operand
    curl_x, curl_y, curl_z = curl_h(
        hx, hy, hz, dx, periodic, bloch=bloch, boundary=boundary, scale_after=True, frame=frame, owned=owned)

    ex_old, ey_old, ez_old = state.ex, state.ey, state.ez

    from rfx.materials.debye import per_component
    from rfx.materials.lorentz import (
        lorentz_p_component, mixed_e_component_coeffs,
    )
    e_old = (ex_old, ey_old, ez_old)
    curls = (curl_x, curl_y, curl_z)
    p_l = (lorentz_state.px, lorentz_state.py, lorentz_state.pz)
    v_l = (lorentz_state.vx, lorentz_state.vy,
                lorentz_state.vz)
    p_d = (debye_state.px, debye_state.py, debye_state.pz)
    pv_l_new = tuple(
        lorentz_p_component(lorentz_coeffs, c, e_old[c], p_l[c], v_l[c],
                            _lpdtype)
        for c in range(3))
    p_l_new, v_l_new = zip(*pv_l_new)
    px_l_new, py_l_new, pz_l_new = p_l_new

    e_new, p_d_new = [], []
    for c in range(3):
        dp_l = jnp.sum(v_l_new[c], axis=0)
        ca, cb, cc_debye, cc_lorentz = mixed_e_component_coeffs(
            debye_coeffs, lorentz_coeffs, c, dt)
        e_c = (
            ca * e_old[c]
            + cb * curls[c]
            + jnp.sum(cc_debye * p_d[c], axis=0)
            - cc_lorentz * dp_l
        ).astype(_fdtype)
        e_new.append(e_c)
        beta_c = per_component(debye_coeffs.beta, "beta")[c]
        p_d_new.append((debye_coeffs.alpha * p_d[c]
                        + beta_c * (e_c[None] + e_old[c][None])
                        ).astype(_dpdtype))
    ex_new, ey_new, ez_new = e_new

    new_fdtd = state._replace(
        ex=ex_new,
        ey=ey_new,
        ez=ez_new,
        step=state.step + 1,
    )
    new_debye = DebyeState(px=p_d_new[0], py=p_d_new[1], pz=p_d_new[2])
    new_lorentz = LorentzState(
        px=px_l_new,
        py=py_l_new,
        pz=pz_l_new,
        vx=v_l_new[0],
        vy=v_l_new[1],
        vz=v_l_new[2],
    )

    return new_fdtd, new_debye, new_lorentz


class _SimSetup(NamedTuple):
    """Shared setup artefacts returned by ``_build_step_setup``.

    ``ctx_kwargs`` is a dict of ``_StepContext`` fields that are identical
    between the two drivers.  Each driver extends / overrides it with its
    own fields before passing to ``_StepContext(**ctx_kwargs, **overrides)``.
    """
    carry_init: dict
    ctx_kwargs: dict
    src_meta: list
    src_carried: tuple
    mag_src_meta: list
    prb_meta: list
    dft_meta: tuple
    waveguide_meta: tuple
    wire_sparam_meta: tuple
    lumped_sparam_meta: tuple
    rlc_meta: tuple
    wire_refplane_meta: tuple
    flux_meta_8: tuple
    flux_meta_11: tuple
    dt: float
    dx: float
    periodic: tuple
    pec_axes: str
    pec_faces: frozenset

    def with_arrays_moved(self, move):
        """This setup with the arrays the loop reads moved to its device."""
        return self._replace(carry_init=move(self.carry_init), ctx_kwargs=move(self.ctx_kwargs))


def _resolve_design_occupancy(
    spec: "DesignOccupancySpec",
    *,
    grid,
    periodic,
    pec_occupancy,
    field_dtype,
) -> "_DesignOccupancyKeep":
    """Check an occupancy design box against this run, then build ``1 - M``.

    Far fewer fences than :func:`resolve_design_box`, and the reason is
    physical: the occupancy scaling is a pure multiply applied AFTER the E
    update and the absorber, and it reads no material array. Whatever the E
    update was — dispersive, anisotropic, fourth-order — the step arrives at
    this slot with the same field on both formulations, so the window redo
    reproduces the grid-wide call. What it does need is that no cell outside
    the window can see the design occupancy, which is the shift reach
    :func:`pec_occupancy_box_keep` owns (and why it refuses periodic axes).
    """
    from rfx.boundaries.pec import pec_occupancy_box_keep

    bounds, box_shape = design_box_bounds(spec.bounds, grid)
    occ = jnp.asarray(spec.occupancy)
    if tuple(occ.shape) != box_shape:
        raise ValueError(
            f"design occupancy has shape {tuple(occ.shape)} but the design "
            f"box {bounds} realizes {box_shape} cells.")
    write, keep = pec_occupancy_box_keep(
        bounds, occ, shape=tuple(grid.shape), dtype=field_dtype,
        pec_occupancy=pec_occupancy, periodic=periodic)
    return _DesignOccupancyKeep(write=write, keep=keep)


def _admit_lumped_rlc(materials, pec_edge_masks, use_conformal, use_aniso_inv,
                      aniso_inv_eps_smooth, lumped_rlc_admission):
    tensor = materials.components.tensor
    aniso_inv_eps = tensor.inv_eps if tensor else None
    conformal_zero_masks = (tuple(w == 0.0 for w in tensor.conformal_weights)
                            if use_conformal and not use_aniso_inv else None)
    if lumped_rlc_admission is not None and (use_conformal or
            (use_aniso_inv and not aniso_inv_eps_smooth)):
        from rfx.boundaries.pec import PEC_INV_THRESHOLD
        from rfx.model.source_admission import refuse_shorted_lumped_rlc_applied
        sim, conductors = lumped_rlc_admission
        with jax.ensure_compile_time_eval():
            frozen_masks = (tuple(inv < PEC_INV_THRESHOLD for inv in aniso_inv_eps)
                            if use_aniso_inv else None)
            refuse_shorted_lumped_rlc_applied(
                sim, conductors, hard_edges=pec_edge_masks,
                conformal_zero_masks=conformal_zero_masks, frozen_masks=frozen_masks)


@on_target_device(
    'materials', 'waveguide_ports', 'flux_monitors', 'sources', 'mag_sources', 'probes',
    'dft_planes', 'debye', 'lorentz', 'tfsf', 'ntff', 'current_moments', 'aniso_eps',
    'aniso_inv_eps', 'pec_mask', 'pec_sheets', 'pec_wires', 'pec_edge_masks',
    'pec_occupancy', 'conformal_weights', 'wire_port_sparams', 'lumped_port_sparams',
    'wire_refplane_sparams', 'lumped_rlc', 'kerr_chi3', 'sheet_impedance',
    'design_box', 'design_occupancy', commit=('materials',))
def _build_step_setup(
    grid: "Grid",
    materials: "MaterialArrays",
    *,
    boundary: str,
    cpml_axes: str,
    pec_axes: "str | None",
    periodic: "tuple | None",
    debye: "tuple | None",
    lorentz: "tuple | None",
    tfsf: "tuple | None",
    _feature_tfsf: bool = False,
    sources: list,
    probes: list,
    dft_planes: list,
    flux_monitors: list,
    waveguide_ports: list,
    ntff: object,
    aniso_eps: "tuple | None",
    aniso_inv_eps: "tuple | None",
    aniso_inv_eps_smooth: bool,
    subpixel_smoothing: object = False,
    pec_mask: object,
    pec_sheets: object,
    pec_wires: object,
    pec_edge_masks: object,
    pec_occupancy: object,
    conformal_weights: "tuple | None",
    wire_port_sparams: list,
    lumped_port_sparams: list,
    lumped_rlc: list,
    kerr_chi3: "object | None",
    field_dtype: object,
    mag_sources: list,
    stencil_order: int = 2,
    wire_refplane_sparams: "list | None" = None,
    sheet_impedance: "object | None" = None,
    design_box: "DesignBoxSpec | None" = None,
    design_occupancy: "DesignOccupancySpec | None" = None,
    gradient: str = "autodiff",
    current_moments: "object | None" = None,
    measurement=None,
) -> "_SimSetup":
    """Build the shared setup artefacts used by both ``run`` and ``run_until_decay``.

    Returns a ``_SimSetup`` NamedTuple. Each driver extends ``ctx_kwargs``
    with its own driver-specific ``_StepContext`` fields before constructing
    the context.
    """
    if getattr(grid, "dz", None) is not None:
        from rfx.errors import RfxUnsupported
        raise RfxUnsupported(
            "the uniform Yee loop (rfx.run, rfx.run_until_decay and the low-level "
            "waveguide extractors) steps a uniform Grid only; it was given a "
            f"{type(grid).__name__}, whose cells it would step with the scalar "
            "dx. Step a non-uniform grid with rfx.run_nonuniform for a fixed number of "
            "steps or rfx.nonuniform.run_nonuniform_until_decay to stop on decay, or "
            "declare it on a Simulation, which dispatches to the graded update.")
    dt = uniform_step_dt(grid, stencil_order)
    dx = grid.dx
    periodic = resolve_periodic(grid, periodic)
    from rfx.model.pole_stability import judge_prebuilt_poles
    from rfx.materials.lorentz import pole_sets_judged
    if lorentz is not None and not pole_sets_judged(lorentz[0]):
        judge_prebuilt_poles(grid, lorentz, debye, periodic=periodic, mu_r=materials.mu_r)

    from rfx.model.materials import with_components
    from rfx.model.tensor_operands import TensorOperands, step_tensor
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    from rfx.model.overrides import admit_component_step
    tensor = step_tensor(materials, TensorOperands.of(
        aniso_eps, aniso_inv_eps, conformal_weights, aniso_inv_eps_smooth))
    admit_component_step(materials, tensor=tensor, design_box=design_box, tfsf=tfsf,
                         waveguide_ports=waveguide_ports, current_moments=current_moments,
                         sheet_impedance=sheet_impedance, measurement=measurement, boundary=boundary,
                         kerr_chi3=kerr_chi3, subpixel_smoothing=subpixel_smoothing,
                         design_occupancy=design_occupancy, gradient=gradient)
    materials = with_components(materials, grid, periodic=periodic,
        high_wall=unpadded_high_walls(grid), tensor=tensor)
    from rfx.model.wall_loss import hold_inner_field
    materials = hold_inner_field(materials, sheet_impedance)
    tensor = materials.components.tensor
    if tensor is not None and (debye is not None or lorentz is not None):
        from rfx.errors import RfxUnsupported
        raise RfxUnsupported(
            "Debye or Lorentz poles cannot be combined with a permittivity tensor: "
            "the dispersive electric-field update does not use the tensor. "
            "Use a material without poles, or no permittivity tensor.")
    aniso_eps, aniso_inv_eps = (tensor.eps, tensor.inv_eps) if tensor else (None, None)
    conformal_weights = tensor.conformal_weights if tensor else None
    aniso_inv_eps_smooth = tensor.inv_eps_smooth if tensor else False
    from rfx.sources.wire_radius import require_radius_update
    require_radius_update(
        materials, lane="uniform Yee with UPML, Kerr, higher-order or design-box updates",
        debye=debye, lorentz=lorentz,
        unsupported=(boundary == "upml"
                     or stencil_order != 2 or design_box is not None
                     or design_occupancy is not None or kerr_chi3 is not None))
    cpml_axes = drop_periodic_axes(cpml_axes, periodic)
    _pec_faces_frozen, _pmc_faces_frozen = resolve_wall_faces(
        grid, periodic, pec_axes)
    use_pec_faces = bool(_pec_faces_frozen)
    use_pmc_faces = bool(_pmc_faces_frozen)
    pec_axes = "".join(
        a for a in "xyz"
        if f"{a}_lo" in _pec_faces_frozen and f"{a}_hi" in _pec_faces_frozen)

    use_cpml = boundary == "cpml" and grid.cpml_layers > 0
    use_upml = boundary == "upml" and grid.cpml_layers > 0
    use_debye = debye is not None
    use_lorentz = lorentz is not None
    use_tfsf = tfsf is not None
    runner_ntff, runner_moments = ntff, current_moments
    if measurement is not None:
        from rfx.measurement.accumulators import (
            plan_monitor_objects, validate_monitor_presence, validate_monitor_carries,
        )
        ntff, current_moments = plan_monitor_objects(measurement, grid)
        validate_monitor_presence((ntff, current_moments), (runner_ntff, runner_moments))
    use_ntff = ntff is not None
    use_current_moments = current_moments is not None
    use_dft_planes = len(dft_planes) > 0
    use_flux_monitors = len(flux_monitors) > 0
    use_waveguide_ports = len(waveguide_ports) > 0
    pec_sheets = tuple(pec_sheets or ())
    pec_wires = tuple(pec_wires or ())
    if pec_edge_masks is None and (
            pec_mask is not None or pec_sheets or pec_wires):
        pec_edge_masks = realized_pec_edge_masks(
            pec_mask, sheets=pec_sheets, wires=pec_wires, periodic=periodic)
    use_pec_edges = pec_edge_masks is not None
    use_pec_occupancy = pec_occupancy is not None
    pec_static_edge_masks = None
    if use_pec_occupancy and (pec_sheets or pec_wires):
        pec_static_edge_masks = realized_pec_edge_masks(
            None, sheets=pec_sheets, wires=pec_wires, periodic=periodic)
        if pec_edge_masks is not None:
            pec_static_edge_masks = tuple(
                s & m for s, m in zip(pec_static_edge_masks, pec_edge_masks))
    use_conformal = conformal_weights is not None
    use_aniso_inv = aniso_inv_eps is not None
    if use_pec_edges and use_aniso_inv and not aniso_inv_eps_smooth:
        pec_edge_masks = kottke_fenced_edge_masks(
            pec_edge_masks, aniso_inv_eps,
            sheets=pec_sheets, wires=pec_wires, periodic=periodic)
    from rfx.model.node_pec import restrict_node_pec
    materials = restrict_node_pec(materials, pec_edge_masks, _pec_faces_frozen)
    tensor = materials.components.tensor
    use_wire_sparams = len(wire_port_sparams) > 0
    use_lumped_sparams = len(lumped_port_sparams) > 0
    wire_refplane_sparams = wire_refplane_sparams or []
    use_wire_refplanes = len(wire_refplane_sparams) > 0
    use_lumped_rlc = len(lumped_rlc) > 0
    use_kerr = kerr_chi3 is not None

    from rfx.boundaries.setup import oblique_bloch
    _oblique_bloch = oblique_bloch(tfsf, use_ntff=use_ntff,
                                 aniso_eps=aniso_eps, aniso_inv_eps=aniso_inv_eps,
                                 conformal_weights=conformal_weights,
                                 aniso_inv_eps_smooth=aniso_inv_eps_smooth,
                                 subpixel_smoothing=subpixel_smoothing,
                                 node_smoothing=tensor is not None and tensor.node_smoothing is not None,
                                 pec_present=use_pec_edges or use_pec_occupancy,
                                 use_upml=use_upml, use_kerr=use_kerr)

    from rfx.boundaries.tfsf import admit_setup
    waveguide_ports = admit_setup(grid=grid, tfsf=tfsf, materials=materials, waveguide_ports=waveguide_ports,
                ntff=ntff if use_ntff else None, periodic=periodic, feature_owned=_feature_tfsf,
                updates=dict(debye=debye, lorentz=lorentz, aniso_eps=aniso_eps,
                             aniso_inv_eps=aniso_inv_eps, pec_mask=pec_mask, pec_edge_masks=pec_edge_masks,
                             pec_sheets=pec_sheets, pec_wires=pec_wires,
                             pec_occupancy=pec_occupancy, conformal_weights=conformal_weights,
                             sheet_impedance=sheet_impedance, kerr_chi3=kerr_chi3,
                             design_box=design_box, design_occupancy=design_occupancy),
                localized=(("sources", sources), ("mag_sources", mag_sources),
                           ("waveguide_ports", waveguide_ports), ("wire_port_sparams", wire_port_sparams),
                           ("lumped_port_sparams", lumped_port_sparams), ("lumped_rlc", lumped_rlc)))

    if stencil_order not in (2, 4):
        raise ValueError(f"stencil_order must be 2 or 4, got {stencil_order}")
    if stencil_order == 4:
        _unsupported = []
        if use_cpml:
            _unsupported.append("boundary='cpml'")
        if use_upml:
            _unsupported.append("boundary='upml'")
        if use_debye:
            _unsupported.append("debye dispersion")
        if use_lorentz:
            _unsupported.append("lorentz dispersion")
        if aniso_eps is not None:
            _unsupported.append("aniso_eps (subpixel/anisotropic eps)")
        if aniso_inv_eps is not None:
            _unsupported.append("aniso_inv_eps (Kottke inverse-eps tensor)")
        if use_conformal:
            _unsupported.append("conformal PEC")
        if use_kerr:
            _unsupported.append("Kerr nonlinearity")
        if _unsupported:
            raise NotImplementedError(
                "stencil_order=4 is only supported on the plain uniform "
                "Cartesian vacuum/dielectric path (pec/periodic boundary, "
                "default solver, no dispersion/anisotropy/conformal/Kerr). "
                "Unsupported feature(s) present: " + ", ".join(_unsupported)
                + ". Use stencil_order=2 (the default) for these."
            )

    apply_cpml_h = apply_cpml_e = None
    apply_upml_h = apply_upml_e = None
    cpml_params = None
    upml_coeffs = None
    apply_tfsf_h = apply_tfsf_e = None
    update_tfsf_1d_h = update_tfsf_1d_e = None
    update_tfsf_2d_h = update_tfsf_2d_e = None
    _tfsf_is_2d = False
    tfsf_cfg = None
    _bloch = None
    measurement_phase = None
    init_ntff_data_fn = accumulate_ntff_fn = None
    update_rlc_elements: Any = None
    debye_coeffs = lorentz_coeffs = None

    _field_dtype = field_dtype if field_dtype is not None else jnp.float32
    if _oblique_bloch:
        _field_dtype = jnp.complex64
    _terminal_preparation = active_terminal_preparation()
    if _terminal_preparation is not None:
        materials = with_edge_keep(materials, pec_occupancy, dtype=_field_dtype,
            periodic=periodic, sheet_edge_masks=pec_static_edge_masks)
        from rfx.model.pole_stability import refuse_subluminal_cells
        refuse_subluminal_cells(materials, grid, dt, periodic=periodic,
            design_box=design_box, stencil_order=stencil_order,
            conservative='conformal' if getattr(grid, '_courant_conformal_floor', False) else None)
        _admit_lumped_rlc(materials, pec_edge_masks, use_conformal, use_aniso_inv,
            aniso_inv_eps_smooth, getattr(lumped_rlc, 'admission', None))
        _terminal_preparation.complete(grid, materials, pec_edge_masks, _pec_faces_frozen)
    fdtd = init_state(grid.shape, field_dtype=_field_dtype)
    materials = with_edge_keep(materials, pec_occupancy, dtype=fdtd.ex.dtype,
        periodic=periodic, sheet_edge_masks=pec_static_edge_masks)
    carry_init: dict = {"fdtd": fdtd}

    if use_cpml:
        from rfx.boundaries.cpml import init_cpml
        from rfx.boundaries.cpml import apply_cpml_e, apply_cpml_h
        cpml_params, cpml_state = init_cpml(grid, field_dtype=_field_dtype)
        from rfx.stepping.graded_precision import field_operands
        cpml_params = field_operands(cpml_params, _field_dtype)
        carry_init["cpml"] = cpml_state
    elif use_upml:
        if use_kerr:
            from rfx.boundaries.setup import refuse_kerr_in_upml
            refuse_kerr_in_upml(kerr_chi3, grid, cpml_axes)
        from rfx.boundaries.upml import init_upml
        from rfx.boundaries.upml import apply_upml_e, apply_upml_h
        upml_coeffs = init_upml(grid, materials, axes=cpml_axes,
                                aniso_eps=aniso_eps, periodic=periodic)

    if use_debye:
        debye_coeffs, debye_state = debye
        if _oblique_bloch:
            debye_state = jax.tree.map(
                lambda leaf: leaf.astype(jnp.promote_types(leaf.dtype, _field_dtype)), debye_state)
        carry_init["debye"] = debye_state

    if use_lorentz:
        lorentz_coeffs, lorentz_state = lorentz
        if _oblique_bloch:
            lorentz_state = jax.tree.map(
                lambda leaf: leaf.astype(jnp.promote_types(leaf.dtype, _field_dtype)), lorentz_state)
        carry_init["lorentz"] = lorentz_state

    if use_tfsf:
        from rfx.sources.tfsf import update_tfsf_1d_e, update_tfsf_1d_h, is_tfsf_2d, prepare_tfsf_for_scan
        from rfx.stepping.tfsf import apply_tfsf_e, apply_tfsf_h
        tfsf_cfg, tfsf_state = prepare_tfsf_for_scan(tfsf, dx, dt)
        carry_init["tfsf"] = tfsf_state
        _tfsf_is_2d = is_tfsf_2d(tfsf_cfg)
        if _tfsf_is_2d:
            from rfx.sources.tfsf_2d import update_tfsf_2d_h, update_tfsf_2d_e
            from rfx.stepping.tfsf_2d import bloch_phase_tuple
            from rfx.measurement.oblique import oblique_phase
            _bloch = bloch_phase_tuple(tfsf_cfg, grid.dx)
            measurement_phase = oblique_phase(tfsf_cfg, grid)

    if use_ntff:
        from rfx.farfield import init_ntff_data as _init_ntff_data
        from rfx.farfield import accumulate_ntff as _accumulate_ntff
        init_ntff_data_fn = _init_ntff_data
        accumulate_ntff_fn = _accumulate_ntff
        carry_init["ntff"] = _init_ntff_data(runner_ntff, field_dtype=_field_dtype)

    accumulate_current_moments_fn = None
    if use_current_moments:
        from rfx.current_moments import (
            accumulate_current_moments as _accumulate_cm,
            init_current_moment_data as _init_cm,
        )
        accumulate_current_moments_fn = _accumulate_cm
        carry_init["current_moments"] = _init_cm(
            runner_moments, field_dtype=_field_dtype)

    if measurement is not None:
        validate_monitor_carries(ntff, current_moments, carry_init)

    if use_dft_planes:
        carry_init["dft_planes"] = plane_carry(dft_planes)

    if use_waveguide_ports:
        carry_init["waveguide_port_accs"] = tuple(
            (
                cfg.v_probe_t,
                cfg.v_ref_t,
                cfg.i_probe_t,
                cfg.i_ref_t,
                cfg.v_inc_t,
                cfg.n_steps_recorded,
            )
            for cfg in waveguide_ports
        )

    _sparam_acc_dtype = jnp.result_type(jnp.complex64, jnp.float64)

    wire_sparam_meta: tuple = ()
    if use_wire_sparams:
        carry_init["wire_sparam_accs"] = tuple(
            (
                jnp.zeros(len(wp.freqs), dtype=_sparam_acc_dtype),
                jnp.zeros(len(wp.freqs), dtype=_sparam_acc_dtype),
                jnp.zeros(len(wp.freqs), dtype=_sparam_acc_dtype),
                jnp.zeros(len(wp.freqs), dtype=_sparam_acc_dtype),
                jnp.zeros(len(wp.freqs), dtype=_sparam_acc_dtype),
            )
            for wp in wire_port_sparams
        )
        carry_init["_wire_sparam_comp"] = jax.tree.map(jnp.zeros_like, carry_init["wire_sparam_accs"])
        wire_sparam_meta = tuple(wire_port_sparams)

    wire_refplane_meta: tuple = ()
    if use_wire_refplanes:
        carry_init["wire_refplane_accs"] = tuple(
            (
                jnp.zeros(len(rp.freqs), dtype=_sparam_acc_dtype),
                jnp.zeros(len(rp.freqs), dtype=_sparam_acc_dtype),
                jnp.zeros(len(rp.freqs), dtype=_sparam_acc_dtype),
            )
            for rp in wire_refplane_sparams
        )
        carry_init["_wire_refplane_comp"] = jax.tree.map(jnp.zeros_like, carry_init["wire_refplane_accs"])
        wire_refplane_meta = tuple(wire_refplane_sparams)

    lumped_sparam_meta: tuple = ()
    if use_lumped_sparams:
        carry_init["lumped_sparam_accs"] = tuple(
            (
                jnp.zeros(len(lp.freqs), dtype=_sparam_acc_dtype),
                jnp.zeros(len(lp.freqs), dtype=_sparam_acc_dtype),
                jnp.zeros(len(lp.freqs), dtype=_sparam_acc_dtype),
            )
            for lp in lumped_port_sparams
        )
        carry_init["_lumped_sparam_comp"] = jax.tree.map(jnp.zeros_like, carry_init["lumped_sparam_accs"])
        lumped_sparam_meta = tuple(lumped_port_sparams)

    flux_meta_8: tuple = ()
    flux_meta_11: tuple = ()
    if use_flux_monitors:
        from rfx.measurement.accumulators import flux_metadata
        flux_meta_8 = flux_metadata(flux_monitors, window=False, phase=measurement_phase)
        flux_meta_11 = flux_metadata(flux_monitors, window=True, phase=measurement_phase)
        carry_init["flux_monitors"] = flux_carry(flux_monitors)

    rlc_meta: tuple = ()
    rlc_columns = None
    if use_lumped_rlc:
        from rfx.lumped import init_rlc_state, rlc_carry_dtype
        from rfx.stepping.lumped import element_columns, update_rlc_elements
        _rlc_dtype = rlc_carry_dtype(lumped_rlc, _field_dtype)
        carry_init["rlc_states"] = tuple(
            init_rlc_state(dtype=_rlc_dtype) for _ in lumped_rlc)
        rlc_meta = tuple(lumped_rlc)
        if not (use_debye or use_lorentz):
            rlc_columns = element_columns(rlc_meta, materials, dt, periodic=periodic,
                                          boundary=CurlBoundary(_pec_faces_frozen, _pmc_faces_frozen, periodic))
    src_carried: tuple = ()
    if not (use_debye or use_lorentz):
        from rfx.stepping.lumped import coupled_drive_columns
        src_carried = coupled_drive_columns(sources, materials, dt, periodic=periodic, grid=grid,
                                    boundary=CurlBoundary(_pec_faces_frozen, _pmc_faces_frozen, periodic))

    kerr_strength = kerr_scale = kerr_falling = None
    if use_kerr:
        from rfx.materials.nonlinear import refuse_complex_chi3
        from rfx.stepping.kerr import edge_chi3, edge_strength, falling_edges, free_edge_scale, refuse_solved_elements
        refuse_complex_chi3(kerr_chi3, "kerr_chi3")
        if not jnp.issubdtype(jnp.result_type(kerr_chi3), jnp.floating):
            kerr_chi3 = jnp.asarray(kerr_chi3, dtype=_field_dtype)
        kerr_sheet = None
        if sheet_impedance is not None:
            from rfx.materials.thin_conductor import sheet_edge_coeffs
            kerr_sheet = sheet_edge_coeffs(sheet_impedance, materials.components, dt)
        kerr_scale = free_edge_scale(conformal_weights)
        kerr_materials = materials if not use_upml else materials._replace(
            components=replace(materials.components, source_upml=True))
        kerr_strength = edge_strength(kerr_materials, dt, grid=grid, periodic=periodic, dtype=kerr_chi3.dtype,
                                      scale=kerr_scale, sheet=sheet_impedance, sheet_coeffs=kerr_sheet)
        if rlc_meta:
            refuse_solved_elements(edge_chi3(jnp.abs(kerr_chi3), grid=grid, periodic=periodic), rlc_meta)
        kerr_falling = falling_edges(kerr_chi3, grid=grid, periodic=periodic)
        carry_init["kerr"] = tuple(jnp.zeros(grid.shape, _field_dtype) for _ in range(3))

    from rfx.model.floquet_source import admit_planes, driven_edges, plane_columns
    admit_planes(sources, grid, periodic, _pec_faces_frozen, pec_edge_masks,
                 materials.edge_keep, aniso_inv_eps, conformal_weights)
    src_carried += plane_columns(sources, grid.shape, materials.edge_keep)
    src_meta = [(s.i, s.j, s.k, s.component) for s in sources]
    mag_src_meta = [(s.i, s.j, s.k, s.component) for s in mag_sources]
    prb_meta = [(p.i, p.j, p.k, p.component) for p in probes]
    from rfx.measurement.accumulators import plane_metadata
    dft_meta = plane_metadata(dft_planes, phase=measurement_phase)
    if measurement is not None:
        from rfx.measurement.accumulators import plan_accumulator_meta
        dft_meta, flux_meta_11 = plan_accumulator_meta(
            measurement, _field_dtype, grid=grid, dft_planes=dft_planes, flux_monitors=flux_monitors,
            phase=measurement_phase)
        flux_meta_8 = tuple(meta[:8] + meta[11:] for meta in flux_meta_11)
    waveguide_meta = tuple(waveguide_ports)

    design_box_coeffs = None
    if design_box is not None:
        design_box_coeffs = _resolve_small_loss_design_box(
            design_box,
            grid=grid,
            materials=materials,
            dt=dt,
            periodic=periodic,
            use_cpml=use_cpml,
            use_upml=use_upml,
            cpml_axes=cpml_axes,
            use_debye=use_debye,
            use_lorentz=use_lorentz,
            use_kerr=use_kerr,
            aniso_eps=aniso_eps,
            aniso_inv_eps=aniso_inv_eps,
            stencil_order=stencil_order,
            bloch=_bloch,
            sheet_impedance=sheet_impedance,
            cell_metas=(
                ("source", driven_edges(sources, grid.shape)),
                ("magnetic source", [(s.i, s.j, s.k) for s in mag_sources]),
                ("lumped port", [(p.i, p.j, p.k, p.component)
                                 for p in lumped_sparam_meta]),
                ("wire port", [
                    (*cell, p.component)
                    for p in wire_sparam_meta
                    for cell in (tuple(p.live_cells)
                                 or ((p.mid_i, p.mid_j, p.mid_k),))
                ]),
                ("lumped RLC element", [(m.i, m.j, m.k) for m in rlc_meta]),
            ),
        )

    from rfx.model.pole_stability import refuse_subluminal_cells
    refuse_subluminal_cells(materials, grid, dt, periodic=periodic,
        design_box=design_box, stencil_order=stencil_order,
        conservative='conformal' if getattr(grid, '_courant_conformal_floor', False) else None)

    design_occupancy_keep = None
    if design_occupancy is not None:
        design_occupancy_keep = _resolve_design_occupancy(
            design_occupancy,
            grid=grid,
            periodic=periodic,
            pec_occupancy=pec_occupancy,
            field_dtype=_field_dtype,
        )

    ctx_kwargs: dict = dict(
        grid=grid,
        materials=materials,
        dt=dt,
        dx=dx,
        periodic=periodic,
        pec_axes=pec_axes,
        stencil_order=stencil_order,
        use_upml=use_upml,
        use_cpml=use_cpml,
        use_tfsf=use_tfsf,
        use_debye=use_debye,
        use_lorentz=use_lorentz,
        use_ntff=use_ntff,
        use_current_moments=use_current_moments,
        current_moments=current_moments,
        use_dft_planes=use_dft_planes,
        use_flux_monitors=use_flux_monitors,
        use_waveguide_ports=use_waveguide_ports,
        use_pec_faces=use_pec_faces,
        use_pmc_faces=use_pmc_faces,
        use_aniso_inv=use_aniso_inv,
        aniso_inv_eps_smooth=aniso_inv_eps_smooth,
        use_pec_edges=use_pec_edges,
        use_pec_occupancy=use_pec_occupancy,
        use_conformal=use_conformal,
        use_wire_sparams=use_wire_sparams,
        use_lumped_sparams=use_lumped_sparams,
        use_wire_refplanes=use_wire_refplanes,
        use_lumped_rlc=use_lumped_rlc,
        use_kerr=use_kerr,
        use_sheet_impedance=sheet_impedance is not None,
        sheet_impedance=sheet_impedance,
        use_design_box=design_box_coeffs is not None,
        design_box=design_box_coeffs,
        use_design_occupancy=design_occupancy_keep is not None,
        design_occupancy=design_occupancy_keep,
        cpml_params=cpml_params,
        cpml_axes=cpml_axes,
        upml_coeffs=upml_coeffs,
        tfsf_cfg=tfsf_cfg,
        tfsf_is_2d=_tfsf_is_2d,
        bloch=_bloch,
        debye_coeffs=debye_coeffs,
        lorentz_coeffs=lorentz_coeffs,
        pec_edge_masks=pec_edge_masks,
        pec_static_edge_masks=pec_static_edge_masks,
        kerr_chi3=kerr_chi3 if use_kerr else None,
        kerr_strength=kerr_strength,
        kerr_scale=kerr_scale,
        kerr_falling=kerr_falling,
        ntff=ntff,
        pec_faces_frozen=_pec_faces_frozen - getattr(sheet_impedance, "wall_faces", frozenset()),
        wall_loss_faces=getattr(sheet_impedance, "wall_faces", frozenset()),
        pmc_faces_frozen=_pmc_faces_frozen,
        curl_boundary=CurlBoundary(_pec_faces_frozen, _pmc_faces_frozen, periodic),
        prb_meta=tuple(prb_meta),
        dft_meta=dft_meta,
        waveguide_meta=waveguide_meta,
        wire_sparam_meta=wire_sparam_meta,
        lumped_sparam_meta=lumped_sparam_meta,
        wire_refplane_meta=wire_refplane_meta,
        rlc_meta=rlc_meta,
        apply_cpml_h=apply_cpml_h,
        apply_cpml_e=apply_cpml_e,
        apply_upml_h=apply_upml_h,
        apply_upml_e=apply_upml_e,
        apply_tfsf_h=apply_tfsf_h,
        apply_tfsf_e=apply_tfsf_e,
        update_tfsf_1d_h=update_tfsf_1d_h,
        update_tfsf_1d_e=update_tfsf_1d_e,
        update_tfsf_2d_h=update_tfsf_2d_h if _tfsf_is_2d else None,
        update_tfsf_2d_e=update_tfsf_2d_e if _tfsf_is_2d else None,
        init_ntff_data=init_ntff_data_fn,
        accumulate_ntff=accumulate_ntff_fn,
        accumulate_current_moments=accumulate_current_moments_fn,
        update_rlc_elements=partial(update_rlc_elements, columns=rlc_columns) if use_lumped_rlc else None,
    )

    lumped_rlc_admission = getattr(lumped_rlc, 'admission', None)
    if lumped_rlc_admission is not None:
        _admit_lumped_rlc(materials, pec_edge_masks, use_conformal, use_aniso_inv,
                          aniso_inv_eps_smooth, lumped_rlc_admission)
        setattr(lumped_rlc, "admission", None)

    return _SimSetup(
        carry_init=carry_init,
        ctx_kwargs=ctx_kwargs,
        src_meta=src_meta,
        src_carried=src_carried,
        mag_src_meta=mag_src_meta,
        prb_meta=prb_meta,
        dft_meta=dft_meta,
        waveguide_meta=waveguide_meta,
        wire_sparam_meta=wire_sparam_meta,
        lumped_sparam_meta=lumped_sparam_meta,
        rlc_meta=rlc_meta,
        wire_refplane_meta=wire_refplane_meta,
        flux_meta_8=flux_meta_8,
        flux_meta_11=flux_meta_11,
        dt=dt,
        dx=dx,
        periodic=periodic,
        pec_axes=pec_axes,
        pec_faces=_pec_faces_frozen,
    )


def make_core_step(ctx: _StepContext, invariants: dict | None = None,
                   *, design_hook=None, hooks=None, measurement=None, dtype=None,
                   lumped_rlc_admission=None):
    """Compose the uniform step; retain the runner and adjoint call signatures.

    Returns ``core_step(carry, step_idx, src_vals, mag_src_vals)`` yielding
    ``(new_carry, probe_out, extras)``. The design callback attaches immediately
    after the E update; optional hook attachments use the transient uniform frame.
    An attached ``measurement`` plan supplies the probe and port tables.
    """
    from rfx.stepping.uniform import make_uniform_step
    if invariants is None:
        admission_kwargs = ({} if lumped_rlc_admission is None else
                            {"lumped_rlc_admission": lumped_rlc_admission})
        invariants = (core_step_invariants(ctx, **admission_kwargs) if measurement is None else
                      core_step_invariants(ctx, measurement=measurement, dtype=dtype,
                                           **admission_kwargs))
    return make_uniform_step(invariants["ctx"], invariants,
                             design_hook=design_hook, hooks=hooks)


@on_target_device('ctx.materials', 'ctx.waveguide_meta', 'ctx.flux_meta', 'ctx.cpml_params')
def core_step_invariants(ctx: _StepContext, *, measurement=None, dtype=None,
                         lumped_rlc_admission=None) -> dict:
    """What :func:`make_core_step`'s kernel reads besides its arguments.

    ``ctx`` itself plus arrays derived from it once, before the loop: the
    CPML permittivity, sheet coefficients and boolean conformal zero masks. A jitted
    caller passes the per-cell arrays in this dict as an argument
    (:func:`rfx.core.jax_utils.split_loop_invariants`) and hands the rebuilt
    dict to ``make_core_step(ctx, invariants=...)`` inside the trace, so they
    are not compiled into the program as grid-sized constants.
    With an attached ``measurement`` plan, the probe and port tables are
    compiled from its owners once here, in ``dtype``, before the loop.
    """
    from rfx.model.materials import with_components
    ctx = replace(ctx, materials=with_components(ctx.materials, ctx.grid, periodic=ctx.periodic))
    materials = ctx.materials
    tensor = materials.components.tensor
    aniso_eps, aniso_inv_eps = (tensor.eps, tensor.inv_eps) if tensor else (None, None)
    conformal_zero_masks = None
    if ctx.use_conformal and not ctx.use_aniso_inv:
        conformal_zero_masks = tuple(w == 0.0 for w in tensor.conformal_weights)

    _admit_lumped_rlc(materials, ctx.pec_edge_masks, ctx.use_conformal,
                      ctx.use_aniso_inv, ctx.aniso_inv_eps_smooth, lumped_rlc_admission)

    from rfx.model.materials import edge_inverse_permittivity
    dispersive = ctx.use_debye or ctx.use_lorentz
    cpml_inv_eps_r = edge_inverse_permittivity(materials, dispersive=dispersive) if ctx.use_cpml else None

    _sheet_coeffs = None
    if ctx.use_sheet_impedance:
        from rfx.materials.thin_conductor import sheet_edge_coeffs, sheet_meets_absorber
        from rfx.measurement.decay import field_axes
        from rfx.stepping.conductors import sheet_step_masks
        _sheet_coeffs = sheet_edge_coeffs(
            ctx.sheet_impedance, materials.components, ctx.dt,
            added=(ctx.use_tfsf or ctx.use_waveguide_ports or ctx.use_cpml
                   and sheet_meets_absorber(ctx.sheet_impedance, ctx.grid, ctx.cpml_axes)),
            electric=field_axes(ctx.grid)[0] if getattr(ctx.grid, "is_2d", False) else (0, 1, 2))
        ctx = replace(ctx, sheet_impedance=sheet_step_masks(ctx.sheet_impedance))
    from rfx.stepping.absorber import cpml_context
    ctx, e_loss = cpml_context(ctx)
    from rfx.boundaries.pmc import high_face_row_factors, magnetic_update_factors
    magnetic_factors = magnetic_update_factors(ctx.pmc_faces_frozen, ctx.grid.shape, ctx.periodic)
    invariants = {"magnetic_factors": magnetic_factors, "ctx": ctx, "cpml_inv_eps_r": cpml_inv_eps_r,
                  "sheet_coeffs": _sheet_coeffs, "e_loss": e_loss,
                  "conformal_zero_masks": conformal_zero_masks}
    invariants["h_row_factors"] = high_face_row_factors(ctx.grid.shape, ctx.periodic)
    if measurement is not None:
        from rfx.measurement.projector import plan_tables
        from rfx.measurement.time_records import uniform_specs
        specs = uniform_specs(ctx)
        tables = plan_tables(measurement, n_probes=len(ctx.prb_meta), port_specs=specs, dtype=dtype)
        if tables['coax_table'].n_channels:
            invariants.update(coax_table=tables['coax_table'], coax_freqs=tables['coax_freqs'])
        invariants.update({key: tables[key] for key, used in
                           (('probe_table', ctx.prb_meta), ('port_table', specs)) if used})
    if ctx.use_waveguide_ports:
        from rfx.measurement.waveguide_records import compile_waveguide_table
        invariants['waveguide_table'] = compile_waveguide_table(
            ctx.grid, ctx.waveguide_meta, measurement=measurement,
            dtype=dtype or ctx.waveguide_meta[0].v_probe_t.dtype)
    if ctx.pad_plan is not None:
        from rfx.stepping.vector_pad import pad_invariants
        invariants = pad_invariants(invariants, ctx.pad_plan)
    return invariants
