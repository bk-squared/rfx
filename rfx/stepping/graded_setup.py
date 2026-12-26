"""Setup and dispersive update for the graded time step."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, NamedTuple, cast

import jax
import jax.numpy as jnp

from rfx.measurement.accumulators import plane_carry, flux_carry
from rfx._internal import _realized
from rfx._internal._axis_frame import Direction
from rfx.boundaries.axes import resolve_cpml_axes
from rfx.core.drives import drive_layout
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import FDTDState, MaterialArrays, init_state
from rfx.measurement import (
    graded_acc_indices, graded_accumulators, graded_s_ports, graded_specs,
)
from rfx.model import graded_conductor_masks, with_graded_edge_keep
from rfx.model.graded_grid import NonUniformGrid
from rfx.model.host_assembly import on_target_device
from rfx.model.source_coefficients import drive_table
from rfx.model.terminal_readback import active_terminal_preparation
from rfx.stepping.lumped import coupled_drive_columns, element_columns


def _waveguide_port_axis_metrics(grid, cfg):
    """``(dx_h, dx_e)`` for one waveguide port: the metric each half of its
    one-sided TFSF boundary divides by.

    A waveguide port injects through two corrections half a cell apart, and
    on a graded mesh they do not sit on the same metric. Before this, both
    took the grid's BOUNDARY cell, so a port inside a fine band injected at
    the boundary cell's scale: on the WR-90 fixture of
    ``tests/unit/sparams/test_waveguide_nu_sparam.py``, 1.5 mm boundary and
    0.75 mm band, both corrections ran at 0.5000 of the local metric (gap
    G13, program repro R2). Where the port sits in a boundary-sized cell the
    two numbers ARE the boundary cell, which is why every existing NU port
    test is unaffected.

    Which metric each half is entitled to is the interface's table
    (``rfx/_internal/_grid_metric.py``), applied at the plane each correction acts on,
    not at the port's nominal index:

    * the H correction lands on the upstream half-cell, ``x_index - 1`` for
      a ``+`` port and ``x_index`` for a ``-`` one, and differences two E
      nodes across that one cell, so it takes the PRIMAL width there;
    * the E correction lands on the source plane, ``x_index`` for ``+`` and
      ``x_index + 1`` for ``-``, and sits ON a node, so it takes that node's
      DUAL spacing.

    The axis is the port's own, read from ``direction``; ``x_index`` is the
    plane index along it and the name is historical. A ``+y`` port reads the
    y cells (``test_nonuniform_api`` has one). Before this, every port took
    the x boundary scalar whatever it propagated along, which on a dz-only
    graded mesh happened to be the right number because dx and dy are equal
    there.

    On a uniform axis the two collapse to the same number and to
    ``grid.dx``, so nothing on the uniform lane moves.

    Host reads: a concrete axis is resolved to Python floats here,
    once, outside the scan. A traced axis keeps its tracer, the way the CPML
    z pair already does, so the mesh-as-design-variable path survives.

    On a grid built by hand -- the ``NonUniformGrid`` constructor called
    directly and then handed to ``run_nonuniform``, both public -- there is
    no float64 cell spine, so ``cells`` and ``duals`` each widen the float32
    store and each warn. Measured: two ``ExactNodeSpineMissingWarning`` per
    port per call, and the metric comes back 8.692e-09 relative above the
    spine's value (0.000750000006519258 against 0.00075 on the WR-90 band).
    That is the float32 quantization reaching the injection
    coefficient, far below anything a user reads, and it is the existing
    degraded path rather than something this helper introduces. Build the
    grid with ``make_nonuniform_grid`` and neither happens.
    """
    axis = cfg.direction[-1].lower()
    e_plane, h_plane = Direction.parse(cfg.direction).launch_planes(cfg.x_index)

    n = int((grid.nx, grid.ny, grid.nz)[("x", "y", "z").index(axis)])
    h_plane = max(0, min(int(h_plane), n - 1))
    e_plane = max(0, min(int(e_plane), n - 1))

    cells = grid.cells(axis)
    duals = grid.duals(axis)
    if is_tracer(cells):
        return cells[h_plane], duals[e_plane]
    return float(cells[h_plane]), float(duals[e_plane])


def _curl_h_nu(state, inv_dx, inv_dy, inv_dz, *, boundary=None, frame=None, owned=None,
               wide_lorentz_drive=False):
    """ADE adapter to the shared graded E-update curl (no dtype change)."""
    from rfx.core.yee import curl_h_nu
    return curl_h_nu(state.hx, state.hy, state.hz, inv_dx, inv_dy, inv_dz,
                     boundary=boundary, frame=frame, owned=owned,
                     wide_lorentz_drive=wide_lorentz_drive)


def _polarization_alpha(coeffs, p):
    """Keep a weak Debye decay at the precision of its graded update.

    Slab placement can strengthen a weak float64 alpha. The coupling
    (1 - alpha) / gamma was built before placement, so an explicitly
    wide alpha already has wide cc. Keep that precision and wide P.
    """
    if p.dtype == jnp.float32 and coeffs.cc[0].dtype == jnp.float32:
        return coeffs.alpha.astype(p.dtype)
    return coeffs.alpha


def _update_e_nu_dispersive(
    state: FDTDState,
    materials: MaterialArrays,
    dt: float,
    inv_dx: jnp.ndarray,
    inv_dy: jnp.ndarray,
    inv_dz: jnp.ndarray,
    *,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    e_old: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | None = None,
    boundary=None, frame=None, owned=None,
) -> tuple[FDTDState, object | None, object | None]:
    """E-field update with ADE dispersion on non-uniform grid.

    Uses per-axis inverse spacing arrays for curl(H), then applies the
    same ADE coefficient math as the uniform path. The ADE coefficients
    (ca, cb, cc, alpha, beta, etc.) are pre-baked spatial arrays that do
    not depend on dx, so they work unchanged on non-uniform grids.

    Mirrors the structure of ``_update_e_with_optional_dispersion`` in
    ``rfx/simulation.py`` but replaces the uniform ``curl / dx`` with
    non-uniform ``curl * inv_d[axis]``.

    Parameters
    ----------
    e_old : (ex_old, ey_old, ez_old) tuple of arrays, optional
        Explicit pre-step E snapshots to use as ``*_old`` in the ADE
        polarisation update.  When ``None`` (single-device default), the
        helper reads ``state.ex/ey/ez`` directly — these are the fields
        from the start of the step in the single-device runner because
        no E ghost exchange occurs before this call.

        On the distributed NU path (V3 Phase 2D), the caller MUST pass
        explicit snapshots taken BEFORE any ghost exchange so that the
        polarisation update uses pre-exchange E values.  See the ADE
        Ordering Contract documented in ``run_nonuniform_distributed``.
    """
    from rfx.materials.debye import DebyeState, debye_e_component, per_component
    from rfx.materials.lorentz import LorentzState

    wide_lorentz_drive = (
        lorentz is not None and debye is None and state.ez.dtype == jnp.float32
        and per_component(lorentz[0].c, "c")[2].dtype == jnp.float64
    )
    curl_x, curl_y, curl_z = _curl_h_nu(
        state, inv_dx, inv_dy, inv_dz, boundary=boundary, frame=frame, owned=owned,
        wide_lorentz_drive=wide_lorentz_drive)
    if e_old is not None:
        ex_old, ey_old, ez_old = e_old
    else:
        ex_old, ey_old, ez_old = state.ex, state.ey, state.ez

    _fdtype = state.ex.dtype

    from rfx.materials.lorentz import (
        lorentz_e_component, lorentz_p_component, mixed_e_component_coeffs,
    )
    e_old3 = (ex_old, ey_old, ez_old)
    curls = (curl_x, curl_y, curl_z)

    if debye is not None and lorentz is None:
        debye_coeffs, debye_state = debye
        _pdtype = jnp.promote_types(debye_state.px.dtype, _fdtype)
        p_d = (debye_state.px, debye_state.py, debye_state.pz)
        debye_coeffs = debye_coeffs._replace(alpha=_polarization_alpha(debye_coeffs, debye_state.px))
        out = [debye_e_component(debye_coeffs, c, e_old3[c], curls[c], p_d[c],
                                 _fdtype, _pdtype) for c in range(3)]
        (ex_new, px_new), (ey_new, py_new), (ez_new, pz_new) = out

        new_fdtd = state._replace(ex=ex_new, ey=ey_new, ez=ez_new,
                                  step=state.step + 1)
        new_debye = DebyeState(px=px_new, py=py_new, pz=pz_new)
        return new_fdtd, new_debye, None

    if lorentz is not None and debye is None:
        lorentz_coeffs, lor_state = lorentz
        _pdtype = jnp.promote_types(lor_state.px.dtype, _fdtype)
        p_l = (lor_state.px, lor_state.py, lor_state.pz)
        v_l = (lor_state.vx, lor_state.vy, lor_state.vz)

        (px_new, vx_new), (py_new, vy_new), (pz_new, vz_new) = (
            lorentz_p_component(lorentz_coeffs, c, e_old3[c], p_l[c],
                                v_l[c], _pdtype) for c in range(3))

        dpx = jnp.sum(vx_new, axis=0)
        dpy = jnp.sum(vy_new, axis=0)
        dpz = jnp.sum(vz_new, axis=0)

        ex_new = lorentz_e_component(lorentz_coeffs, 0, ex_old, curl_x, dpx,
                                     _fdtype)
        ey_new = lorentz_e_component(lorentz_coeffs, 1, ey_old, curl_y, dpy,
                                     _fdtype)
        ez_new = lorentz_e_component(lorentz_coeffs, 2, ez_old, curl_z, dpz,
                                     _fdtype)

        new_fdtd = state._replace(ex=ex_new, ey=ey_new, ez=ez_new,
                                  step=state.step + 1)
        new_lor = LorentzState(
            px=px_new, py=py_new, pz=pz_new,
            vx=vx_new, vy=vy_new, vz=vz_new,
        )
        return new_fdtd, None, new_lor

    debye_coeffs, debye_state = debye
    lorentz_coeffs, lor_state = lorentz
    _dpdtype = jnp.promote_types(debye_state.px.dtype, _fdtype)
    _lpdtype = jnp.promote_types(lor_state.px.dtype, _fdtype)

    p_l = (lor_state.px, lor_state.py, lor_state.pz)
    v_l = (lor_state.vx, lor_state.vy, lor_state.vz)
    p_d = (debye_state.px, debye_state.py, debye_state.pz)
    pv_l_new = tuple(
        lorentz_p_component(lorentz_coeffs, c, e_old3[c], p_l[c], v_l[c],
                            _lpdtype) for c in range(3))
    p_l_new, v_l_new = zip(*pv_l_new)
    px_l_new, py_l_new, pz_l_new = p_l_new

    e_new, p_d_new = [], []
    for c in range(3):
        dp_l = jnp.sum(v_l_new[c], axis=0)
        ca, cb, cc_debye, cc_lorentz = mixed_e_component_coeffs(
            debye_coeffs, lorentz_coeffs, c, dt)
        e_c = (ca * e_old3[c] + cb * curls[c]
               + jnp.sum(cc_debye * p_d[c], axis=0)
               - cc_lorentz * dp_l).astype(_fdtype)
        e_new.append(e_c)
        beta_c = per_component(debye_coeffs.beta, "beta")[c]
        p_d_new.append((debye_coeffs.alpha * p_d[c]
                        + beta_c * (e_c[None] + e_old3[c][None])
                        ).astype(_dpdtype))
    ex_new, ey_new, ez_new = e_new

    new_fdtd = state._replace(ex=ex_new, ey=ey_new, ez=ez_new,
                              step=state.step + 1)
    new_debye = DebyeState(px=p_d_new[0], py=p_d_new[1], pz=p_d_new[2])
    new_lor = LorentzState(
        px=px_l_new, py=py_l_new, pz=pz_l_new,
        vx=v_l_new[0], vy=v_l_new[1], vz=v_l_new[2],
    )
    return new_fdtd, new_debye, new_lor


class _NUScanSetup(NamedTuple):
    """Host-side bundle built by :func:`_build_nu_scan`.

    Carries the scan step function, its initial carry, the stacked source
    table, and the post-scan assembly metadata shared by
    :func:`run_nonuniform` (single ``lax.scan``) and
    :func:`run_nonuniform_until_decay` (chunked host loop). This tuple
    never crosses a JAX transform boundary — ``step_fn`` is a Python
    closure and the ``use_*`` flags are Python bools.

    ``step_fn_inv(carry, xs, invariants)`` is the same step taking the
    per-cell arrays it reads (materials, PEC edge masks and occupancy, the
    CPML permittivity, dispersion, anisotropic, sheet and design-box
    coefficients) as ``invariants``; ``step_fn`` is it with ``invariants``
    bound. A jitted loop passes them as an argument (see
    :func:`rfx.core.jax_utils.split_loop_invariants`) instead of compiling
    them into the program as grid-sized constants.
    """
    step_fn: Callable
    step_fn_inv: object
    invariants: dict
    carry_init: dict
    src_waveforms: jnp.ndarray
    dt: object
    sources: list
    probes: list
    wire_ports: list
    dft_planes: list
    flux_monitors: list
    waveguide_meta: tuple
    wp_meta: list
    sp_freqs: object
    use_wire_ports: bool
    use_dft_planes: bool
    use_flux_monitors: bool
    use_lumped_rlc: bool
    use_ntff: bool
    use_waveguide_ports: bool
    use_current_moments: bool = False
    current_moments: object = None

    def with_arrays_moved(self, move):
        """This setup with the arrays the loop reads moved to its device."""
        invariants = move(self.invariants)
        return self._replace(
            step_fn=partial(cast(Callable, self.step_fn_inv), invariants=invariants),
            invariants=invariants,
            carry_init=move(self.carry_init), src_waveforms=move(self.src_waveforms))


@on_target_device(
    'grid', 'materials', 'waveguide_ports', 'flux_monitors', 'sources', 'probes',
    'wire_ports', 's_param_freqs', 'debye', 'lorentz', 'dft_planes', 'rlc_metas',
    'rlc_states', 'ntff_box', 'ntff_data', 'current_moments', 'tfsf', 'pec_mask',
    'pec_sheets', 'pec_wires', 'pec_edge_masks', 'pec_occupancy',
    'pinned_sheet_layout', 'aniso_eps', 'sheet_impedance', 'design_box',
    commit=('grid', 'materials'))
def _build_nu_scan(
    grid: NonUniformGrid,
    materials: MaterialArrays,
    n_steps: int,
    *,
    cpml_axes: str | None = None,
    pec_mask=None,
    pec_sheets=(),
    pec_wires=(),
    pec_edge_masks=None,
    pec_occupancy=None,
    pinned_sheet_layout=None,
    sources: list | None = None,
    mag_sources: list | None = None,
    probes: list | None = None,
    wire_ports: list | None = None,
    s_param_freqs=None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    pec_faces: set[str] | None = None,
    pmc_faces: set[str] | None = None,
    dft_planes: list | None = None,
    rlc_metas: tuple = (),
    rlc_states: tuple = (),
    ntff_box=None,
    ntff_data=None,
    current_moments=None,
    waveguide_ports: list | None = None,
    tfsf: tuple | None = None,
    _feature_tfsf: bool = False,
    flux_monitors: list | None = None,
    emit_time_series: bool = True,
    aniso_eps: tuple | None = None,
    sheet_impedance=None,
    design_box=None,
    measurement=None, field_dtype=None,
) -> _NUScanSetup:
    """Build the NU scan carry + step function (pure code motion).

    Extracted verbatim from :func:`run_nonuniform` so the until-decay
    entry point can drive the SAME ``step_fn`` / carry through a chunked
    host loop. ``n_steps`` is used only to size the zero-source
    placeholder table; the source waveform arrays themselves define the
    table length when sources are present.
    """
    from rfx.stepping.vector_pad import refuse_if_forced
    refuse_if_forced("graded")
    field_dtype = field_dtype if field_dtype is not None else jnp.float32
    cpml_axes = resolve_cpml_axes(grid, cpml_axes)
    from rfx.model.materials import kernel_materials, with_components
    from rfx.model.tensor_operands import TensorOperands, step_tensor
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    from rfx.model.overrides import admit_component_step
    tensor = step_tensor(materials, TensorOperands.of(aniso_eps))
    admit_component_step(materials, tensor=tensor, design_box=design_box, tfsf=tfsf,
                         waveguide_ports=waveguide_ports, current_moments=current_moments,
                         sheet_impedance=sheet_impedance, measurement=measurement)
    materials = with_components(materials, grid, periodic=grid.step_periodic,
                                high_wall=unpadded_high_walls(grid), tensor=tensor)
    from rfx.model.wall_loss import hold_inner_field
    materials = hold_inner_field(materials, sheet_impedance)
    aniso_eps = tensor.eps if tensor is not None else None
    from rfx.sources.wire_radius import require_radius_update
    require_radius_update(
        materials, lane="non-uniform Yee with design-box updates",
        debye=debye, lorentz=lorentz,
        unsupported=design_box is not None)
    sources = sources or []
    if _realized.ACTIVE is not None:
        _realized.sources(grid, materials, sources, "graded.sources")
    probes = probes or []
    wire_ports = wire_ports or []
    dft_planes = dft_planes or []
    waveguide_ports = waveguide_ports or []
    flux_monitors = flux_monitors or []
    dt = grid.dt
    from rfx.model.pole_stability import judge_prebuilt_poles
    from rfx.materials.lorentz import pole_sets_judged
    if lorentz is not None and not pole_sets_judged(lorentz[0]):
        judge_prebuilt_poles(grid, lorentz, debye, periodic=grid.step_periodic, mu_r=materials.mu_r)
    use_wire_ports = len(wire_ports) > 0
    use_debye = debye is not None
    use_lorentz = lorentz is not None
    use_dft_planes = len(dft_planes) > 0
    use_flux_monitors = len(flux_monitors) > 0
    use_lumped_rlc = len(rlc_metas) > 0
    runner_ntff, runner_moments = ntff_box, current_moments
    if measurement is not None:
        from rfx.measurement.accumulators import (
            plan_monitor_objects, validate_monitor_presence, validate_monitor_carries,
        )
        with jax.ensure_compile_time_eval():
            ntff_box, current_moments = plan_monitor_objects(measurement, grid)
        validate_monitor_presence((ntff_box, current_moments), (runner_ntff, runner_moments))
    use_ntff = ntff_box is not None and ntff_data is not None
    use_current_moments = current_moments is not None
    use_waveguide_ports = len(waveguide_ports) > 0
    use_tfsf = tfsf is not None

    from rfx.boundaries.tfsf import admit_setup

    from rfx.boundaries.setup import nonuniform_boundaries
    from rfx.stepping.absorber import apply_cpml_h, apply_cpml_e_step as apply_cpml_e, graded_cpml_operands
    (use_cpml, cpml_params, cpml_state_init, cpml_grid, cpml_axes_eff,
     curl_boundary, _pec_faces_frozen, _pmc_faces_frozen, use_pmc_faces) = nonuniform_boundaries(
         grid, cpml_axes, pec_faces, pmc_faces, field_dtype=field_dtype)

    pec_edge_masks, pec_static_edge_masks = graded_conductor_masks(
        pec_mask, pec_occupancy, pec_sheets, pec_wires, pec_edge_masks,
        periodic=grid.step_periodic)
    from rfx.model.node_pec import restrict_node_pec
    materials = restrict_node_pec(materials, pec_edge_masks, _pec_faces_frozen)
    use_pec_edges = pec_edge_masks is not None
    use_pec_occupancy = pec_occupancy is not None or bool(pinned_sheet_layout)

    waveguide_ports = admit_setup(grid=grid, tfsf=tfsf, materials=materials, waveguide_ports=waveguide_ports,
                ntff=ntff_box if use_ntff else None, periodic=grid.step_periodic,
                pec_faces=pec_faces, pmc_faces=pmc_faces, feature_owned=_feature_tfsf, nonuniform=True,
                updates=dict(debye=debye, lorentz=lorentz, aniso_eps=aniso_eps, pec_mask=pec_mask,
                             pec_edge_masks=pec_edge_masks, pec_occupancy=pec_occupancy,
                             sheet_impedance=sheet_impedance, design_box=design_box,
                             pinned_sheet_layout=pinned_sheet_layout, pec_sheets=pec_sheets, pec_wires=pec_wires),
                localized=(("sources", sources), ("waveguide_ports", waveguide_ports),
                           ("wire_ports", wire_ports), ("rlc_metas", rlc_metas)))

    from rfx.stepping.graded_precision import field_grid, field_operands
    step_grid = field_grid(grid, field_dtype)
    dt = step_grid.dt
    if use_cpml:
        cpml_grid = step_grid
        cpml_params = field_operands(cpml_params, field_dtype)

    use_sheet_impedance = sheet_impedance is not None
    if use_sheet_impedance:
        from rfx.materials.thin_conductor import sheet_edge_coeffs, sheet_meets_absorber
        sheet_coeffs = sheet_edge_coeffs(
            sheet_impedance, materials.components, dt,
            added=(use_tfsf or use_waveguide_ports or use_cpml
                   and sheet_meets_absorber(sheet_impedance, grid, cpml_axes_eff)))
        from rfx.stepping.conductors import sheet_step_masks
        sheet_impedance = sheet_step_masks(sheet_impedance)

    _terminal_preparation = active_terminal_preparation()
    if _terminal_preparation is not None:
        element_edges = tuple((i, m.component, (int(m.i), int(m.j), int(m.k)))
                              for i, m in enumerate(rlc_metas)) if pinned_sheet_layout else ()
        materials = with_graded_edge_keep(materials, pec_occupancy, pinned_sheet_layout,
            grid=grid, sources=sources, waveguide_ports=waveguide_ports,
            dtype=field_dtype or jnp.float32, sheet_edge_masks=pec_static_edge_masks,
            periodic=grid.step_periodic, cells=pec_mask,
            sheets=pec_sheets, wires=pec_wires, element_edges=element_edges)
        from rfx.model.pole_stability import refuse_subluminal_cells
        refuse_subluminal_cells(materials, grid, step_grid.dt, design_box=design_box)
        _terminal_preparation.complete(grid, materials, pec_edge_masks, _pec_faces_frozen)
    state = init_state((grid.nx, grid.ny, grid.nz), field_dtype=field_dtype)
    src_meta = [(s[0], s[1], s[2], s[3]) for s in sources]
    element_edges = tuple((i, m.component, (int(m.i), int(m.j), int(m.k)))
                          for i, m in enumerate(rlc_metas)) if pinned_sheet_layout else ()
    materials = with_graded_edge_keep(materials, pec_occupancy, pinned_sheet_layout, grid=grid, sources=sources, waveguide_ports=waveguide_ports, dtype=state.ex.dtype, sheet_edge_masks=pec_static_edge_masks, periodic=grid.step_periodic, cells=pec_mask, sheets=pec_sheets, wires=pec_wires, element_edges=element_edges)
    src_waveforms = drive_table([jnp.array(s[4]) for s in sources], src_meta, n_steps,
        occupancy=pec_occupancy, sheet_edge_masks=pec_static_edge_masks, keep=materials.edge_keep, periodic=grid.step_periodic, dtype=field_dtype)
    prb_meta = [(p[0], p[1], p[2], p[3]) for p in probes]


    inv_dx_h = step_grid.inv_dx_h
    inv_dy_h = step_grid.inv_dy_h
    inv_dz_h = step_grid.inv_dz_h
    inv_dx = step_grid.inv_dx
    inv_dy = step_grid.inv_dy
    inv_dz = step_grid.inv_dz

    design_box_coeffs = None
    if design_box is not None:
        from rfx.model.design_box import _resolve_small_loss_design_box
        design_box_coeffs = _resolve_small_loss_design_box(
            design_box,
            grid=grid,
            materials=materials,
            dt=dt,
            use_cpml=use_cpml,
            cpml_axes=cpml_axes_eff,
            use_debye=use_debye,
            use_lorentz=use_lorentz,
            use_kerr=False,
            aniso_eps=aniso_eps,
            aniso_inv_eps=None,
            stencil_order=2,
            bloch=None, periodic=grid.step_periodic,
            sheet_impedance=sheet_impedance,
            cell_metas=(
                ("source", [(s[0], s[1], s[2], s[3]) for s in sources]),
                ("wire port", [
                    (int(wp["mid_i"]), int(wp["mid_j"]), int(wp["mid_k"]),
                     wp["component"])
                    for wp in wire_ports
                ]),
                ("lumped RLC element", [(m.i, m.j, m.k) for m in rlc_metas]),
            ),
        )
    use_design_box = design_box_coeffs is not None
    from rfx.model.pole_stability import refuse_subluminal_cells
    refuse_subluminal_cells(materials, grid, step_grid.dt, design_box=design_box)

    carry_init = {"fdtd": state}
    if use_cpml:
        carry_init["cpml"] = cpml_state_init

    if use_debye:
        debye_coeffs, debye_state = debye
        carry_init["debye"] = debye_state

    if use_lorentz:
        lorentz_coeffs, lorentz_state = lorentz
        carry_init["lorentz"] = lorentz_state

    sp_freqs, wp_meta, use_wire_ports = graded_accumulators(wire_ports, grid, s_param_freqs, carry_init)
    if 'wire_sparams' in carry_init:
        carry_init['_graded_sparam_comp'] = jax.tree.map(jnp.zeros_like, carry_init['wire_sparams'])

    if use_dft_planes:
        carry_init["dft_planes"] = plane_carry(dft_planes)
        from rfx.measurement.accumulators import plane_metadata
        dft_meta = plane_metadata(dft_planes)
    else:
        dft_meta = ()

    if use_flux_monitors:
        from rfx.measurement.accumulators import flux_metadata
        flux_meta = flux_metadata(flux_monitors, window=True)
        carry_init["flux_monitors"] = flux_carry(flux_monitors)
    else:
        flux_meta = ()

    rlc_columns = None
    if use_lumped_rlc:
        carry_init["rlc_states"] = tuple(rlc_states)
        if not (use_debye or use_lorentz):
            rlc_columns = element_columns(rlc_metas, materials, dt, periodic=curl_boundary.periodic,
                                          boundary=curl_boundary)
    src_carried: tuple = ()
    if not (use_debye or use_lorentz):
        src_carried = coupled_drive_columns(sources, materials, dt, periodic=curl_boundary.periodic, boundary=curl_boundary, grid=grid)

    if use_ntff:
        carry_init["ntff"] = ntff_data
    if use_current_moments:
        from rfx.current_moments import (
            accumulate_current_moments as _accumulate_cm,
            init_current_moment_data as _init_cm,
            slab_e_snapshot as _slab_e_snapshot,
        )
        carry_init["current_moments"] = _init_cm(
            runner_moments, field_dtype=carry_init["fdtd"].ex.dtype)

    if measurement is not None:
        validate_monitor_carries(ntff_box, current_moments, carry_init)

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
        waveguide_meta = tuple(waveguide_ports)
        waveguide_port_metrics = tuple(
            _waveguide_port_axis_metrics(grid, cfg) for cfg in waveguide_ports
        )
        waveguide_port_metrics = field_operands(waveguide_port_metrics, field_dtype)
        if field_dtype == jnp.float16:
            from rfx.stepping.waveguide_source import guard_waveguide_drive
            waveguide_meta = tuple(guard_waveguide_drive(cfg, dt, *metrics)
                                   for cfg, metrics in zip(waveguide_ports, waveguide_port_metrics))
    else:
        waveguide_meta = ()
        waveguide_port_metrics = ()

    if use_tfsf:
        from rfx.sources.tfsf import is_tfsf_2d as _is_tfsf_2d
        tfsf_cfg, tfsf_state = tfsf
        if _is_tfsf_2d(tfsf_cfg):
            raise ValueError(
                "TFSF oblique incidence (2D auxiliary grid) is not yet "
                "supported on nonuniform z mesh. Use angle_deg=0 along x."
            )
        if tfsf_cfg.direction not in ("+x", "-x"):
            raise ValueError(
                "TFSF on nonuniform mesh supports only direction='+x' or "
                f"'-x' (injection along uniform x axis); got {tfsf_cfg.direction!r}."
            )
        carry_init["tfsf"] = tfsf_state

    _cpml_inv_eps_r, _cpml_loss = graded_cpml_operands(
        materials, aniso_eps, use_cpml=use_cpml,
        use_debye=use_debye, use_lorentz=use_lorentz)

    from rfx.stepping.graded import GradedStepContext, make_graded_step, graded_probe_table
    invariants = {
        "inv_dx": inv_dx,
        "inv_dx_h": inv_dx_h,
        "dx_arr": step_grid.dx_arr,
        "drives": drive_layout(src_meta, src_waveforms.dtype, carried=src_carried),
        "probe_table": graded_probe_table(prb_meta, grid.shape, dtype=state.ex.dtype),
        "materials": kernel_materials(materials, electric=not (use_debye or use_lorentz), epsilon=aniso_eps is None),
        "pec_edge_masks": pec_edge_masks,
        "pec_occupancy": pec_occupancy,
        "pec_static_edge_masks": pec_static_edge_masks,
        "cpml_inv_eps_r": _cpml_inv_eps_r,
        "e_loss": _cpml_loss,
        "debye_coeffs": debye_coeffs if use_debye else None,
        "lorentz_coeffs": lorentz_coeffs if use_lorentz else None,
        "aniso_eps": aniso_eps,
        "sheet_impedance": sheet_impedance,
        "sheet_coeffs": sheet_coeffs if use_sheet_impedance else None,
        "design_box_coeffs": design_box_coeffs,
    }
    if mag_sources:
        mag_meta = [(s.i, s.j, s.k, s.component) for s in mag_sources]
        invariants["mag_drives"] = drive_layout(mag_meta, src_waveforms.dtype)
        waves = jnp.stack([s.waveform for s in mag_sources], axis=-1)
        src_waveforms = jnp.concatenate((src_waveforms, waves), axis=-1)
    if use_waveguide_ports:
        from rfx.measurement.waveguide_records import compile_waveguide_table
        with jax.ensure_compile_time_eval():
            invariants['waveguide_table'] = compile_waveguide_table(
                grid, waveguide_meta, measurement=measurement, dtype=state.ex.dtype)
    plan_owners = None
    if measurement is not None:
        from rfx.measurement.projector import plan_tables
        from rfx.measurement.accumulators import plan_accumulator_meta
        with jax.ensure_compile_time_eval():
            dft_meta, flux_meta = plan_accumulator_meta(
                measurement, state.ex.dtype, grid=grid, dft_planes=dft_planes,
                flux_monitors=flux_monitors, allow_flux_tail=True)
            tables = plan_tables(measurement, n_probes=len(prb_meta),
                                 port_specs=graded_specs(wire_ports), dtype=state.ex.dtype)
        if tables["coax_table"].n_channels:
            from rfx.measurement.coax_port import init_coax_records
            init_coax_records(carry_init, measurement, n_steps)
            invariants.update(coax_table=tables["coax_table"], coax_freqs=tables["coax_freqs"])
        invariants["probe_table"] = tables["probe_table"]
        if wire_ports:
            invariants["port_table"] = tables["port_table"]
        plan_owners = tables["port_owners"]

    ctx = GradedStepContext(
        use_lumped_rlc=use_lumped_rlc,
        rlc_metas=rlc_metas,
        rlc_columns=rlc_columns,
        use_current_moments=use_current_moments,
        _slab_e_snapshot=_slab_e_snapshot if use_current_moments else None,
        current_moments=current_moments,
        dt=dt,
        inv_dy_h=inv_dy_h,
        inv_dz_h=inv_dz_h,
        grid=step_grid,
        use_tfsf=use_tfsf,
        tfsf_cfg=tfsf_cfg if use_tfsf else None,
        use_waveguide_ports=use_waveguide_ports,
        waveguide_meta=waveguide_meta,
        waveguide_port_metrics=waveguide_port_metrics,
        use_cpml=use_cpml,
        apply_cpml_h=apply_cpml_h,
        cpml_params=cpml_params,
        cpml_grid=cpml_grid,
        cpml_axes_eff=cpml_axes_eff,
        use_pmc_faces=use_pmc_faces,
        _pmc_faces_frozen=_pmc_faces_frozen,
        use_sheet_impedance=use_sheet_impedance,
        use_design_box=use_design_box,
        use_debye=use_debye,
        use_lorentz=use_lorentz,
        inv_dy=inv_dy,
        inv_dz=inv_dz,
        curl_boundary=curl_boundary,
        apply_cpml_e=apply_cpml_e,
        _pec_faces_frozen=_pec_faces_frozen - getattr(sheet_impedance, "wall_faces", frozenset()),
        wall_loss_faces=getattr(sheet_impedance, "wall_faces", frozenset()),
        use_pec_edges=use_pec_edges,
        use_pec_occupancy=use_pec_occupancy,
        use_wire_ports=use_wire_ports,
        wp_meta=wp_meta,
        port_record_specs=graded_specs(wire_ports),
        port_acc_indices=graded_acc_indices(wire_ports),
        sp_freqs=sp_freqs,
        use_dft_planes=use_dft_planes,
        dft_meta=dft_meta,
        use_flux_monitors=use_flux_monitors,
        flux_meta=flux_meta,
        use_ntff=use_ntff,
        ntff_box=ntff_box,
        _accumulate_cm=_accumulate_cm if use_current_moments else None,
        emit_time_series=emit_time_series,
    )
    step: Any = make_graded_step(ctx, magnetic_count=len(mag_sources or ()))
    if 'coax_table' in invariants:
        step.coax_plan = measurement
    if plan_owners is not None:
        step.port_owners = plan_owners

    return _NUScanSetup(
        step_fn=partial(step, invariants=invariants),
        step_fn_inv=step,
        invariants=invariants,
        carry_init=carry_init,
        src_waveforms=src_waveforms,
        dt=grid.dt,
        sources=sources,
        probes=probes,
        wire_ports=graded_s_ports(wire_ports),
        dft_planes=dft_planes,
        flux_monitors=flux_monitors,
        waveguide_meta=waveguide_meta,
        wp_meta=wp_meta,
        sp_freqs=sp_freqs,
        use_wire_ports=use_wire_ports,
        use_dft_planes=use_dft_planes,
        use_flux_monitors=use_flux_monitors,
        use_lumped_rlc=use_lumped_rlc,
        use_ntff=use_ntff,
        use_waveguide_ports=use_waveguide_ports,
        use_current_moments=use_current_moments,
        current_moments=current_moments,
    )
