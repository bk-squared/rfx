"""Waveguide S-matrix calculators bound onto the public Simulation API.

Drive-specific declarations and run state belong to private declaration
variants. The caller retains its declared port and observer containers.
"""

from __future__ import annotations
from rfx._traced_inputs import admit_traced_inputs

from rfx._internal._precision import resolve_coefficient_dtype
from rfx.measurement.calculator_drive import calculator_drive

from rfx.sparams import _waveguide_stages

from rfx.errors import AccuracyWarning, RfxUnsupported
from rfx.stepping.step_count import steps_for_periods
from rfx._diagnostic_transport import report_diagnostics
from rfx._internal._precision import resolve_field_dtype
from rfx.preflight.realization import release_inspection
from rfx.model.thin_conductors import conductivity_envelope

from rfx.sparams._waveguide_planes import resolve_reported_planes
from rfx._declarations import declaration_at_dx, declaration_variant, reset_device_declarations

import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.measurement.waveguide_power import (
    power_wave_defined, warn_other_modes, warn_power_waves,
)
from rfx.measurement.waveguide_s import (
    assemble_normalized_waveguide_column,
    _paired_column_settling,
    _waveguide_s21_phase_residual,
)
from rfx.sources.waveguide_port import (
    extract_waveguide_s_matrix,
    extract_waveguide_s_matrix_flux,
    extract_waveguide_s_params_normalized,
    extract_multimode_s_matrix,
    extract_multimode_s_matrix_flux,
    waveguide_plane_positions,
)

from rfx.api._spec import (
    WaveguideSMatrixResult,
    _WaveguidePortEntry,
)

from rfx.sparams._common import (
    _finalize_sparam_result,
    _warn_if_ringdown_truncated,
    _warn_junction_probe_clearance,
    _warn_ntff_box_dropped,
    _warn_thin_absorber_vs_guide_wavelength,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from rfx.api import Simulation


from rfx.model.waveguide_mesh import flux_mesh_entry


def _incident_dc(cfgs):
    corrections = tuple(getattr(cfg, "incident_dc", None) for cfg in cfgs)
    return corrections if any(dc is not None for dc in corrections) else None


def _refused_waveguide_positions(cfgs):
    """Entry refusals from modal cutoffs, never from numerical NaNs in S."""
    defined = jnp.stack([power_wave_defined(cfg) for cfg in cfgs])
    return ~(defined[:, None, :] & defined[None, :, :])


@flux_mesh_entry
def compute_waveguide_s_matrix(
    self,
    *,
    n_steps: int | None = None,
    num_periods: float = 20.0,
    normalize: bool | str = False,
    subpixel_smoothing: bool | str = False,
    conformal_pec: str | None = None,
    eps_override: "jnp.ndarray | None" = None,
    sigma_override: "jnp.ndarray | None" = None,
    checkpoint_segments: int | None = None,
    strict_passivity: bool = False,
    skip_preflight: bool = False,
    port_reference_sims: "list[Simulation] | None" = None,
) -> WaveguideSMatrixResult:
    """Compute a theoretically clean axis-normal boundary-aperture waveguide S-matrix.

    Requires ``solver="yee"``. On a uniform mesh, ``precision`` selects
    field storage for every device and reference run, as on ``run()``.
    A graded mesh supports ``precision="float32"`` and ``"float64"``.

    Parameters
    ----------
    skip_preflight : bool
        When True, skip the preflight advisories and print no information item of
        the setup audits; the setup audits' warnings and errors and the realization
        refusals still apply. Default False.
    num_periods : float
        Length of the FDTD run (in source-period multiples) used to
        derive ``n_steps`` when ``n_steps`` is not given. The
        spectra are computed POST-SCAN from the recorded modal V/I
        time series via a rectangular full-record DFT (matching
        OpenEMS's ``utilities.DFT_time2freq``); ``num_periods``
        therefore governs both the CPML drain horizon AND the DFT
        integration window. The rect
        full-record DFT is finite-energy on the recorded transient
        so no gating is needed even on strong reflectors.
    normalize : bool or "flux"
        Controls the S-parameter extraction algorithm:

        ``False`` (default) — modal V/I decomposition, no reference
        run.  On a settled record of an 8 or 12 cell wide guide, |S11| of a
        metal short is 1 within 1e-4, as with ``True`` and ``"flux"``.  On the
        differentiable chain: a traced ``eps_override`` /
        ``sigma_override`` flows through it.

        ``True`` — two-run modal normalization at the declared port planes.
        Every entry divides by the driven port's reference incident wave;
        the diagonal first subtracts the reference outgoing wave. Retains
        the same one-way Yee dispersion as ``False``. Unlike ``False``,
        the denominator excludes device-reflection leakage into the modal
        incident-wave split, and the diagonal removes reference reflection.
        Form the empty-guide insertion ratio from two calls: device S21
        divided by S21 of the same guide without the device, at the same planes.
        Host-assembled and **outside the differentiable chain**: a traced
        ``eps_override`` /
        ``sigma_override`` (``jax.grad``, ``jax.jit``) raises
        ``NotImplementedError`` at this call, before any FDTD run;
        a concrete override still runs forward.

        ``"flux"`` — hybrid power-flux extraction.  Magnitude from
        Poynting-vector DFT (|S|² = P_flux / P_inc), phase from
        modal V/I. Both use the section at ref_offset. The reporting
        shift changes phase after sampling. The auxiliary probe_offset
        plane does not set the matrix power. The magnitudes need no
        mode impedance, except a reflection well below 0.03, whose size
        is that of the modal wave.  Costs 2 × N_ports
        FDTD runs (same as ``normalize=True``).  On the
        differentiable chain like ``False``. On the uniform lane the
        result promotes field, frequency, and JAX default float precision,
        like ``False``: complex64 with x64 off and at least complex128 with
        x64 on, including explicit float32 frequencies and float32/mixed fields.
        Modal records retain at least the frequency and default float precision.
        The non-uniform lane's result follows the ``freqs`` precision:
        complex64 by default, complex128 under ``JAX_ENABLE_X64``.

        **Reference impedance.** Each port decomposes waves with its own
        medium's Yee-discrete modal impedance. Two modes that differ in
        type, cutoff or medium use the power-wave ratio
        ``(b_i / a_j) * sqrt(Z_j / Z_i)``; between equal modes that ratio
        is the voltage-wave ratio exactly. ``True`` and
        ``"flux"`` require equal port media and use a homogeneous reference
        filled with that medium. ``"flux"`` takes |S_ij| from
        the power ratio and its phase from the same modal waves.
        Validated on straight guides and same-guide junctions; ports
        of different cross-section are tested on one width step with
        ``False`` (column power within 1 % of 1). ``True`` and ``"flux"``
        refuse a port whose guide walls are drawn inside the domain,
        because the empty reference run lacks them; ``"flux"`` takes
        ``port_reference_sims`` that keep them.

        **Multimode.**  ``n_modes > 1`` on any port is assembled on
        the host for every ``normalize`` value and is outside the
        differentiable chain; ``eps_override`` / ``sigma_override``
        differentiation is single-mode only.
    conformal_pec : str or None
        None follows Boundary(conformal=True); the keyword only accepts
        "cut_cell_floor", which uses true edge lengths and floored
        cut-face areas on uniform device and boundary-wall reference scans.
        It requires Simulation(dt=q * Grid.courant_dt(realized_dx)), q=0.5
        or 0.25, and refuses custom port_reference_sims.
    checkpoint_segments : int or None
        Segmented gradient checkpointing for the **uniform** waveguide
        AD path.  Splits the ``n_steps`` scan
        into ``K`` segments that are rematerialised via
        ``jax.checkpoint`` during the backward pass, reducing peak
        reverse-mode memory from O(n_steps·|carry|) to
        O((K + n_steps/K)·|carry|) (≈ O(√n_steps·|carry|) at the
        optimal K ≈ √n_steps, at ≈ 2× backward compute cost).
        ``K`` is forwarded to ``rfx.simulation.run`` with
        ``checkpoint=True``; ``K`` MUST exactly divide the
        auto-computed ``n_steps`` (the runner rejects non-divisors —
        choose the nearest divisor of √n_steps; padding is rejected
        because it would shift the V/I DFT windows).  Default
        ``None`` is byte-identical to the pre-checkpoint scan.

        On a NON-uniform mesh (``dx_profile`` / ``dy_profile`` /
        ``dz_profile``) ``checkpoint_segments=K`` is now supported: ``K`` is
        translated to the NU runner's ``checkpoint_every`` chunk size — the
        divisor of ``n_steps`` nearest to ``n_steps/K`` — and applied to the
        *device* run only (the vacuum reference is constant in the design
        variable). The NU runner runs a non-divisor chunk as a real tail
        segment rather than padding the record; this calculator passes a
        divisor anyway. The result is forward-IDENTICAL
        and the ≈O(√n_steps) tape reduction is realised under ``jax.grad``
        with ``normalize='flux'`` + an ``eps_override`` / ``sigma_override``
        design variable.
    port_reference_sims : list[Simulation] or None
        Per-driven-port matched-straight-guide reference simulations for
        **interior-PEC multi-port** structures (T-junctions, branches,
        septa). ``port_reference_sims[i]`` is a ``Simulation`` describing
        the STRAIGHT continuation of driven port ``i``'s guide with **no
        junction** — same domain / ``dx`` / boundary, geometry = port
        ``i``'s guide walls extended straight through. Only valid with
        ``normalize='flux'`` (raises otherwise); single-mode ports only;
        uniform mesh only; not combinable with ``eps_override`` /
        ``sigma_override``.

        **Multi-port junctions (port_reference_sims).** The default flux
        path references incident power ``P_inc`` to a single shared VACUUM
        run (empty domain, no interior PEC). For a straight guide the walls
        come from ``pec_axes`` so that vacuum reference already carries the
        guided ``P_inc`` correctly. For a junction the interior PEC septum /
        branch is stripped from the vacuum reference, which then radiates
        into free space: ``P_inc`` is mis-normalized and ``|S|`` is wrong,
        so ``normalize=True`` and ``'flux'`` are refused wherever drawn metal
        closes a port's aperture. Passing ``port_reference_sims[i]`` = the
        matched straight guide for driven arm ``i`` moves ``P_inc`` toward
        the true single-mode guided incident power (PEC-folded identically
        to the device run).

        **Far-port discipline (required for a physical S-matrix).** This
        plumbing is NECESSARY but NOT SUFFICIENT. A physical junction
        S-matrix additionally requires: (1) each port's measured reference plane placed
        >= 5 evanescent decay lengths of the next higher mode away from the
        junction; (2) at least 8 graded
        absorber cells on each port's propagation axis; (3) a converged mesh. On far-port geometry (arms 90/90/70 mm,
        48 mm CPML, dx 1.0/0.667 mm) the earlier probe-plane reader gave
        passivity 1.006/1.002, reciprocity 0.001, mesh-convergence 0.0297
        and 0.087 vs MEEP (r2000, cross-device). With compact port-to-junction
        clearance a power balance near 1 does not show that S is accurate.
        Near and above the cutoff of the next mode of an arm the single-mode
        matrix of a compact junction does not balance, and a short record
        makes it worse.
        ``tests/unit/sparams/test_waveguide_port_reference_sims.py::test_compact_junction_balances_power_with_matched_references``
        checks the balance below that cutoff.
        The in-method reference clearance and absorber-depth advisories warn
        when the far-port discipline is not met.

        The absorber half of that discipline is checked on every uniform
        and non-uniform path: an in-method advisory fires when an absorbing
        face on a port's propagation axis has fewer than 8 realized graded
        cells. Measured for one TE10 mode in WR-90 from 7 to 12 GHz (f/fc
        1.07-1.83 empty, 1.72-2.95 with eps_r 2.598) on three meshes, the
        guided reflection reached -40 dB by 8 cells; a depth in guide
        wavelengths did not carry across meshes. Outside that range the
        depth is not measured and the warning says so. The advisory is
        silent on a band that starts at or below cutoff (the
        ``port_freqs_below_cutoff`` preflight owns that case).

        This enables junction measurements UNDER the documented
        discipline; it does NOT make arbitrary compact junctions
        valid. Consult ``docs/guides/sparameter_support_matrix.md`` for
        the current waveguide evidence and scope.

        On a graded mesh, flux normalization admits a traced x profile only
        with ``nominal_profiles={"x": NominalProfile(cells, traced_cells=window)}``.
        The window must avoid the port planes and interior ends and retain
        its nominal total width. Only total-preserving tangents describe
        derivatives with the port planes fixed in physical metres; a tangent
        changing that total instead moves downstream nodes with the mesh.
        Material rasterization is a cell-centre step test on realized nodes.
        For transverse guide translation, use ``forward(n_steps=...)`` with
        two interior windows straddling the aperture on one transverse axis.
        It refuses traced port-normal widths. ``run()`` requires concrete
        mesh widths for waveguide ports.
    """
    from rfx.runners._component_admission import refuse_component_calculator
    refuse_component_calculator("compute_waveguide_s_matrix", eps_override, sigma_override)
    if (is_tracer(eps_override) or is_tracer(sigma_override)) and any(
            entry.n_modes > 1 for entry in self._waveguide_ports):
        raise RfxUnsupported("waveguide_port_medium_multimode_traced: use single-mode ports "
                             "with a traced section medium")
    admit_traced_inputs("Simulation.compute_waveguide_s_matrix", locals())
    conformal_pec = _waveguide_stages._admit_waveguide_options(
        RfxUnsupported, conformal_pec, port_reference_sims, resolve_field_dtype, self, subpixel_smoothing,
    )
    if not normalize:
        import warnings
        warnings.warn(
            "compute_waveguide_s_matrix(normalize=False): S21 and "
            "S-parameter phase include Yee numerical dispersion. "
            "normalize=True also retains propagation between the declared "
            "planes, using the reference incident wave for every entry.", AccuracyWarning,
            stacklevel=2,
        )
    entries = _waveguide_stages._validate_waveguide_ports(
        eps_override, normalize, port_reference_sims, self, sigma_override,
    )

    _warn_ntff_box_dropped(self, "compute_waveguide_s_matrix()")

    from rfx.preflight.waveguide import resolve_waveguide_port_freqs

    def _resolve_freqs(entry: _WaveguidePortEntry) -> jnp.ndarray:
        return resolve_waveguide_port_freqs(self, entry)

    freqs = _resolve_freqs(entries[0])
    for entry in entries[1:]:
        entry_freqs = _resolve_freqs(entry)
        if entry_freqs.shape != freqs.shape or not np.allclose(np.asarray(entry_freqs), np.asarray(freqs)):
            raise ValueError("waveguide S-matrix requires matching frequency grids on all ports")

    freqs = _waveguide_stages.commit_waveguide_target_freqs(
        freqs, eps_override, sigma_override, *(e.freqs for e in entries))

    if (any(profile is not None for profile in
            (self._dx_profile, self._dy_profile, self._dz_profile))
            and self._interface_eps == "dual_average"):
        raise ValueError("interface_eps='dual_average' is not supported on the S-parameter NU lane")
    from rfx.boundaries.pmc import refuse_waveguide_pmc
    refuse_waveguide_pmc(self)
    from rfx.runners._admission import admit
    admit(self, "waveguide_s_matrix", run_args={"conformal_pec": conformal_pec,
                                              "subpixel_smoothing": subpixel_smoothing})
    if port_reference_sims is not None:
        for reference in port_reference_sims:
            refuse_waveguide_pmc(reference)
            admit(reference, "waveguide_s_matrix",
                  run_args={"subpixel_smoothing": subpixel_smoothing})

    conformal_solve = None
    if conformal_pec:
        conformal_solve = self._auto_preflight(
            skip=skip_preflight, prepare=True,
            context="compute_waveguide_s_matrix", check_ntff="advisory",
            conformal=True, realization_options=(subpixel_smoothing, conformal_pec),
            tfsf_material_overrides=(eps_override, sigma_override, None))
        report_diagnostics(conformal_solve.diagnostics)
    elif not skip_preflight:
        report_diagnostics(self._auto_preflight(
            context="compute_waveguide_s_matrix", check_ntff="advisory",
            tfsf_material_overrides=(eps_override, sigma_override, None)))

    if (
        self._dz_profile is not None
        or self._dx_profile is not None
        or self._dy_profile is not None
    ):
        _waveguide_stages._validate_waveguide_nu(
            checkpoint_segments, entries, eps_override, normalize, port_reference_sims, sigma_override, subpixel_smoothing,
        )
        from rfx.runners.nonuniform import _build_waveguide_port_config_nu
        try:
            _nu_grid = self._build_nonuniform_grid()
            _nu_cfgs = [
                _build_waveguide_port_config_nu(
                    self, _e, _nu_grid, jnp.asarray(freqs),
                    int(n_steps) if n_steps else 1)
                for _e in entries
            ]
            from rfx.preflight.waveguide import resolve_preflight_port_configs
            _nu_cfgs = resolve_preflight_port_configs(self, _nu_grid, _nu_cfgs,
                eps_override=eps_override, sigma_override=sigma_override)
        except (TimeoutError,):
            raise
        except Exception as _exc:  # noqa: BLE001
            import warnings as _w
            _w.warn(
                "compute_waveguide_s_matrix: could not evaluate the far-port "
                f"absorber advisory on the non-uniform lane ({_exc!r}). The "
                "absorber depth is therefore UNCHECKED for this run — verify "
                "the absorber has at least 8 graded cells by hand.", AccuracyWarning,
                stacklevel=2,
            )
        else:
            _warn_thin_absorber_vs_guide_wavelength(
                _nu_grid, _nu_cfgs, freqs, self._cpml_layers,
                self._boundary_spec,
            )
            from rfx.preflight import _live as _wg_warnings_nu
            self._preflight_waveguide_setup(
                _wg_warnings_nu.for_call(skip_info=skip_preflight), freqs=freqs, num_periods=num_periods,
                grid=_nu_grid, cfgs=_nu_cfgs,
                n_steps=int(n_steps) if n_steps else None,
            )

        _res_nu = self._compute_waveguide_s_matrix_nu(
            n_steps=n_steps,
            num_periods=num_periods,
            normalize=normalize,
            eps_override=eps_override,
            sigma_override=sigma_override,
            checkpoint_segments=checkpoint_segments,
            strict_passivity=strict_passivity,
        )
        release_inspection(self)
        return _res_nu

    _waveguide_stages._validate_waveguide_uniform(
        eps_override, is_tracer, normalize, port_reference_sims, self, sigma_override,
    )

    grid = conformal_solve.realized().grid if conformal_solve is not None else self._build_grid()
    _wg_sheet_specs: list = []
    _wg_pec_sheets: list = []
    _wg_pec_wires: list = []
    from rfx.model.conductors import solve_conductors, assembled_materials
    conductors = (conformal_solve.take() if conformal_solve is not None else solve_conductors(
        self, grid, realization_options=(subpixel_smoothing, conformal_pec)))
    base_materials, debye_spec, lorentz_spec, pec_mask_wg, pec_shapes, boundary_pec_shapes, _ = assembled_materials(
        conductors, sheet_specs=_wg_sheet_specs, pec_sheets=_wg_pec_sheets,
        pec_wires=_wg_pec_wires)
    _wg_pec_sheets = tuple(_wg_pec_sheets)
    _wg_pec_wires = tuple(_wg_pec_wires)
    _waveguide_stages._validate_waveguide_materials(
        conformal_pec, debye_spec, eps_override, lorentz_spec, pec_shapes, self, subpixel_smoothing,
    )
    if conformal_pec and subpixel_smoothing != "kottke_pec":
        from rfx.model.contact_cells import extend_to_contact
        base_materials = extend_to_contact(base_materials, grid, self, pec_shapes)
    from rfx.model.overrides import apply_material_overrides
    materials = apply_material_overrides(base_materials, eps_override=eps_override,
                                         sigma_override=sigma_override, keep_lumped=True)

    ref_materials_per_port, ref_pec_edge_masks_per_port, ref_pec_masks, ref_tensors_per_port = (
        _waveguide_stages._prepare_waveguide_references(grid, port_reference_sims, subpixel_smoothing))

    declared_steps = n_steps
    if n_steps is None:
        n_steps = grid.num_timesteps(num_periods=num_periods)
    from rfx.api._record_memory import admit_steps
    admit_steps(self, n_steps, subject="compute_waveguide_s_matrix", from_periods=declared_steps is None)
    from rfx.model.pole_stability import courant_budget
    _, debye, lorentz = self._init_dispersion(
        materials, grid.dt, debye_spec, lorentz_spec, budget=courant_budget(grid),
        field_dtype=resolve_field_dtype(self._precision) or jnp.float32,
        periodic=self._periodic_flags(), grid=grid)

    has_multimode, raw_cfgs, reference_medium = _waveguide_stages._prepare_waveguide_configs(
        _reference_medium, debye, entries, freqs, grid, lorentz, materials,
        n_steps, normalize, pec_mask_wg, ref_materials_per_port, ref_pec_masks, self, base_materials,
    )
    if normalize and port_reference_sims is None:
        from rfx.boundaries.waveguide_edges import refuse_walls_missing_from_reference
        refuse_walls_missing_from_reference(
            self, grid, lambda: declaration_variant(
                _empty_waveguide_reference(self), _waveguide_ports=list(self._waveguide_ports)), normalize=normalize)
    if normalize == "flux" and not has_multimode:
        warn_other_modes(raw_cfgs, [entry.name for entry in entries])

    def _flatten_cfgs(cfgs):
        out = []
        for c in cfgs:
            if isinstance(c, list):
                out.extend(c)
            else:
                out.append(c)
        return out

    flat0 = _flatten_cfgs(raw_cfgs)
    ref_t0 = flat0[0].src_t0
    ref_tau = flat0[0].src_tau
    need_unify = any(
        c.src_t0 != ref_t0 or c.src_tau != ref_tau for c in flat0[1:]
    )
    if need_unify and _incident_dc(flat0) is None:
        def unify(c):
            return c._replace(src_t0=ref_t0, src_tau=ref_tau, table_pulse=(c.src_t0, c.src_tau))
        raw_cfgs = [[unify(c) for c in cfg] if isinstance(cfg, list) else unify(cfg) for cfg in raw_cfgs]

    if subpixel_smoothing:
        from rfx.geometry.smoothing import refuse_pmc_smoothing
        refuse_pmc_smoothing(self, grid)
    from rfx.model.tensor_operands import (
        form_tensor_operands, finish_tensor_operands, finish_conformal_materials, form_reference_operands,
    )
    aniso_eps, aniso_inv_eps, conformal_weights, _unextendable, conformal_areas = form_tensor_operands(
        self, grid, materials, subpixel_smoothing=subpixel_smoothing,
        conformal=conformal_pec, conformal_min_weight=0.1,
        pec_shapes=pec_shapes, zero_inverse_on=pec_mask_wg, sigma_given=sigma_override is not None)
    if subpixel_smoothing:
        from rfx.geometry.smoothing import warn_unextendable_shapes
        warn_unextendable_shapes(_unextendable)
    from rfx.simulation import resolve_periodic
    if conformal_weights is not None:
        from rfx.model.materials import with_components
        materials = with_components(materials, grid, periodic=resolve_periodic(grid, None))
    from rfx.model.waveguide_modes import ports_on_cut_rows
    device_cfgs = ports_on_cut_rows(raw_cfgs, conformal_weights)
    _warn_thin_absorber_vs_guide_wavelength(
        grid, device_cfgs, freqs, self._cpml_layers, self._boundary_spec,
    )
    from rfx.preflight import _live as _wg_warnings
    self._preflight_waveguide_setup(
        _wg_warnings.for_call(skip_info=skip_preflight), freqs=freqs, num_periods=num_periods,
        grid=grid, cfgs=device_cfgs, n_steps=int(n_steps),
    )
    materials = finish_conformal_materials(materials, conformal_areas, conformal_weights)
    aniso_eps = finish_tensor_operands(materials, aniso_eps, conformal_weights)
    _wg_pec_edge_masks, _wg_geometry_pec_edges, _wg_sheet_ctx, aniso_inv_eps = _waveguide_stages._prepare_waveguide_conductors(
        conductors, subpixel_smoothing, conformal_weights, aniso_inv_eps,
        _wg_pec_sheets, _wg_pec_wires, resolve_periodic(grid, None))
    ref_aniso_eps, ref_aniso_inv_eps, ref_conformal = form_reference_operands(
        grid, materials, subpixel_smoothing=subpixel_smoothing,
        conformal_weights=conformal_weights, boundary_pec_shapes=boundary_pec_shapes,
        conformal_pec=conformal_pec, dtype=resolve_field_dtype(self._precision) or jnp.float32,
        reference_eps=float(reference_medium.eps_r))

    from rfx.model.realization_table import finish_table
    realization_record = finish_table(self, conductors, lane="waveguide_s_matrix")
    from typing import Callable, cast
    realization_result = cast(Callable[..., WaveguideSMatrixResult], WaveguideSMatrixResult)

    if has_multimode and _wg_sheet_ctx is not None:
        raise ValueError(
            "surface-impedance (surface_impedance_f0) sheets are not "
            "supported on the multimode waveguide S-matrix path"
            ": the multimode extractors do not thread the "
            "sheet operator ctx, so the runs would silently simulate "
            "NO sheet. Use n_modes=1 ports or drop the f0 sheet.")
    if has_multimode:
        s_params, reference_planes, port_names_mm, port_directions_mm, settling_db_mm, settling_details_mm = _waveguide_stages._extract_waveguide_multimode(
            _homogeneous_reference_materials, _wg_pec_edge_masks, aniso_eps, aniso_inv_eps, conformal_weights, debye, entries,
            extract_multimode_s_matrix, extract_multimode_s_matrix_flux, grid, lorentz, materials, n_steps, normalize,
            np, raw_cfgs, ref_aniso_eps, ref_aniso_inv_eps, ref_conformal, reference_medium, resolve_reported_planes,
            self, waveguide_plane_positions, debye_spec, lorentz_spec, subpixel_smoothing,
        )
        _warn_if_ringdown_truncated(
            settling_db_mm, tuple(port_names_mm), n_steps=declared_steps,
            num_periods=None if declared_steps else float(num_periods),
            witnesses=settling_details_mm)
        _res_mm = realization_result(
            realized_geometry=realization_record,
            s_params=s_params,
            freqs=jnp.asarray(freqs),
            port_names=tuple(port_names_mm),
            incident_dc=_incident_dc(flat0),
            port_directions=tuple(port_directions_mm),
            reference_planes=reference_planes,
            settling_db=settling_db_mm, settling_witness=tuple(settling_details_mm),
        )
        completed = _finalize_sparam_result(
            _res_mm,
            refused_positions=_refused_waveguide_positions(_flatten_cfgs(device_cfgs)),
            extractor="compute_waveguide_s_matrix",
            strict=strict_passivity,
            check_reciprocity=True,
            passivity_tol=2.0 if normalize is False else 0.10,
        )
        release_inspection(self)
        return completed

    cfgs = raw_cfgs

    if port_reference_sims is not None:
        _warn_junction_probe_clearance(
            grid, cfgs, conductivity_envelope(materials),
            [conductivity_envelope(m) for m in ref_materials_per_port], freqs,
            device_pec_edges=_wg_geometry_pec_edges,
            ref_pec_edges=ref_pec_edge_masks_per_port,
            device_media=(materials.eps_r, materials.mu_r),
            ref_media=[(m.eps_r, m.mu_r) for m in ref_materials_per_port],
        )

    def _slices_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return max(a[0], b[0]) < min(a[1], b[1])

    ref_shifts = _waveguide_stages._prepare_waveguide_apertures(
        _slices_overlap, cfgs, entries, resolve_reported_planes, waveguide_plane_positions,
    )

    _pec_axes = None

    from rfx.measurement.echo_bound import runner_echo_bound
    from rfx.measurement.read_bins import declared_read_bins
    echo_bound = runner_echo_bound(self, grid, materials, freqs=declared_read_bins(self, waveguide_ports=cfgs, include_monitors=False), waveguide_ports=device_cfgs,
        debye=debye_spec, lorentz=lorentz_spec, smoothing=subpixel_smoothing)
    settling_details = []
    if normalize == "flux":
        from rfx.core.yee import init_materials as _init_vacuum_materials
        ref_materials = _homogeneous_reference_materials(grid.shape, reference_medium, dtype=resolve_coefficient_dtype(self._precision))
        s_params = extract_waveguide_s_matrix_flux(
            grid,
            materials,
            ref_materials,
            cfgs,
            n_steps,
            boundary="cpml",
            cpml_axes=grid.cpml_axes,
            pec_axes=_pec_axes,
            debye=debye,
            lorentz=lorentz,
            ref_debye=None,
            ref_lorentz=None,
            ref_shifts=ref_shifts,
            aniso_eps=aniso_eps,
            ref_aniso_eps=ref_aniso_eps, ref_conformal=ref_conformal,
            conformal_weights=conformal_weights,
            aniso_inv_eps=aniso_inv_eps,
            ref_aniso_inv_eps=ref_aniso_inv_eps,
            ref_materials_per_port=ref_materials_per_port, ref_tensors_per_port=ref_tensors_per_port,
            pec_edge_masks=_wg_pec_edge_masks,
            ref_pec_edge_masks_per_port=ref_pec_edge_masks_per_port,
            checkpoint_segments=checkpoint_segments,
            return_settling=True, settling_details=settling_details, echo_bound=echo_bound,
            sheet_impedance=_wg_sheet_ctx,
            field_dtype=self._resolve_field_dtype(),
        )
        s_params, settling_db = s_params
    elif normalize:
        from rfx.core.yee import init_materials as _init_vacuum_materials
        ref_materials = _homogeneous_reference_materials(grid.shape, reference_medium, dtype=resolve_coefficient_dtype(self._precision))
        s_params = extract_waveguide_s_params_normalized(
            grid,
            materials,
            ref_materials,
            cfgs,
            n_steps,
            boundary="cpml",
            cpml_axes=grid.cpml_axes,
            pec_axes=_pec_axes,
            debye=debye,
            lorentz=lorentz,
            ref_debye=None,
            ref_lorentz=None,
            ref_shifts=ref_shifts,
            aniso_eps=aniso_eps,
            ref_aniso_eps=ref_aniso_eps, ref_conformal=ref_conformal,
            conformal_weights=conformal_weights,
            aniso_inv_eps=aniso_inv_eps,
            ref_aniso_inv_eps=ref_aniso_inv_eps,
            pec_edge_masks=_wg_pec_edge_masks,
            checkpoint_segments=checkpoint_segments,
            return_settling=True, settling_details=settling_details, echo_bound=echo_bound,
            sheet_impedance=_wg_sheet_ctx,
            field_dtype=self._resolve_field_dtype(),
        )
        s_params, settling_db = s_params
    else:
        s_params, settling_db = extract_waveguide_s_matrix(
            grid,
            materials,
            cfgs,
            n_steps,
            boundary="cpml",
            cpml_axes=grid.cpml_axes,
            pec_axes=_pec_axes,
            debye=debye,
            lorentz=lorentz,
            ref_shifts=ref_shifts,
            aniso_eps=aniso_eps,
            conformal_weights=conformal_weights,
            aniso_inv_eps=aniso_inv_eps,
            pec_edge_masks=_wg_pec_edge_masks,
            checkpoint_segments=checkpoint_segments,
            return_settling=True, settling_details=settling_details, echo_bound=echo_bound,
            sheet_impedance=_wg_sheet_ctx,
            field_dtype=self._resolve_field_dtype(),
        )
    reference_planes = np.array(
        [
            resolve_reported_planes(entry, cfg).reference
            for entry, cfg in zip(entries, cfgs)
        ],
        dtype=float,
    )
    _port_names = tuple(entry.name for entry in entries)
    settling_db = np.asarray(settling_db, dtype=float)
    _warn_if_ringdown_truncated(
        settling_db, _port_names, num_periods=None if declared_steps else float(num_periods),
        n_steps=declared_steps, witnesses=settling_details,
    )
    _ph_rms, _ph_meta = _waveguide_s21_phase_residual(
        s_params, freqs, reference_planes, device_cfgs, normalize=normalize,
    )
    _res_sm = realization_result(
        realized_geometry=realization_record,
        s_params=s_params,
        freqs=jnp.asarray(freqs),
        port_names=_port_names,
        incident_dc=_incident_dc(cfgs),
        port_directions=tuple(entry.direction for entry in entries),
        reference_planes=reference_planes,
        settling_db=settling_db, settling_witness=tuple(settling_details),
        s21_phase_residual_deg_rms=_ph_rms,
        s21_phase_residual_meta=_ph_meta,
    )
    completed = _finalize_sparam_result(
        _res_sm,
        refused_positions=_refused_waveguide_positions(device_cfgs),
        extractor="compute_waveguide_s_matrix",
        strict=strict_passivity,
        check_reciprocity=True,
        passivity_tol=2.0 if normalize is False else 0.10,
    )
    release_inspection(self)
    return completed


def _reference_medium(cfgs, normalize):
    from rfx.model.waveguide_modes import PortMedium
    media = [c.medium for group in cfgs for c in (group if isinstance(group, list) else [group])]
    if normalize and any(m != media[0] for m in media[1:]):
        raise ValueError("Waveguide normalize=True/'flux' requires all ports to share one medium.")
    return media[0] if media else PortMedium()


def _homogeneous_reference_materials(shape, medium, *, dtype):
    from rfx.core.yee import MaterialArrays
    from rfx.model.waveguide_modes import PortMedium
    dtype = jnp.promote_types(jnp.float32, dtype)
    ones = jnp.ones(shape, dtype=dtype)
    materials = MaterialArrays(eps_r=ones, sigma=jnp.zeros(shape, dtype=dtype),
                               mu_r=ones, sigma_film=None)
    if medium == PortMedium():
        return materials
    return materials._replace(eps_r=jnp.full(shape, medium.eps_r, dtype=materials.eps_r.dtype),
                              mu_r=jnp.full(shape, medium.mu_r, dtype=materials.mu_r.dtype))


def _empty_waveguide_reference(self, medium=None):
    """Build a straight guide at the resolved port medium."""
    reference = declaration_at_dx(
        self, caller="the waveguide empty-guide reference", pin_resolved_mesh=True)
    reset_device_declarations(reference)

    from rfx.model.waveguide_modes import PortMedium
    if medium is not None and medium != PortMedium():
        from rfx import Box
        reference.add_material("waveguide_reference_fill", eps_r=medium.eps_r, mu_r=medium.mu_r)
        extent = max(self._domain) + 1.0
        reference.add(Box((-extent,) * 3, (extent,) * 3), material="waveguide_reference_fill")
    return reference


def _compute_waveguide_s_matrix_nu(
    self,
    *,
    n_steps: int | None,
    num_periods: float,
    normalize: bool,
    eps_override=None,
    sigma_override=None,
    checkpoint_segments: int | None = None,
    strict_passivity: bool = False,
) -> WaveguideSMatrixResult:
    """Non-uniform-mesh two-run S-matrix extraction.

    Drives each port in turn, running device + homogeneous-reference
    scans through ``run_nonuniform_path`` so ``dx_profile`` /
    ``dy_profile`` / ``dz_profile`` actually flow into the Yee update. The per-port
    drive uses a private declaration variant with zero ``amplitude`` on
    non-driven entries; the caller's port list remains unchanged. The reference's
    whole domain has the shared port medium. Unequal port media are refused before launching either scan.

    Current scope (matches the uniform path minus a few niceties):
      - ``normalize=True`` or ``normalize='flux'``.
      - Single-mode ports (``n_modes == 1``) only.
      - ``eps_override`` / ``sigma_override`` (the differentiable AD
        design variable) are wired only for ``normalize='flux'``: they
        are threaded into the *device* run so the traced eps flows
        through the jnp-native flux extraction and back to the
        S-matrix gradient. The reference holds the medium of the ports in this run. They are
        rejected for ``normalize=True`` (its diagonal a_inc_ref
        denominator carries the band-edge fragility).

    Extracts ``a_inc`` / ``b_out`` via the same
    port-wave helper as the uniform path and
    assembles one S at the declared planes: transmission divides by the
    driven port's reference incident wave, and reflection first subtracts
    its reference outgoing wave. One-way Yee dispersion remains, as on
    ``normalize=False``. See ``extract_waveguide_s_params_normalized``.
    """
    self._refuse_conformal_boundary(
        "non-uniform waveguide S-matrix",
        entry="compute_waveguide_s_matrix()",
        instead="use compute_waveguide_s_matrix() on a uniform mesh "
                "(no dx/dy/dz profile)")
    if self._interface_eps == "dual_average":
        raise ValueError("interface_eps='dual_average' is not supported on the S-parameter NU lane")
    from rfx.runners.nonuniform import run_nonuniform_path
    from rfx.measurement.waveguide_s import _port_waves, flux_column, refuse_another_reference_medium
    from rfx.model.waveguide_medium import _at_hand
    from rfx.sources.waveguide_port import waveguide_plane_positions

    _flux_mode = (normalize == "flux")
    if not normalize:
        raise NotImplementedError(
            "compute_waveguide_s_matrix(normalize=False) is not yet "
            "supported on the non-uniform mesh path; use normalize=True, "
            "normalize='flux', or drop the dx/dy/dz profiles to stay on "
            "the uniform lane."
        )

    entries = list(self._waveguide_ports)
    if any(entry.n_modes > 1 for entry in entries):
        raise NotImplementedError(
            "Multi-mode waveguide ports are not yet supported on the "
            "non-uniform mesh path."
        )

    n_ports = len(entries)

    pec_set = (self._boundary_spec.pec_faces()
               if self._boundary_spec is not None else None) or set()
    pmc_set = (self._boundary_spec.pmc_faces()
               if self._boundary_spec is not None else None) or set()

    def _axis_fully_closed(ax: str) -> bool:
        return {f"{ax}_lo", f"{ax}_hi"}.issubset(pec_set | pmc_set)

    cpml_axes = "".join(
        ax for ax in "xyz"
        if ax not in (self._periodic_axes or "")
        and not _axis_fully_closed(ax)
    )
    grid = self._build_nonuniform_grid(cpml_axes=cpml_axes)
    declared_steps = n_steps
    if n_steps is None:
        n_steps = steps_for_periods(grid.dt, self._freq_max, num_periods)
    from rfx.api._record_memory import admit_steps
    admit_steps(self, n_steps, subject="compute_waveguide_s_matrix", from_periods=declared_steps is None)

    from rfx.preflight.waveguide import resolve_preflight_port_configs
    from rfx.runners.nonuniform import _build_waveguide_port_config_nu
    from rfx.preflight.waveguide import resolve_waveguide_port_freqs
    medium_cfgs = [_build_waveguide_port_config_nu(
        self, e, grid, resolve_waveguide_port_freqs(self, e), n_steps) for e in entries]
    medium_cfgs = resolve_preflight_port_configs(
        self, grid, medium_cfgs, eps_override=_at_hand(eps_override), sigma_override=_at_hand(sigma_override))
    warn_power_waves(medium_cfgs)
    if _flux_mode:
        warn_other_modes(medium_cfgs, [entry.name for entry in entries])
    reference = _empty_waveguide_reference(self, _reference_medium(medium_cfgs, normalize))
    from rfx.boundaries.waveguide_edges import refuse_walls_missing_from_reference
    refuse_walls_missing_from_reference(
        self, grid, lambda: declaration_variant(reference, _waveguide_ports=entries), normalize=normalize)

    port_freqs = resolve_waveguide_port_freqs(self, entries[0])
    for entry in entries[1:]:
        other = resolve_waveguide_port_freqs(self, entry)
        if other.shape != port_freqs.shape or not np.allclose(
            np.asarray(other), np.asarray(port_freqs)
        ):
            raise ValueError(
                "waveguide S-matrix requires matching frequency grids on all ports"
            )

    s_columns: list[list] = []
    settling_runs: list[float] = []
    settling_details = []
    ref_shifts: tuple[float, ...] | None = None
    reference_planes: list[float] = []
    final_cfgs: list | None = None

    original_entries = list(entries)
    for drive_idx in range(n_ports):
        port_freqs, run_entries = _waveguide_stages.prepare_nu_drive_entries(
            original_entries, drive_idx, port_freqs, calculator_drive, eps_override, sigma_override)

        from rfx.simulation import _nearest_divisor
        _ckpt_every = None
        if checkpoint_segments is not None and checkpoint_segments > 1:
            _ck = _nearest_divisor(n_steps, max(1, n_steps // int(checkpoint_segments)))
            if 0 < _ck < n_steps:
                _ckpt_every = _ck
        device = declaration_variant(self, _waveguide_ports=run_entries,
                                     _ntff=None, _ntff_witness=None, _energy_windows=[])
        dev_result = run_nonuniform_path(
            device, n_steps=n_steps,
            eps_override=eps_override,
            sigma_override=sigma_override,
            attach_waveguide_flux=_flux_mode, waveguide_reference_only=True,
            checkpoint_every=_ckpt_every,
        )
        ref_variant = declaration_variant(reference, _waveguide_ports=list(run_entries))
        ref_result = run_nonuniform_path(
            ref_variant, n_steps=n_steps, attach_waveguide_flux=_flux_mode, waveguide_reference_only=True,
        )

        dev_wg = dev_result.waveguide_ports or {}
        ref_wg = ref_result.waveguide_ports or {}
        if len(dev_wg) != n_ports or len(ref_wg) != n_ports:
            raise RuntimeError(
                "NU waveguide S-matrix expected one final cfg per "
                "port on both device and reference runs"
            )
        refuse_another_reference_medium(
            [ref_wg[e.name] for e in original_entries], [dev_wg[e.name] for e in original_entries])

        value, detail = _paired_column_settling(
            [dev_wg[e.name] for e in original_entries],
            [ref_wg[e.name] for e in original_entries],
            drive_index=drive_idx, device_echo_bound=dev_result.settling_echo_bound,
            reference_echo_bound=ref_result.settling_echo_bound, freq_max=self._freq_max)
        settling_runs.append(value)
        settling_details.append(detail)

        if ref_shifts is None:
            shifts = []
            for entry in original_entries:
                cfg = dev_wg[entry.name]
                planes = waveguide_plane_positions(cfg)
                desired = resolve_reported_planes(entry, cfg, grid=grid).reference
                reference_planes.append(desired)
                shifts.append(desired - planes["reference"])
            ref_shifts = tuple(shifts)
            final_cfgs = [dev_wg[e.name] for e in original_entries]

        drive_name = original_entries[drive_idx].name
        a_inc_ref, b_own_ref = _port_waves(
            ref_wg[drive_name], ref_shift=ref_shifts[drive_idx],
        )

        if _flux_mode:
            F_ref = ref_result.waveguide_port_flux
            F_dev = dev_result.waveguide_port_flux
            if F_ref is None or F_dev is None:
                raise RuntimeError(
                    "normalize='flux' on the NU path requires "
                    "per-port flux spectra; run_nonuniform_path did "
                    "not return waveguide_port_flux."
                )
            s_columns.append(flux_column(
                [dev_wg[e.name] for e in original_entries], F_dev, ref_wg[drive_name], F_ref[drive_idx],
                (a_inc_ref, b_own_ref), drive_idx, ref_shifts, _port_waves))
            continue

        b_out_ref, b_out_dev = [], []
        for recv_idx in range(n_ports):
            recv_name = original_entries[recv_idx].name
            _, b_ref = _port_waves(
                ref_wg[recv_name], ref_shift=ref_shifts[recv_idx],
            )
            _, b_dev = _port_waves(
                dev_wg[recv_name], ref_shift=ref_shifts[recv_idx],
            )
            b_out_ref.append(b_ref)
            b_out_dev.append(b_dev)
        s_columns.append(assemble_normalized_waveguide_column(
            b_out_dev, b_out_ref, a_inc_ref, drive_idx,
            port_cfgs=[dev_wg[e.name] for e in original_entries],
            xp=jnp,
        ))


    settling_db = np.asarray(settling_runs, dtype=float)
    _warn_if_ringdown_truncated(
        settling_db, tuple(e.name for e in original_entries), witnesses=settling_details,
        num_periods=None if declared_steps else float(num_periods),
        n_steps=declared_steps,
    )
    _s_params_nu = jnp.stack(
        [jnp.stack(col) for col in s_columns], axis=1)
    _reference_planes_nu = np.asarray(reference_planes, dtype=float)
    _ph_rms_nu, _ph_meta_nu = _waveguide_s21_phase_residual(
        _s_params_nu, port_freqs, _reference_planes_nu, final_cfgs or [],
        normalize=normalize,
    )
    result = WaveguideSMatrixResult(
        s_params=_s_params_nu,
        freqs=jnp.asarray(port_freqs),
        port_names=tuple(e.name for e in original_entries),
        incident_dc=_incident_dc(medium_cfgs),
        port_directions=tuple(e.direction for e in original_entries),
        reference_planes=_reference_planes_nu,
        settling_db=settling_db, settling_witness=tuple(settling_details),
        s21_phase_residual_deg_rms=_ph_rms_nu,
        s21_phase_residual_meta=_ph_meta_nu,
    )
    return _finalize_sparam_result(
        result,
        refused_positions=_refused_waveguide_positions(final_cfgs),
        extractor="compute_waveguide_s_matrix",
        strict=strict_passivity,
        check_reciprocity=True,
        passivity_tol=2.0 if normalize is False else 0.10,
    )


compute_waveguide_s_matrix.__qualname__ = "_SparamMixin.compute_waveguide_s_matrix"
compute_waveguide_s_matrix.__wrapped__.__qualname__ = "Simulation.compute_waveguide_s_matrix"
_compute_waveguide_s_matrix_nu.__qualname__ = (
    "_SparamMixin._compute_waveguide_s_matrix_nu"
)
