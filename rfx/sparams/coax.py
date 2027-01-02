"""Coaxial S-matrix calculators.

``compute_coaxial_line_reflection``, ``compute_coaxial_two_port`` and ``compute_coax_msl_transition`` are
module-level functions whose first parameter ``self`` is the ``Simulation`` instance. ``rfx.api._sparams`` binds
them to ``_SparamMixin`` as methods, preserving bound-method behaviour.

The move is gated on bit identity of the S arrays every leg returns
(``tests/locks/test_sparams_split_bit_identity.py``).

Import contract, inherited from ``rfx.api._sparams``: the result dataclasses
come from the LEAF module ``rfx.api._spec``, never from the ``rfx.api``
package itself, which keeps ``rfx/api/__init__.py`` the sole composition
point. The bodies' function-local imports (including
``rfx.api._preflight``) stay inside the functions exactly as they were, so
they do not run at import time.
"""

from __future__ import annotations

from rfx.measurement.calculator_drive import calculator_drive
from rfx.measurement.calculator_plan import coax_plane_voltages
from rfx.measurement.ports import msl_voltage_owner
from rfx.sparams._coax_plane_measurement import coax_plane_measurement

from rfx.sparams import _coax_msl_stages, _coax_oneport_record, _settling_groups
from rfx.sparams._coax_messages import COAX_MSL_TRANSITION_REFUSAL_HINT
from rfx.sparams._coax_status import coax_extraction_status
from rfx.sparams._coax_flux import refuse_feed_region_flux
from rfx.sparams._coax_calculator_layout import reflection_layout, two_port_layout, probe_count_12

from rfx.errors import AccuracyWarning, RfxRefusal
from rfx.preflight.realization import release_inspection

from rfx.preflight.line_stub import line_stub_admission as _line_stub_admit
from rfx.sparams.passivity_warning import warn_if_singular_value_exceeds_one
from rfx.model.conductors import coax_declared_conductors, coax_kernel_conductors
from rfx.model.coax_line import CoaxLineEnd, build_coax_line
from rfx.model.coax_stamp import coax_open_end_cells, scale_coaxial_impedance

import warnings

import jax
import jax.numpy as jnp
import numpy as np

from rfx.sources.sources import GaussianPulse

from rfx.api._spec import (
    CoaxialLineReflectionResult,
    CoaxialTwoPortResult,
    CoaxMSLTransitionResult,
)

from rfx.sparams._common import (
    _msl_cell_profile,
    msl_modal_voltage,
    _validate_extra_flux_monitor_entries,
    _warn_if_ringdown_truncated,
    _finalize_sparam_result,
    _assemble_coaxial_two_port_from_voltages,
    _ladder_split_witness,
    _assemble_coax_msl_transition_from_voltages,
)
from rfx.sparams._port_reference import (coax_two_port_line_waves,
    renormalize_power_waves, warn_line_reference_mismatch)


from rfx.sparams._coax_admission import _require_absorption_on_every_axis, admit_coax_entry
from rfx.sparams.coax_geometry import _coax_pec_edge_masks


def _line_frequencies(freqs, n_freqs, freq_min, freq_max):
    """Keep the historical upper edge when it spans a band at probe precision."""
    from rfx.measurement.coax_port import refuse_bins_outside_band
    from rfx.model.coax_planes import coax_freq_min

    if freqs is None:
        low = coax_freq_min(freq_min, freq_max)
        high = 0.6 * freq_max
        if np.float32(low) >= np.float32(high):
            freqs = np.linspace(low, freq_max, int(n_freqs), dtype=np.float32)
        else:
            freqs = jnp.linspace(low, high, int(n_freqs), dtype=jnp.float32)
    bins = jnp.asarray(freqs, dtype=jnp.float32)
    refuse_bins_outside_band(bins, freq_min, freq_max)
    return bins


def compute_coaxial_line_reflection(
    self,
    *,
    termination: str = "short",
    n_steps: int = 6000,
    freqs: jnp.ndarray | None = None,
    n_freqs: int = 11,
    field_scale: float = 1.0e4,
    cpml_axes: str | None = None,
    dut_offset_cells: int = 4,
    probe_count: int | None = None,
    probe_start_cells: int | None = None,
    probe_spacing_cells: int | None = None,
    feed_impedance: float | None = None,
    dut_impedance: float | None = None,
    eps_scale: "jnp.ndarray | float | None" = None,
    layout_tolerance: float | None = None,
) -> "CoaxialLineReflectionResult":
    """One-port coaxial reflection on a real transmission line (broad-E5).

    Builds a coextensive coax line (face='top', pin along -z) terminated in a
    matched resistive feed near the +z boundary, drives a TEM TFSF source one
    cell below the feed, and reflects off a calibration ``termination`` at the
    -z end: ``"short"`` (Γ=-1), ``"open"`` (Γ=+1), or ``"matched"`` (Γ→0).
    A matched load has the analytic impedance of the PTFE line, whatever
    ``feed_impedance`` is; ``eps_scale`` changes the line and not this load.
    With ``termination="matched"`` and ``dut_impedance=R`` the DUT is instead a
    known resistive load (analytic ``Γ=(R-Z0)/(R+Z0)``) — used by the broad-E5
    envelope to test non-trivial reflection magnitudes against exact truth.
    The reflection is read from the modal voltage ``V(z)=∫E_r dr`` sampled at
    ``probe_count`` equally spaced planes and a matrix-pencil estimate of the
    complex propagation constant (β self-measured, Z0-free).

    The single-plane coaxial lane (V/I in a closed PEC box, which gave a
    non-physical |S11| > 1) was removed; this method uses an absorbing CPML
    feed so a real line exists. **Resolution recipe**: keep ≥~4 cells across the
    (outer-inner) annulus (raise ``freq_max`` to shrink ``dx``); the result
    ``status`` reports ``"under_resolved"`` below ~3.5 cells, and ``"passed"`` only when
    the record also passes its settling check.

    The conductors deliberately stop ~2 cells short of the +z PML — running
    PEC into CPML is numerically unstable.

    The line sits in open space: the run absorbs on all three axes
    (``cpml_axes=None`` reads the grid; all three axes are required), so what
    leaves the DUT termination is absorbed as it would radiate from a cable.
    The source end is closed by a PEC cap with the pin trimmed behind its feed. ``cpml_axes="z"`` is refused: it left the lateral
    pads as vacuum backed by the PEC grid faces, a closed metal can that held
    that field, and the open's |S11| rose above 1 and grew with the record.

    The enclosing :class:`Simulation` must use float32 precision and the
    three-dimensional, second-order uniform Yee solver with
    ``boundary="cpml"`` and ``cpml_layers > 0``. Unsupported precision,
    solver, grid, boundary, TFSF, and refinement settings raise before the
    grid is built. The run requires positive CPML thickness on all six faces
    and no periodic-axis override, and the line's conductors must keep at
    least one whole cell from every lateral absorber (the stamper refuses a
    line without that room).

    This method constructs its own coaxial line, TEM source, DFT planes, and
    termination. Do not add separate geometry, thin conductors, lumped RLC
    elements, probes or field monitors, or NTFF boxes; those registrations
    are rejected rather than ignored. Use the documented :class:`Simulation`, port, and method
    arguments instead.

    The registered coaxial port supplies its x/y centre, ``face``, inner
    and outer radii, and excitation waveform. The method derives its axial
    layout internally, so the port's z coordinate and ``pin_length`` do not
    place the line, and the port's ``impedance`` does not set either load.
    Use ``feed_impedance`` for the feed and ``dut_impedance`` only with
    ``termination="matched"``. ``probe_count`` must be 12 or omitted,
    and every requested plane must fit between the DUT and
    source; otherwise the method raises before starting the FDTD run.

    Differentiable (``eps_scale``)
    ------------------------------
    Pass ``eps_scale`` (a scalar or ``(nx, ny, nz)`` ``jnp`` array) to make
    the reflection differentiable w.r.t. the dielectric under ``jax.grad``.
    It MULTIPLIES the stamped ``eps_r`` (``eps_r <- eps_r * eps_scale``),
    applied AFTER the numpy conductor/dielectric stamps so the fixed geometry
    (PTFE fill in ``eps_r``, PEC pin/shell in ``sigma``) is preserved and only
    modulated — a well-conditioned design channel (unlike replacing the fill
    with air). When provided, the field→voltage→reflection assembly runs on
    the ``jax.numpy`` path (``coaxial_line_plane_voltage_jnp`` + the traced
    extractor) so the gradient flows design → FDTD → DFT planes → Γ. With
    ``eps_scale=None`` the result is byte-identical to the validated numpy
    path. The AD↔FD gate is ``tests/unit/autodiff/test_coax_end_to_end_ad.py``.
    """

    admit_coax_entry("Simulation.compute_coaxial_line_reflection", locals())
    if self._boundary != "cpml" or self._cpml_layers <= 0:
        raise ValueError(
            "compute_coaxial_line_reflection() requires boundary='cpml' "
            "with cpml_layers > 0 for its absorbing feed."
        )
    _require_absorption_on_every_axis(
        self, cpml_axes, "compute_coaxial_line_reflection")
    if self._periodic_axes:
        raise ValueError(
            "compute_coaxial_line_reflection() does not support periodic "
            "boundary axes."
        )
    if any(token != "cpml" for _, _, token in self._boundary_spec.faces()):
        raise ValueError(
            "compute_coaxial_line_reflection() requires CPML tokens on all "
            "six boundary faces; mixed BoundarySpec faces are not supported."
        )
    if self._mode != "3d":
        raise ValueError(
            "compute_coaxial_line_reflection() requires mode='3d'."
        )
    if self._solver != "yee":
        raise ValueError(
            "compute_coaxial_line_reflection() supports solver='yee' only; "
            "Only solver='yee' is supported."
        )
    if self._precision != "float32":
        raise ValueError("compute_coaxial_line_reflection() requires precision='float32'.")
    if self._stencil_order != 2:
        raise ValueError(
            "compute_coaxial_line_reflection() requires stencil_order=2."
        )
    if self._tfsf is not None:
        raise ValueError(
            "compute_coaxial_line_reflection() creates its own TEM TFSF "
            "source and does not accept an existing TFSF source."
        )
    declared_mesh = self._declared_mesh
    if any(declared_mesh[name] is not None for name in (
        "_dx_profile", "_dy_profile", "_dz_profile"
    )):
        raise RfxRefusal(
            "compute_coaxial_line_reflection() supports only a uniform Yee "
            "grid; dx_profile, dy_profile, and dz_profile are not supported."
        )
    if self._refinement is not None:
        raise ValueError(
            "compute_coaxial_line_reflection() does not support SBP-SAT "
            "refinement; remove add_refinement() from this simulation."
        )
    if self._geometry or self._thin_conductors:
        raise RfxRefusal(
            "compute_coaxial_line_reflection() constructs the complete line "
            "geometry; registered geometry and thin conductors are not "
            "supported. Use the documented Simulation, port, and method "
            "arguments instead."
        )
    if self._lumped_rlc:
        raise ValueError(
            "compute_coaxial_line_reflection() does not support registered "
            "lumped RLC elements."
        )
    if self._probes or self._dft_planes or self._flux_monitors or self._ntff:
        raise ValueError(
            "compute_coaxial_line_reflection() does not consume registered "
            "probes, DFT planes, flux monitors, or NTFF boxes."
        )

    from rfx.probes.probes import init_dft_plane_probe
    from rfx.sources.coaxial_port import (
        CoaxialPort as _CoaxPort,
        build_coaxial_tem_plane_source_specs,
        coaxial_line_plane_voltage,
        coaxial_line_plane_voltage_jnp,
        coaxial_line_reflection_from_plane_voltages,
        coaxial_tem_characteristic_impedance,
        stamp_coaxial_line,
        stamp_coaxial_short_plane,
        stamp_coaxial_annular_resistor,
    )

    if termination not in ("short", "open", "matched"):
        raise ValueError(
            f"termination must be 'short', 'open' or 'matched', got {termination!r}"
        )
    if dut_impedance is not None and termination != "matched":
        raise ValueError(
            "dut_impedance is used only with termination='matched'; remove "
            "it for short or open terminations."
        )
    if termination == "short" and dut_offset_cells < 1:
        raise RfxRefusal(
            f"compute_coaxial_line_reflection(termination='short'): dut_offset_cells={dut_offset_cells} "
            "puts the short inside the absorber; use dut_offset_cells >= 1"
        )
    probe_count_12(probe_count)
    if len(self._coaxial_ports) != 1:
        raise ValueError(
            "compute_coaxial_line_reflection() is a one-port method; register "
            "exactly one add_coaxial_port()."
        )
    if (
        self._ports or self._waveguide_ports or self._floquet_ports or self._msl_ports
    ):
        raise NotImplementedError(
            "compute_coaxial_line_reflection() is defined only for a single "
            "add_coaxial_port(...) family."
        )
    port = self._coaxial_ports[0]
    if port.face != "top":
        raise NotImplementedError(
            "compute_coaxial_line_reflection() currently supports face='top' "
            "(pin along -z, DUT at the -z end); face='bottom' is symmetric and "
            "not yet wired."
        )

    from rfx.runners._admission import admit
    admit(self, "coaxial_line_reflection")

    _line_stub_scope = _line_stub_admit(self, freqs)
    grid = self._build_grid()
    nz = grid.shape[2]
    dz = float(grid.dx)
    center_xy = (float(port.position[0]), float(port.position[1]))
    a, b = float(port.pin_radius), float(port.outer_radius)

    z_dut, end = reflection_layout(grid, port, self._freq_max,
        dut_offset_cells=dut_offset_cells, layout_tolerance=layout_tolerance,
        probe_count=probe_count, probe_start_cells=probe_start_cells,
        probe_spacing_cells=probe_spacing_cells, eps_scale=eps_scale)
    z_hi_coax, z_feed, z_src, probes_z = end.cap, end.feed, end.source, list(end.planes)

    z_tem = coaxial_tem_characteristic_impedance(a, b)
    R_feed = float(feed_impedance) if feed_impedance is not None else float(z_tem)
    R_dut = float(dut_impedance) if dut_impedance is not None else float(z_tem)

    materials, _, _ = self._build_materials(grid)
    def finish_line(materials, shell_inner, pec_cells, impedance_scale):
        """Keep DUT stamps in the calculator before source profile construction."""
        if termination == "short":
            materials, short_cells = stamp_coaxial_short_plane(
                grid, materials, center_xy=center_xy, z_index=z_dut - 1, outer_radius=b,
            )
            pec_cells = pec_cells | short_cells
        else:
            stray = coax_open_end_cells(grid, center_xy, shell_inner, z_dut)
            materials = scale_coaxial_impedance(materials, impedance_scale, stray, pec_cells)
        if termination == "matched":
            materials = stamp_coaxial_annular_resistor(
                grid, materials, center_xy=center_xy, z_index=z_dut, pin_radius=a,
                outer_radius=b, target_impedance=R_dut * impedance_scale, shell_inner_radius=shell_inner,
                pec_cell_mask=pec_cells,
            )
        if eps_scale is not None:
            materials = materials._replace(eps_r=materials.eps_r * jnp.asarray(eps_scale))
        return materials, pec_cells

    src_port = _CoaxPort(
        position=(center_xy[0], center_xy[1], (z_src - grid.pad_z_lo) * dz),
        face="top", pin_length=dz, pin_radius=a, outer_radius=b,
        impedance=port.impedance,
        excitation=port.excitation if calculator_drive(True) else None,
    )
    from rfx.api._record_memory import admit_steps
    admit_steps(self, n_steps, subject="compute_coaxial_line_reflection", from_periods=False)
    line = build_coax_line(
        grid, materials, center_xy=center_xy, pin_radius=a, outer_radius=b,
        z_lo_index=z_dut, z_hi_index=z_hi_coax,
        ends=[CoaxLineEnd(z_feed, z_src,
                          tuple(probes_z), R_feed, src_port, shielded=True)],
        n_steps=n_steps, field_scale=field_scale, finish_line=finish_line,
        stamp_line=stamp_coaxial_line, stamp_resistor=stamp_coaxial_annular_resistor,
        build_source=build_coaxial_tem_plane_source_specs,
    )
    materials, pec_cells, stamp_entities = line.materials, line.pec_cells, line.conductor_entities
    spec = line.ends[0].source_spec

    freqs = _line_frequencies(freqs, n_freqs, port.freq_min, self._freq_max)
    planes = []
    for z in probes_z:
        for comp in ("ex", "ey"):
            planes.append(
                init_dft_plane_probe(
                    axis=2, index=int(z), component=comp, freqs=freqs,
                    grid_shape=grid.shape, dft_total_steps=int(n_steps),
                )
            )
    conductors = coax_kernel_conductors(self, grid, materials, pec_cells,
        _coax_pec_edge_masks(pec_cells), stamp_entities)
    result, settling_db, settling_witness = _coax_oneport_record.run_reflection_record(
        grid, materials, int(n_steps), spec=spec, conductors=conductors,
        cpml_axes=cpml_axes, planes=planes, probes_z=probes_z, center_xy=center_xy,
        a=a, b=b, eps_scale=eps_scale, freqs=freqs, freq_max=self._freq_max)
    _warn_if_ringdown_truncated(np.asarray([settling_db]), ("port1",), n_steps=int(n_steps),
        witnesses=None if eps_scale is not None else [settling_witness])

    n_f = int(freqs.shape[0])
    z_planes_m = np.array([(z - grid.pad_z_lo) * dz for z in probes_z], dtype=np.float64)
    ref_m = (z_dut - grid.pad_z_lo) * dz
    annulus_cells = float((b - a) / dz)

    if eps_scale is not None:
        V = jnp.stack(
            [
                coaxial_line_plane_voltage_jnp(
                    grid, result.dft_planes[pi * 2 + 0].accumulator,
                    center_xy=center_xy, pin_radius=a, outer_radius=b, pec_cell_mask=line.pec_cells, plane_index=probes_z[pi],
                )
                for pi in range(len(probes_z))
            ],
            axis=0,
        )
        s11_c, gamma_c, rec_c, fit_c, z0_c = [], [], [], [], []
        for fi in range(n_f):
            out = coaxial_line_reflection_from_plane_voltages(
                z_planes_m, V[:, fi], reference_plane_m=ref_m, _prefer_jnp=True,
            )
            s11_c.append(out.reflection)
            gamma_c.append(out.gamma)
            rec_c.append(out.recurrence_residual)
            fit_c.append(out.fit_residual)
            z0_c.append(
                R_dut * (1.0 - out.reflection) / (1.0 + out.reflection)
                if termination == "matched"
                else jnp.asarray(np.nan + 1j * np.nan)
            )
        status = coax_extraction_status(annulus_cells, traced=True)
        s11 = jnp.stack(s11_c)
        warn_if_singular_value_exceeds_one(s11, freqs, extractor="compute_coaxial_line_reflection")
        completed = CoaxialLineReflectionResult(
            s11=s11,
            freqs=jnp.asarray(freqs),
            gamma=jnp.stack(gamma_c),
            recurrence_residual=jnp.stack(rec_c),
            fit_residual=jnp.stack(fit_c),
            annulus_cells=annulus_cells,
            z0_numerical_ohm=jnp.stack(z0_c),
            termination=termination,
            status=status,
            settling_db=settling_db, settling_witness=settling_witness,
        )
        release_inspection(self)
        return completed

    v_by_plane = []
    for pi in range(len(probes_z)):
        ex = result.dft_planes[pi * 2 + 0].accumulator
        ey = result.dft_planes[pi * 2 + 1].accumulator
        v_by_plane.append(
            coaxial_line_plane_voltage(
                grid, ex, ey, center_xy=center_xy, pin_radius=a, outer_radius=b, pec_cell_mask=line.pec_cells, plane_index=probes_z[pi],
            )
        )
    V = np.stack(v_by_plane, axis=0)

    s11 = np.zeros(n_f, dtype=np.complex128)
    gamma = np.zeros(n_f, dtype=np.complex128)
    rec_resid = np.zeros(n_f, dtype=np.float64)
    fit_resid = np.zeros(n_f, dtype=np.float64)
    z0_num = np.full(n_f, np.nan + 1j * np.nan, dtype=np.complex128)
    for fi in range(n_f):
        out = coaxial_line_reflection_from_plane_voltages(
            z_planes_m, V[:, fi], reference_plane_m=ref_m,
        )
        s11[fi] = out.reflection
        gamma[fi] = out.gamma
        rec_resid[fi] = out.recurrence_residual
        fit_resid[fi] = out.fit_residual
        if termination == "matched":
            G = out.reflection
            z0_num[fi] = R_dut * (1.0 - G) / (1.0 + G)

    status = coax_extraction_status(annulus_cells, rec_resid, traced=False, s_params=s11, settling=(settling_witness,))

    warn_if_singular_value_exceeds_one(s11, freqs, extractor="compute_coaxial_line_reflection")
    completed = CoaxialLineReflectionResult(
        s11=s11,
        freqs=np.asarray(freqs, dtype=float),
        gamma=gamma,
        recurrence_residual=rec_resid,
        fit_residual=fit_resid,
        annulus_cells=annulus_cells,
        z0_numerical_ohm=z0_num,
        termination=termination,
        status=status,
        settling_db=settling_db, settling_witness=settling_witness,
    )
    release_inspection(self)
    return completed

def compute_coaxial_two_port(
    self,
    *,
    n_steps: int = 6000,
    freqs: jnp.ndarray | None = None,
    n_freqs: int = 11,
    field_scale: float = 1.0e4,
    cpml_axes: str | None = None,
    probe_count: int | None = None,
    probe_start_cells: int | None = None,
    probe_spacing_cells: int | None = None,
    feed_impedance: float | None = None,
    cond_warn: float = 1.0e3,
    strict_passivity: bool = False,
    eps_scale: "jnp.ndarray | float | None" = None,
    extra_flux_monitors: "list | None" = None,
    layout_tolerance: float | None = None,
) -> "CoaxialTwoPortResult":
    """Two-drive coaxial 2-port S-parameters — VALIDATED WITH SCOPE.

    Extra flux monitors must stay strictly inward of every coax feed sheet,
    including their full tangential extent. Both the run()/forward() port
    and this calculator shield their source ends.

    .. note::
        **VALIDATED WITH SCOPE, not EXPERIMENTAL** (
        ``docs/guides/sparameter_support_matrix.md``, the S-parameter
        family companion where this row lives). Covered: the two-port
        through-line class on this single coax geometry family, bracketed
        by an external openEMS referee (crossval 21) on ``|S21|`` and,
        via the port's own measured ``beta``, phase; a mesh-refinement
        convergence witness (``p ~= 1.5``); an end-to-end ``eps_scale``
        AD gate (``GRAD_SAFE``); and this method's own measured
        reciprocity/``cond(A)``. NOT covered: every DUT this method can
        currently gate against is azimuthally symmetric (TM0n only) —
        transition discontinuities that excite TE11 are still outside
        this evidence (see :meth:`compute_coax_msl_transition`, which
        stays EXPERIMENTAL, diagnostic-only), nor does the evidence
        generalize to other coax geometry families. See the class
        docstring on the returned :class:`CoaxialTwoPortResult` for the
        full evidence chain and scope statement.

    Builds ONE through coax line spanning the z axis with a matched
    annular-resistor feed near EACH z end (mirroring the validated
    1-port :meth:`compute_coaxial_line_reflection` layout at both ends:
    each feed sits between that end's own TEM TFSF source and that end's
    own CPML, i.e. strictly on the scattered-only side of that drive's
    TFSF boundary — never in the path of that drive's own launched
    wave), then drives each end's source in turn (two separate FDTD
    runs). A probe array of ``probe_count`` equally spaced planes near
    each end recovers that array's local two-wave decomposition
    (matrix-pencil, Z0-free, same machinery as the 1-port method); the
    forward/back amplitudes are evaluated at each port's OWN reference
    plane (its feed's axial position) and assembled into a full 2x2
    S-matrix via :func:`rfx.sources.coaxial_port.
    solve_two_port_from_wave_amplitudes` — the two-drive solve that does
    NOT assume the non-driven port sees zero incident wave (unlike the
    naive ``S[j,i] = b_j/a_i`` ratio, which has a hard terminator-
    reflection floor on a through line; see that function's docstring).

    Port 1 is the +z end (mirrors the 1-port fixture's own ``face='top'``
    orientation); port 2 is the -z end (mirror image, ``face='bottom'``).
    Both drives share the SAME registered ``add_coaxial_port(...)``
    geometry (x/y centre, pin/outer radii) and excitation waveform; the
    registered port's own ``position``/``face``/``pin_length`` do not
    place either end of the line (mirrors the 1-port method's own
    contract). Requires ``port.face == 'top'`` (arbitrary but consistent
    with the 1-port method; the value is not otherwise used to orient
    this method's own internally-built fixture).

    Unlike the 1-port method, the returned result is routed through
    :func:`_finalize_sparam_result` (which runs the passivity/finiteness
    self-check via :func:`_warn_if_nonpassive_smatrix`) before being
    returned — the 1-port ``CoaxialLineReflectionResult`` bypasses that
    check (design-note incidental defect 3); this result does not.

    This method constructs its own coaxial line, TEM sources, DFT
    planes, and feeds. Do not add separate geometry, thin conductors,
    lumped RLC elements, probes or field monitors, NTFF boxes, or TFSF
    sources; those registrations are rejected rather than ignored.

    Same solver/precision/boundary contract as
    :meth:`compute_coaxial_line_reflection` (float32, 3D uniform Yee,
    ``boundary='cpml'`` with positive CPML thickness on all six faces,
    ``cpml_axes='xyz'``, no periodic axes, no non-uniform mesh, no
    refinement). The run absorbs on all three axes and both feed ends
    are shielded by PEC caps. ``cpml_axes='z'`` is refused.

    Differentiable (``eps_scale``)
    -------------------------------------------
    Pass ``eps_scale`` (a scalar or ``(nx, ny, nz)`` ``jnp`` array) to make
    the S-matrix differentiable w.r.t. the dielectric under ``jax.grad`` —
    same name, semantics, and MULTIPLIES-the-stamped-``eps_r`` design as
    the 1-port :meth:`compute_coaxial_line_reflection`'s own ``eps_scale``
    (``eps_r <- eps_r * eps_scale``, applied once, after both feed stamps,
    so it reaches BOTH drives' FDTD runs — the through line has no DUT
    break to scope it to). When provided, both drives route their
    voltage extraction through :func:`rfx.sources.coaxial_port.
    coaxial_line_plane_voltage_jnp` (the same differentiable twin the
    1-port path uses) instead of the concrete
    :func:`~rfx.sources.coaxial_port.coaxial_line_plane_voltage`, and the
    assembly (:func:`_assemble_coaxial_two_port_from_voltages`) and the
    two-drive solve (:func:`~rfx.sources.coaxial_port.
    solve_two_port_from_wave_amplitudes`) both dispatch to their own jnp
    cores. With ``eps_scale=None`` the result is byte-identical to the
    validated numpy path (dual-path design, not a rewrite — mirrors the
    1-port method's own contract). The per-drive ring-down ``settling_db``
    witness needs a concrete time series and is skipped on this path
    (stays ``nan``, same reasoning as the 1-port method's own
    "can't Python-branch on a tracer" note on its ``rec_resid``
    contamination check); ``status`` is therefore ``"under_resolved"`` or
    ``"differentiable"`` here, never ``"contaminated"``/``"undetermined"``/``"passed"``.
    ``cond_warn`` is also silently INERT on this path: the ill-
    conditioning warning it controls is Python control flow keyed on a
    concrete ``cond(A)`` value
    (:func:`rfx.sources.coaxial_port.solve_two_port_from_wave_amplitudes`'s
    NumPy branch), which the traced jnp core
    (``_solve_two_port_from_wave_amplitudes_jnp``) cannot evaluate and
    does not attempt to — this mirrors the ``settling_db``/``status``
    losses above (same "can't Python-branch on a tracer" reason), not a
    separate defect; ``cond_a`` is still RETURNED (as a tracer), so a
    caller can inspect it after concretizing the result if degeneracy
    matters to them. The AD gate is ``tests/unit/autodiff/test_coax_two_port_ad.py``.

    ``extra_flux_monitors`` (flux-adjudication instrument):
    an ENERGY-WITNESS channel, not an extractor change. Pass the entry
    objects ``Simulation.add_flux_monitor`` registers (build them on a
    scratch ``Simulation`` with the same domain and hand over its
    ``._flux_monitors``); each internal drive run then accumulates the
    requested Poynting-flux planes, and per-drive spectra come back
    name-keyed on ``result.flux_monitors``
    (``{port_name: {monitor_name: (n_monitor_freqs,) float64}}``, net
    flux, positive = +axis). The S-parameter math is untouched — the
    non-perturbation witness compared S with and without monitors in the
    retired transition test.
    The registered-monitor guard is unchanged: monitors registered ON
    this sim still raise, because this method builds its own probes.
    """

    admit_coax_entry("Simulation.compute_coaxial_two_port", locals())
    if self._boundary != "cpml" or self._cpml_layers <= 0:
        raise ValueError(
            "compute_coaxial_two_port() requires boundary='cpml' "
            "with cpml_layers > 0 for its absorbing feeds."
        )
    _require_absorption_on_every_axis(self, cpml_axes, "compute_coaxial_two_port")
    if self._periodic_axes:
        raise ValueError(
            "compute_coaxial_two_port() does not support periodic "
            "boundary axes."
        )
    if any(token != "cpml" for _, _, token in self._boundary_spec.faces()):
        raise ValueError(
            "compute_coaxial_two_port() requires CPML tokens on all "
            "six boundary faces; mixed BoundarySpec faces are not "
            "supported."
        )
    if self._mode != "3d":
        raise ValueError(
            "compute_coaxial_two_port() requires mode='3d'."
        )
    if self._solver != "yee":
        raise ValueError(
            "compute_coaxial_two_port() supports solver='yee' only; "
            "Only solver='yee' is supported."
        )
    if self._precision != "float32":
        raise ValueError("compute_coaxial_two_port() requires precision='float32'.")
    if self._stencil_order != 2:
        raise ValueError(
            "compute_coaxial_two_port() requires stencil_order=2."
        )
    if self._tfsf is not None:
        raise ValueError(
            "compute_coaxial_two_port() creates its own TEM TFSF "
            "sources and does not accept an existing TFSF source."
        )
    declared_mesh = self._declared_mesh
    if any(declared_mesh[name] is not None for name in (
        "_dx_profile", "_dy_profile", "_dz_profile"
    )):
        raise RfxRefusal(
            "compute_coaxial_two_port() supports only a uniform Yee "
            "grid; dx_profile, dy_profile, and dz_profile are not "
            "supported."
        )
    if self._refinement is not None:
        raise ValueError(
            "compute_coaxial_two_port() does not support SBP-SAT "
            "refinement; remove add_refinement() from this simulation."
        )
    if self._geometry or self._thin_conductors:
        raise ValueError(
            "compute_coaxial_two_port() constructs the complete line "
            "geometry; registered geometry and thin conductors are not "
            "supported. Use the documented Simulation, port, and "
            "method arguments instead."
        )
    if self._lumped_rlc:
        raise ValueError(
            "compute_coaxial_two_port() does not support registered "
            "lumped RLC elements."
        )
    if self._probes or self._dft_planes or self._flux_monitors or self._ntff:
        raise ValueError(
            "compute_coaxial_two_port() does not consume registered "
            "probes, DFT planes, flux monitors, or NTFF boxes."
        )
    probe_count_12(probe_count)
    if len(self._coaxial_ports) != 1:
        raise ValueError(
            "compute_coaxial_two_port() is built from exactly one "
            "add_coaxial_port() (its x/y centre, radii, and excitation "
            "waveform are shared by both drives); register exactly one."
        )
    if (
        self._ports or self._waveguide_ports or self._floquet_ports or self._msl_ports
    ):
        raise NotImplementedError(
            "compute_coaxial_two_port() is defined only for a single "
            "add_coaxial_port(...) family."
        )
    port = self._coaxial_ports[0]
    if port.face != "top":
        raise NotImplementedError(
            "compute_coaxial_two_port() currently requires the "
            "registered port's face='top' (the value is not otherwise "
            "used to orient this method's own internally-built "
            "two-ended fixture; kept for contract consistency with "
            "compute_coaxial_line_reflection)."
        )

    from rfx.probes.probes import init_dft_plane_probe
    from rfx.probes.probes import flux_spectrum as _flux_spectrum
    from rfx.runners.uniform import build_flux_monitor_cfgs
    from rfx.simulation import run as _run, ProbeSpec
    from rfx.sources.coaxial_port import (
        CoaxialPort as _CoaxPort,
        build_coaxial_tem_plane_source_specs,
        coaxial_line_plane_voltage,
        coaxial_line_plane_voltage_jnp,
        coaxial_tem_characteristic_impedance,
        stamp_coaxial_line,
        stamp_coaxial_annular_resistor,
    )
    _validate_extra_flux_monitor_entries(
        extra_flux_monitors, self._domain, "compute_coaxial_two_port"
    )
    flux_by_drive: dict = {}

    from rfx.runners._admission import admit
    admit(self, "coaxial_two_port")

    _line_stub_scope = _line_stub_admit(self, freqs)
    grid = self._build_grid()
    nz = grid.shape[2]
    dz = float(grid.dx)
    center_xy = (float(port.position[0]), float(port.position[1]))
    a, b = float(port.pin_radius), float(port.outer_radius)

    top, bottom = two_port_layout(grid, port, self._freq_max,
        layout_tolerance=layout_tolerance, probe_count=probe_count,
        probe_start_cells=probe_start_cells, probe_spacing_cells=probe_spacing_cells,
        eps_scale=eps_scale)
    z_hi_coax_top, z_feed_top, z_src_top = top.cap, top.feed, top.source
    z_lo_coax_bot, z_feed_bot, z_src_bot = bottom.cap, bottom.feed, bottom.source
    probes_top, probes_bot = list(top.planes), list(bottom.planes)
    refuse_feed_region_flux(extra_flux_monitors, grid, self._domain, 'compute_coaxial_two_port',
                            low=z_feed_bot, high=z_feed_top)

    z_tem = coaxial_tem_characteristic_impedance(a, b)
    R_feed = float(feed_impedance) if feed_impedance is not None else float(z_tem)

    materials, _, _ = self._build_materials(grid)
    src_port_top = _CoaxPort(
        position=(center_xy[0], center_xy[1], (z_src_top - grid.pad_z_lo) * dz),
        face="top", pin_length=dz, pin_radius=a, outer_radius=b,
        impedance=port.impedance,
        excitation=port.excitation if calculator_drive(True) else None,
    )
    src_port_bot = _CoaxPort(
        position=(center_xy[0], center_xy[1], (z_src_bot - grid.pad_z_lo) * dz),
        face="bottom", pin_length=dz, pin_radius=a, outer_radius=b,
        impedance=port.impedance,
        excitation=port.excitation if calculator_drive(True) else None,
    )
    from rfx.api._record_memory import admit_steps
    admit_steps(self, n_steps, subject="compute_coaxial_two_port", from_periods=False)
    line = build_coax_line(
        grid, materials, center_xy=center_xy, pin_radius=a, outer_radius=b,
        z_lo_index=z_lo_coax_bot, z_hi_index=z_hi_coax_top,
        ends=[CoaxLineEnd(z_feed_top, z_src_top,
                          tuple(probes_top), R_feed, src_port_top, shielded=True),
              CoaxLineEnd(z_feed_bot, z_src_bot,
                          tuple(probes_bot), R_feed, src_port_bot, shielded=True)],
        n_steps=n_steps, field_scale=field_scale,
        stamp_line=stamp_coaxial_line, stamp_resistor=stamp_coaxial_annular_resistor,
        build_source=build_coaxial_tem_plane_source_specs,
    )
    materials, pec_cells, stamp_entities = line.materials, line.pec_cells, line.conductor_entities
    spec_top, spec_bot = (end.source_spec for end in line.ends)
    if eps_scale is not None:
        materials = materials._replace(eps_r=materials.eps_r * jnp.asarray(eps_scale))

    freqs = _line_frequencies(freqs, n_freqs, port.freq_min, self._freq_max)
    n_f = int(freqs.shape[0])

    n_bot = len(probes_bot)
    n_top = len(probes_top)
    all_probes_z = list(probes_bot) + list(probes_top)

    x_mid = center_xy[0] + 0.5 * (a + b)
    i_probe = int(round(x_mid / dz)) + int(grid.pad_x_lo)
    j_probe = int(grid.pad_y_lo) + int(round(center_xy[1] / dz))
    witness_probes = [
        ProbeSpec(i=i_probe, j=j_probe, k=int(probes_bot[n_bot // 2]), component="ex"),
        ProbeSpec(i=i_probe, j=j_probe, k=int(probes_top[n_top // 2]), component="ex"),
    ]

    z_planes_bot_m = np.array([(z - grid.pad_z_lo) * dz for z in probes_bot], dtype=np.float64)
    z_planes_top_m = np.array([(z - grid.pad_z_lo) * dz for z in probes_top], dtype=np.float64)
    ref_top_m = (z_feed_top - grid.pad_z_lo) * dz
    ref_bot_m = (z_feed_bot - grid.pad_z_lo) * dz
    annulus_cells = float((b - a) / dz)

    conductors = coax_kernel_conductors(self, grid, materials, pec_cells,
        _coax_pec_edge_masks(pec_cells), stamp_entities)

    _traced_eps = eps_scale is not None
    if _traced_eps:
        v_bot_list: list = [None, None]
        v_top_list: list = [None, None]
    else:
        v_bot_by_drive = np.zeros((2, n_bot, n_f), dtype=np.complex128)
        v_top_by_drive = np.zeros((2, n_top, n_f), dtype=np.complex128)
    settling_db = np.full(2, np.nan, dtype=np.float64)
    settling_details = [{"status": "undetermined", "reason": "traced or unavailable S channels"} for _ in range(2)]

    for drive_idx, spec in enumerate((spec_top, spec_bot)):
        planes = []
        for z in all_probes_z:
            for comp in ("ex", "ey"):
                planes.append(
                    init_dft_plane_probe(
                        axis=2, index=int(z), component=comp, freqs=freqs,
                        grid_shape=grid.shape, dft_total_steps=int(n_steps),
                    )
                )
        _flux_run_kwargs = (
            {"flux_monitors": build_flux_monitor_cfgs(
                self, grid, int(n_steps), entries=extra_flux_monitors)}
            if extra_flux_monitors else {}
        )
        measurement_kwargs = {}
        if not _traced_eps:
            owner, measurement_kwargs["measurement"] = coax_plane_measurement(
                self, grid, int(n_steps), plane_indices=all_probes_z, center_xy=center_xy,
                pin_radius=a, outer_radius=b, frequencies=freqs,
                pec_cell_mask=line.pec_cells, probes=witness_probes, planes=planes,
                flux_monitors=_flux_run_kwargs.get("flux_monitors", ()))
        result = _run(
            grid, materials, int(n_steps), boundary="cpml", cpml_axes=cpml_axes,
            sources=list(spec.electric_sources), mag_sources=list(spec.magnetic_sources),
            probes=witness_probes, dft_planes=planes, record_dft=False,
            pec_edge_masks=conductors.pec_edges, return_state=False,
            **_flux_run_kwargs, **measurement_kwargs,
        )
        if result.dft_planes is None:
            raise RuntimeError(
                "compute_coaxial_two_port(): runner returned no DFT planes"
            )
        if extra_flux_monitors:
            flux_by_drive[("port1", "port2")[drive_idx]] = {
                entry.name: np.asarray(_flux_spectrum(fm, exact_f64=True), dtype=np.float64)
                for entry, fm in zip(
                    extra_flux_monitors, result.flux_monitors or ()
                )
            }

        top_off = n_bot * 2
        if _traced_eps:
            v_bot_list[drive_idx] = jnp.stack(
                [
                    coaxial_line_plane_voltage_jnp(
                        grid, result.dft_planes[pi * 2 + 0].accumulator,
                        center_xy=center_xy, pin_radius=a, outer_radius=b, pec_cell_mask=line.pec_cells, plane_index=probes_bot[pi],
                    )
                    for pi in range(n_bot)
                ],
                axis=0,
            )
            v_top_list[drive_idx] = jnp.stack(
                [
                    coaxial_line_plane_voltage_jnp(
                        grid, result.dft_planes[top_off + pi * 2 + 0].accumulator,
                        center_xy=center_xy, pin_radius=a, outer_radius=b, pec_cell_mask=line.pec_cells, plane_index=probes_top[pi],
                    )
                    for pi in range(n_top)
                ],
                axis=0,
            )
        else:
            v_bot_by_drive[drive_idx] = np.stack(
                [
                    coaxial_line_plane_voltage(
                        grid, result.dft_planes[pi * 2 + 0].accumulator,
                        result.dft_planes[pi * 2 + 1].accumulator,
                        center_xy=center_xy, pin_radius=a, outer_radius=b, pec_cell_mask=line.pec_cells, plane_index=probes_bot[pi],
                    )
                    for pi in range(n_bot)
                ],
                axis=0,
            )
            v_top_by_drive[drive_idx] = np.stack(
                [
                    coaxial_line_plane_voltage(
                        grid, result.dft_planes[top_off + pi * 2 + 0].accumulator,
                        result.dft_planes[top_off + pi * 2 + 1].accumulator,
                        center_xy=center_xy, pin_radius=a, outer_radius=b, pec_cell_mask=line.pec_cells, plane_index=probes_top[pi],
                    )
                    for pi in range(n_top)
                ],
                axis=0,
            )

            ts = np.asarray(result.time_series)
            if ts.ndim == 2 and ts.shape[0] >= 10 and ts.shape[1] == len(witness_probes):
                from rfx.measurement.record_end import injection_end, echo_delay_bound
                from rfx.sources.waveguide_port import settling_db_from_named_records
                source_end = injection_end(len(ts), grid.dt, records=witness_probes, grid=grid,
                                           sources=spec.electric_sources, mag_sources=spec.magnetic_sources)
                voltages = coax_plane_voltages(result, owner)
                _channels = [(f"coax/plane{pi}/V", voltages[:, pi])
                             for pi in range(len(all_probes_z))] if voltages is not None else []
                if _channels:
                    _channels.extend((f"probe{i}", ts[:, i]) for i in range(ts.shape[1]))
                settling_db[drive_idx], settling_details[drive_idx] = settling_db_from_named_records(
                    _channels, source_end_index=source_end, scale_groups=_settling_groups.coax_voltage_groups(_channels, witness_probes, n_bot),
                    dt=result.dt, freqs=freqs, freq_max=self._freq_max, return_detail=True,
                    echo_bound=echo_delay_bound(grid, materials=materials, freqs=freqs))


    if _traced_eps:
        v_bot_by_drive = jnp.stack(v_bot_list, axis=0)
        v_top_by_drive = jnp.stack(v_top_list, axis=0)

    s_params, cond_a, rec_resid, fit_resid, gamma = _assemble_coaxial_two_port_from_voltages(
        z_planes_bot_m=z_planes_bot_m, z_planes_top_m=z_planes_top_m,
        ref_bot_m=ref_bot_m, ref_top_m=ref_top_m,
        v_bot_by_drive=v_bot_by_drive, v_top_by_drive=v_top_by_drive,
        cond_warn=float(cond_warn), _prefer_jnp=_traced_eps,
    )

    reference_planes = np.asarray([ref_top_m, ref_bot_m], dtype=float)
    s_params, line_impedances = coax_two_port_line_waves(
        s_params, grid, eps_scale, (spec_top.z_tem_ohm, spec_bot.z_tem_ohm),
        center_xy=center_xy, pin_radius=a, outer_radius=b, ladders=(probes_top, probes_bot))
    reference_impedances = np.full(2, float(port.impedance))
    s_params = renormalize_power_waves(s_params, line_impedances, reference_impedances)
    status = coax_extraction_status(annulus_cells, rec_resid, traced=_traced_eps, s_params=s_params,
                                    settling=settling_details)
    result_obj = CoaxialTwoPortResult(
        s_params=s_params,
        freqs=np.asarray(freqs, dtype=float),
        port_names=("port1", "port2"),
        reference_planes=reference_planes,
        cond_a=cond_a,
        recurrence_residual=rec_resid,
        fit_residual=fit_resid,
        gamma=gamma,
        annulus_cells=annulus_cells,
        settling_db=settling_db, settling_witness=tuple(settling_details),
        status=status,
        flux_monitors=(flux_by_drive if extra_flux_monitors else None),
        reference_impedances=reference_impedances,
        line_impedances=line_impedances,
    )
    _warn_if_ringdown_truncated(
        settling_db, ("port1", "port2"), n_steps=int(n_steps),
        witnesses=None if _traced_eps else settling_details,
    )
    completed = _finalize_sparam_result(
        result_obj,
        extractor="compute_coaxial_two_port",
        strict=strict_passivity,
    )
    release_inspection(self)
    return completed




def compute_coax_msl_transition(
    self,
    *,
    junction_x: float,
    eps_r_sub: float | None = None,
    n_steps: int | None = None,
    num_periods: float = 30.0,
    freqs: "jnp.ndarray | None" = None,
    n_freqs: int = 11,
    field_scale: float = 1.0e4,
    probe_count: int | None = None,
    probe_start_cells: int | None = None,
    probe_spacing_cells: int | None = None,
    msl_probe_count: int | None = None,
    msl_probe_start_cells: int | None = None,
    msl_probe_spacing_cells: int | None = None,
    feed_impedance: float | None = None,
    cond_warn: float = 1.0e3,
    strict_passivity: bool = True,
    skip_preflight: bool = False,
    extra_flux_monitors: "list | None" = None,
    return_ladder_voltages: bool = False,
    layout_tolerance: float | None = None,
) -> "CoaxMSLTransitionResult":
    """Compute coax-to-microstrip transition S-parameters from separate drives.

    Extra flux monitors must stay strictly inward of every coax feed sheet,
    including their full tangential extent. Both the run()/forward() port
    and this calculator shield their source ends.

    The coax-to-microstrip transition is not supported in rfx. This method
    is deprecated and will be removed after rfx 2.3. Each call emits a
    ``DeprecationWarning``; the deprecation itself changes no result.
    A non-passive S matrix raises ``ValueError`` by default;
    ``strict_passivity=False`` returns it with a ``UserWarning``.
    Register the substrate, trace, ground plane, clearance hole, and
    pin-to-trace post yourself. The method builds the coax stub and each
    port's excitation and termination, then extracts power waves from
    probe ladders for separate coax and microstrip drives.

    Parameters
    ----------
    junction_x : float
        Launch discontinuity x-coordinate in metres, used as the microstrip
        reference plane. It must match the registered pin-to-trace junction;
        it is not inferred from geometry. The coax reference plane is the
        registered coax port's ``position[2]``.
    eps_r_sub : float or None, optional
        Substrate relative permittivity. Default ``None`` uses the explicit
        value on the registered microstrip port; geometry is not used to
        infer it. This sets the analytic line impedance the microstrip waves
        are formed at (``line_impedances``); S is referenced to the
        registered ``impedance=`` of each port (``z0_ref``).
    n_steps : int or None, optional
        Number of time steps for each drive. Default ``None`` derives the
        duration from ``num_periods`` using the grid.
    num_periods : float, optional
        Simulation duration in periods when ``n_steps`` is omitted; defaults
        to the value shown in the signature.
    freqs : array-like or None, optional
        Frequencies in Hz. Default ``None`` constructs an evenly spaced band
        from the simulation's maximum frequency.
    n_freqs : int, optional
        Number of frequencies in the default band; ignored when ``freqs`` is
        supplied. Defaults to the value shown in the signature.
    field_scale : float, optional
        Coax TEM excitation field scale; defaults to the signature value.
    probe_count, probe_start_cells, probe_spacing_cells : int, optional
        Coax ladder count, distance from its source in cells, and spacing in
        cells. None resolves the twelve-plane physical clearance rule.
        The ladder must fit between the source and the junction.
    msl_probe_count, msl_probe_start_cells, msl_probe_spacing_cells : int or None, optional
        Independent microstrip ladder count, feed offset, and spacing in
        cells. None follows an explicitly supplied coax counterpart;
        otherwise the microstrip defaults remain 8, 6 and 3.
        Probes must remain inside the domain without being clamped. Each
        should clear both the feed and ``junction_x`` by at least
        ``max(3, round(5*h_sub/dx))`` cells. Violations emit a ``UserWarning``
        without refusing the calculation. Inspect the ladder split
        diagnostics when ``return_ladder_voltages=True``.
    feed_impedance : float or None, optional
        Coax feed resistance. Default ``None`` uses its TEM characteristic
        impedance.
    cond_warn : float, optional
        Incident-wave matrix conditioning warning threshold passed to the
        two-drive solve; defaults to the value shown in the signature.
    strict_passivity : bool, optional
        Default ``True`` raises ``ValueError`` for a non-passive extracted S.
        ``False`` returns the diagnostic matrix with a ``UserWarning``.
    skip_preflight : bool, optional
        Skip advisories only when True (default False); realization refusals
        still apply: ``snap="strict"`` blocks off-size sheets and
        ``snap="declared"`` warns. Other preflight families are not run here.
    extra_flux_monitors : list or None, optional
        Default ``None``. Supply monitor entries registered on a separate
        simulation with the same domain. Per-drive net Poynting-flux spectra
        are returned in ``result.flux_monitors``, keyed by ``"coax"`` or
        ``"msl"``, then monitor name, with float64 arrays of shape
        ``(n_monitor_freqs,)``. Positive flux points along the positive axis.
        These monitors do not alter S. Monitors registered on this simulation
        are refused.
    return_ladder_voltages : bool, optional
        Default ``False``. If ``True``, attach copies of both drives' raw
        per-probe modal voltages to ``result.ladder_voltages`` for offline
        analysis and compute disjoint-half ladder refits in
        ``result.ladder_split_gamma_dev`` and
        ``result.ladder_split_reflection_decades``. These fields are ``None``
        otherwise. The extra analysis does not alter S.

    Returns
    -------
    CoaxMSLTransitionResult
        Power-wave S matrix referenced to the registered impedances, with
        reference planes and the solved coax / analytic MSL line impedances,
        conditioning, reciprocity, fit and settling diagnostics, and the
        requested flux spectra and ladder data. See the result class for
        field definitions. The result is not differentiable.

    Raises
    ------
    ValueError
        If the boundary, solver, precision, mesh, registration, or geometry
        violates the limits below; substrate permittivity is missing; ground
        heights are inconsistent; the coax stub or probe ladders do not fit;
        extra flux-monitor entries are invalid; frequency-specific surface-
        impedance sheets are registered; sheet preflight refuses the
        geometry; or S is non-passive with ``strict_passivity=True``.
    TypeError
        If an extra flux-monitor entry lacks ``name``, ``axis``, or
        ``coordinate`` attributes.
    NotImplementedError
        If other port families are registered or the coax face is not
        ``"bottom"``. Unsupported material or runner features may also be
        refused by the solver admission checks.
    RuntimeError
        If no realized trace conductor is found above the substrate at the
        microstrip feed, or the runner returns no DFT-plane records.
    RfxUnsupported
        If the registered MSL port's mode is not ``"laplace"`` (the default).

    Limits
    ------
    Requires a float32, three-dimensional uniform Yee mesh with the default
    stencil order, positive CPML on all six faces, and no periodic axes or
    refinement. Register exactly one bottom-face coax port and one microstrip
    port with ``mode="laplace"``, no other ports, existing TFSF source, lumped RLC elements, probes,
    DFT planes, flux monitors, or NTFF boxes. The registered geometry must
    be nonempty, and the microstrip source interval must meet its realized
    conductors. The coax ``position[2]`` locates the physical ground plane;
    the registered microstrip port must refer to that same ground layer,
    not below the coax junction and at most 8 cells above it. The coax junction
    snaps to the nearest z-node, with half-cell ties to the lower node;
    the stub stops below it and preserves the caller's materials at and
    above it. These checks do
    not certify connectivity or modal accuracy. Both ladders use a
    matrix-pencil wave fit with solved coax / analytic MSL normalization; this is
    not a traceable or validated cross-family extraction.
    """
    warnings.warn(
        "compute_coax_msl_transition is not supported and will be removed after rfx 2.3: "
        "the coax-to-microstrip transition matrix it returns is not passive.",
        DeprecationWarning,
        stacklevel=2,
    )
    admit_coax_entry("Simulation.compute_coax_msl_transition", locals())
    from rfx.sources.coaxial_port import (
        CoaxialPort as _CoaxPort,
        build_coaxial_tem_plane_source_specs,
        coaxial_line_plane_voltage,
        coaxial_tem_characteristic_impedance,
        stamp_coaxial_line,
        stamp_coaxial_annular_resistor,
    )
    from rfx.sources.msl_eigenmode import hammerstad_jensen_z0_eps_eff
    from rfx.sources.msl_port import (
        MSLPort as _MSLPortLL,
        msl_cross_section_span,
        compute_msl_mode_profile,
        setup_msl_port,
        make_msl_port_sources,
        msl_probe_x_coords_n,
    )
    from rfx.probes.probes import init_dft_plane_probe
    from rfx.probes.probes import flux_spectrum as _flux_spectrum
    from rfx.runners.uniform import build_flux_monitor_cfgs
    from rfx.simulation import run as _run, ProbeSpec

    _validate_extra_flux_monitor_entries(
        extra_flux_monitors, self._domain, "compute_coax_msl_transition"
    )
    flux_by_drive: dict = {}

    from rfx.model.wall_loss import refuse_wall_and_f0_sheets
    refuse_wall_and_f0_sheets(self, "coax-MSL transition")
    port, msl_pe, eps_r_sub_resolved = _coax_msl_stages._validate_coax_msl_registration(
        eps_r_sub, self,
    )

    _line_stub_scope = _line_stub_admit(self, freqs)
    sheet_findings = None
    if not skip_preflight:
        from rfx.preflight._common import PreflightIssue, PreflightWarning
        from rfx.preflight.pec_geometry import (
            _warn_campaign_statics_unavailable, _warn_sheet_effective_size,
        )

        with warnings.catch_warnings(record=True) as findings:
            warnings.simplefilter("always")
            ctx = self._campaign_ctx()
            if ctx.error is not None:
                _warn_campaign_statics_unavailable(warnings, ctx.error)
            else:
                _warn_sheet_effective_size(warnings, ctx, ctx.interior_pec_entries())
        for finding in findings:
            if not isinstance(finding.message, PreflightWarning):
                warnings.warn_explicit(
                    finding.message, finding.category, finding.filename,
                    finding.lineno, source=finding.source,
                )
        from rfx.preflight._realization_subjects import retained_subjects
        issues = tuple(PreflightIssue(f.message, severity=f.message.severity,
                                     **retained_subjects(f.message),
                                     code=f.message.code, source=f.message.source)
                       for f in findings if isinstance(f.message, PreflightWarning))
        self._run_preflight_gate(issues, context="compute_coax_msl_transition")
        if ctx.error is None:
            sheet_findings = tuple(f for f in issues if f.code in (
                "sheet_effective_size", "sheet_outline_unjudged", "sheet_size_unjudged"))
            for sheet_finding in sheet_findings:
                setattr(sheet_finding, "_realization_delivered", True)

    from rfx.runners._admission import admit
    admit(self, "coax_msl_transition")

    grid = self._build_grid()
    dz = float(grid.dx)
    _junction_gap_cells = (float(msl_pe.position[2]) - float(port.position[2])) / dz
    if _junction_gap_cells > 8.0:
        raise ValueError(
            "compute_coax_msl_transition(): the registered MSL port's "
            f"substrate-bottom height is {_junction_gap_cells:.1f} cells "
            f"above the coax port's junction height ({port.position[2]:.6g} "
            "m) — that is implausibly large for a single ground-plane "
            "layer; check both registrations reference the SAME "
            "physical ground plane."
        )
    declared_conductors = coax_declared_conductors(self, grid)
    materials, debye_spec, lorentz_spec, pec_mask, _, _, _ = declared_conductors.assembly
    _cx_pec_edge_masks = declared_conductors.pec_edges

    if freqs is None:
        freqs_arr = np.asarray(
            jnp.linspace(port.freq_min or self._freq_max / 10, self._freq_max, n_freqs)
        )
    else:
        freqs_arr = np.asarray(freqs)
    from rfx.measurement.coax_port import refuse_bins_outside_band
    refuse_bins_outside_band(freqs_arr, port.freq_min, self._freq_max)
    n_f = int(freqs_arr.shape[0])
    from_periods = n_steps is None
    if n_steps is None:
        n_steps = grid.num_timesteps(num_periods=num_periods)
    from rfx.api._record_memory import admit_steps
    admit_steps(self, n_steps, subject="compute_coax_msl_transition", from_periods=from_periods)
    freqs_jnp = jnp.asarray(freqs_arr, dtype=jnp.float32)

    x_feed, y_centre, msl_z_lo = (float(c) for c in msl_pe.position)
    msl_port_base = _MSLPortLL(
        feed_x=x_feed,
        y_lo=y_centre - msl_pe.width / 2, y_hi=y_centre + msl_pe.width / 2,
        z_lo=msl_z_lo, z_hi=msl_z_lo + msl_pe.height,
        direction=msl_pe.direction, impedance=msl_pe.impedance,
        excitation=None,
    )
    center_xy = (float(port.position[0]), float(port.position[1]))
    a, b = float(port.pin_radius), float(port.outer_radius)
    z_junction_idx, z_stub_lo, z_feed, z_src, z_stub_hi, probes_coax = _coax_msl_stages._prepare_coax_msl_stub_layout(
        grid, msl_cross_section_span, msl_port_base, port, probe_count, probe_spacing_cells, probe_start_cells,
        extra_flux_monitors=extra_flux_monitors, domain=self._domain,
        freq_max=self._freq_max, layout_tolerance=layout_tolerance,
    )

    z_tem = coaxial_tem_characteristic_impedance(a, b)
    r_feed = float(feed_impedance) if feed_impedance is not None else float(z_tem)
    junction_materials = materials
    def finish_line(materials, shell_inner, pec_cells, impedance_scale):
        """Preserve caller materials at and above the junction node."""
        from rfx.model.thin_conductors import splice_junction_materials
        return splice_junction_materials(materials, junction_materials, z_junction_idx), pec_cells

    src_port = _CoaxPort(
        position=(center_xy[0], center_xy[1], (z_src - grid.pad_z_lo) * dz),
        face="bottom", pin_length=dz, pin_radius=a, outer_radius=b,
        impedance=port.impedance,
        excitation=port.excitation if calculator_drive(True) else None,
    )
    from rfx.model.coax_admission import refuse_bore_fill
    from rfx.model.coax_stamp import coax_tube_cells
    refuse_bore_fill(self, declared_conductors, materials,
                     coax_tube_cells(grid, center_xy, b, z_stub_lo, z_stub_hi), port)
    line = build_coax_line(
        grid, materials, center_xy=center_xy, pin_radius=a, outer_radius=b,
        z_lo_index=z_stub_lo, z_hi_index=z_stub_hi,
        ends=[CoaxLineEnd(z_feed, z_src,
                          tuple(probes_coax), r_feed, src_port, shielded=True)],
        n_steps=n_steps, field_scale=field_scale, finish_line=finish_line,
        stamp_line=stamp_coaxial_line, stamp_resistor=stamp_coaxial_annular_resistor,
        build_source=build_coaxial_tem_plane_source_specs,
    )
    materials, coax_pec_cells, stamp_entities = line.materials, line.pec_cells, line.conductor_entities
    spec_coax = line.ends[0].source_spec
    ref_coax_m = (z_junction_idx - grid.pad_z_lo) * dz
    z_planes_coax_m = np.array(
        [(z - grid.pad_z_lo) * dz for z in probes_coax], dtype=np.float64
    )
    annulus_cells = float((b - a) / dz)
    if annulus_cells < 3.5:
        import warnings as _wa
        _wa.warn(
            f"compute_coax_msl_transition(): coax annulus resolution "
            f"{annulus_cells:.2f} cells is below the documented "
            "under-resolved threshold (3.5 cells, same convention as "
            "compute_coaxial_line_reflection/compute_coaxial_two_port) "
            "— reflection accuracy degrades at high frequency.", AccuracyWarning,
            stacklevel=2,
        )

    from rfx.sources.msl_port import validate_msl_port_geometry
    validate_msl_port_geometry(
        grid, msl_port_base, pec_edge_masks=_cx_pec_edge_masks,
        periodic=self._periodic_flags(),
        pec_faces=self._boundary_spec.pec_faces(), name=msl_pe.name)
    mode_profile = compute_msl_mode_profile(grid, msl_port_base, eps_r_sub_resolved)
    materials = setup_msl_port(grid, msl_port_base, materials, mode_profile=mode_profile)
    from rfx.model.materials import with_components
    materials = with_components(materials, grid, periodic=(False, False, False))
    z0_msl, eps_eff_msl = hammerstad_jensen_z0_eps_eff(
        msl_pe.width, msl_pe.height, eps_r_sub_resolved
    )

    warn_line_reference_mismatch("compute_coax_msl_transition()", (
        ("coax", port.impedance, spec_coax.z_tem_ohm), ("msl", msl_pe.impedance, z0_msl)))

    xs_sorted = _coax_msl_stages._prepare_coax_msl_ladder(
        dz, grid, junction_x, msl_pe, msl_port_base, msl_probe_count, msl_probe_spacing_cells,
        msl_probe_start_cells, msl_probe_x_coords_n, probe_count, probe_spacing_cells, probe_start_cells, self,
    )

    k_lo_msl, j_centre_msl, k_trace_lo, dz_arr = _coax_msl_stages._prepare_coax_msl_trace(
        _cx_pec_edge_masks, _msl_cell_profile, grid, msl_cross_section_span, msl_port_base, self,
    )
    _complex_dtype = jnp.complex128 if jax.config.x64_enabled else jnp.complex64

    msl_waveform = (
        msl_pe.waveform if msl_pe.waveform is not None
        else GaussianPulse(f0=self._freq_max / 2, bandwidth=0.8)
    )
    import dataclasses as _dc
    msl_port_driven = _dc.replace(msl_port_base, excitation=msl_waveform)
    msl_port_driven._drive_stamps.update(msl_port_base._drive_stamps)

    v_coax_by_drive = np.zeros((2, len(probes_coax), n_f), dtype=np.complex128)
    v_msl_by_drive = np.zeros((2, len(xs_sorted), n_f), dtype=np.complex128)
    settling_db = np.full(2, np.nan, dtype=np.float64)
    settling_details = [{"status": "undetermined", "reason": "traced or unavailable S channels"} for _ in range(2)]

    x_mid_coax = center_xy[0] + 0.5 * (a + b)
    i_probe_coax = int(round(x_mid_coax / dz)) + int(grid.pad_x_lo)
    j_probe_coax = int(grid.pad_y_lo) + int(round(center_xy[1] / dz))
    i_probe_msl = int(grid.position_to_index(
        (xs_sorted[len(xs_sorted) // 2], y_centre, msl_z_lo + msl_pe.height * 0.5)
    )[0])
    j_probe_msl = int(grid.pad_y_lo) + int(round(y_centre / dz))
    k_probe_msl = int(round((msl_z_lo + 0.5 * msl_pe.height) / dz)) + int(grid.pad_z_lo)

    conductors = coax_kernel_conductors(self, grid, materials, coax_pec_cells,
        _coax_pec_edge_masks(coax_pec_cells), stamp_entities, root=declared_conductors,
        skip_preflight=skip_preflight, sheet_findings=sheet_findings)
    for drive_idx in range(2):
        if calculator_drive(drive_idx == 0):
            sources = list(spec_coax.electric_sources)
            mag_sources = list(spec_coax.magnetic_sources)
        else:
            sources = make_msl_port_sources(
                grid, msl_port_driven, materials, int(n_steps),
                mode_profile=mode_profile, dtype=jnp.float32,
            )
            mag_sources = []

        planes = []
        for z in probes_coax:
            for comp in ("ex", "ey"):
                planes.append(init_dft_plane_probe(
                    axis=2, index=int(z), component=comp, freqs=freqs_jnp,
                    grid_shape=grid.shape, dft_total_steps=int(n_steps),
                ))
        n_coax_planes = len(planes)
        for x in xs_sorted:
            i_x = int(grid.position_to_index((x, y_centre, msl_z_lo))[0])
            planes.append(init_dft_plane_probe(
                axis=0, index=i_x, component="ez", freqs=freqs_jnp,
                grid_shape=grid.shape, dft_total_steps=int(n_steps),
            ))

        witness_probes = [
            ProbeSpec(i=i_probe_coax, j=j_probe_coax,
                      k=int(probes_coax[len(probes_coax) // 2]), component="ex"),
            ProbeSpec(i=i_probe_msl, j=j_probe_msl, k=k_probe_msl, component="ez"),
        ]

        _flux_run_kwargs = (
            {"flux_monitors": build_flux_monitor_cfgs(
                self, grid, int(n_steps), entries=extra_flux_monitors)}
            if extra_flux_monitors else {}
        )
        msl_line = msl_voltage_owner(
            port_id=0, voltage_indices=[plane.index for plane in planes[n_coax_planes:]],
            centre=j_centre_msl, ground=k_lo_msl, trace=k_trace_lo, cells_z=dz_arr, frequencies=freqs_jnp)
        owner, measurement = coax_plane_measurement(
            self, grid, int(n_steps), plane_indices=probes_coax, center_xy=center_xy,
            pin_radius=a, outer_radius=b, frequencies=freqs_jnp,
            pec_cell_mask=line.pec_cells, probes=witness_probes, planes=planes, line_owners=(msl_line,),
            flux_monitors=_flux_run_kwargs.get("flux_monitors", ()))
        result = _run(
            grid, materials, int(n_steps), boundary="cpml", cpml_axes="xyz",
            sources=sources, mag_sources=mag_sources, probes=witness_probes,
            dft_planes=planes,
            record_dft=False,
            measurement=measurement,
            pec_edge_masks=conductors.pec_edges,
            return_state=False,
            **_flux_run_kwargs,
        )
        if result.dft_planes is None:
            raise RuntimeError(
                "compute_coax_msl_transition(): runner returned no DFT "
                "planes"
            )
        if extra_flux_monitors:
            flux_by_drive[("coax", "msl")[drive_idx]] = {
                entry.name: np.asarray(_flux_spectrum(fm, exact_f64=True), dtype=np.float64)
                for entry, fm in zip(
                    extra_flux_monitors, result.flux_monitors or ()
                )
            }

        for pi, z in enumerate(probes_coax):
            v_coax_by_drive[drive_idx, pi, :] = np.asarray(
                coaxial_line_plane_voltage(
                    grid, result.dft_planes[pi * 2 + 0].accumulator,
                    result.dft_planes[pi * 2 + 1].accumulator,
                    center_xy=center_xy, pin_radius=a, outer_radius=b, pec_cell_mask=line.pec_cells, plane_index=probes_coax[pi],
                )
            )
        for pi in range(len(xs_sorted)):
            ez_plane = jnp.asarray(result.dft_planes[n_coax_planes + pi].accumulator)
            v_q = msl_modal_voltage(
                ez_plane, j_centre=j_centre_msl, k_lo=k_lo_msl,
                k_hi=k_trace_lo, dz_arr=dz_arr, dtype=_complex_dtype,
            )
            v_msl_by_drive[drive_idx, pi, :] = np.asarray(v_q)

        ts = np.asarray(result.time_series)
        if ts.ndim == 2 and ts.shape[0] >= 10 and ts.shape[1] == len(witness_probes):
            from rfx.measurement.record_end import injection_end, echo_delay_bound
            from rfx.sources.waveguide_port import settling_db_from_named_records
            source_end = injection_end(len(ts), grid.dt, records=witness_probes, grid=grid,
                                       sources=sources, mag_sources=mag_sources)
            _channels = []
            for line_name, line_owner in (("coax", owner), ("msl", msl_line)):
                voltages = coax_plane_voltages(result, line_owner)
                if voltages is not None:
                    _channels.extend((f"{line_name}/plane{pi}/V", voltages[:, pi])
                                     for pi in range(voltages.shape[1]))
            if _channels:
                _channels.extend((f"probe{i}", ts[:, i]) for i in range(ts.shape[1]))
            settling_db[drive_idx], settling_details[drive_idx] = settling_db_from_named_records(
                _channels, source_end_index=source_end, scale_groups=_settling_groups.coax_voltage_groups(_channels, witness_probes),
                dt=result.dt, freqs=freqs_arr, freq_max=self._freq_max, return_detail=True,
                echo_bound=echo_delay_bound(grid, materials=materials, freqs=freqs_arr))


    s_params, cond_a, cond_a_equilibrated, rec_resid, fit_resid, gamma, a_inc, b_out = \
        _assemble_coax_msl_transition_from_voltages(
            z_coax_planes_m=z_planes_coax_m, x_msl_planes_m=np.asarray(xs_sorted),
            ref_coax_m=ref_coax_m, ref_msl_m=float(junction_x),
            v_coax_by_drive=v_coax_by_drive, v_msl_by_drive=v_msl_by_drive,
            z0_coax=spec_coax.z_tem_ohm, z0_msl=float(z0_msl), cond_warn=float(cond_warn),
        )

    reference_planes = np.asarray([ref_coax_m, float(junction_x)], dtype=float)
    line_impedances = np.asarray([spec_coax.z_tem_ohm, float(z0_msl)], dtype=float)
    z0_ref = np.asarray(
        [float(port.impedance), float(msl_pe.impedance)], dtype=float)
    s_params = renormalize_power_waves(s_params, line_impedances, z0_ref)

    ladder_split_gamma_dev, ladder_split_reflection_decades, ladder_voltages = _coax_msl_stages._collect_coax_msl_ladder_witness(
        _ladder_split_witness, grid, junction_x, line_impedances, msl_z_lo, probes_coax, ref_coax_m,
        return_ladder_voltages, v_coax_by_drive, v_msl_by_drive, xs_sorted, y_centre, z_planes_coax_m,
    )

    result_obj = CoaxMSLTransitionResult(
        s_params=s_params,
        freqs=np.asarray(freqs_arr, dtype=float),
        port_names=("coax", "msl"),
        reference_planes=reference_planes,
        z0_ref=z0_ref,
        line_impedances=line_impedances,
        cond_a=cond_a,
        cond_a_equilibrated=cond_a_equilibrated,
        recurrence_residual=rec_resid,
        fit_residual=fit_resid,
        gamma=gamma,
        a_inc=a_inc,
        b_out=b_out,
        settling_db=settling_db, settling_witness=tuple(settling_details),
        ladder_split_gamma_dev=ladder_split_gamma_dev,
        ladder_split_reflection_decades=ladder_split_reflection_decades,
        status="experimental",
        flux_monitors=(flux_by_drive if extra_flux_monitors else None),
        ladder_voltages=ladder_voltages,
    )
    _warn_if_ringdown_truncated(
        settling_db, ("coax", "msl"), n_steps=int(n_steps), witnesses=settling_details,
    )
    try:
        completed = _finalize_sparam_result(
            result_obj,
            extractor="compute_coax_msl_transition",
            strict=strict_passivity,
        )
        release_inspection(self)
        return completed
    except ValueError as exc:
        raise ValueError(f"{exc} {COAX_MSL_TRANSITION_REFUSAL_HINT}") from exc


compute_coaxial_line_reflection.__qualname__ = (
    "_SparamMixin.compute_coaxial_line_reflection"
)
compute_coaxial_two_port.__qualname__ = "_SparamMixin.compute_coaxial_two_port"
compute_coax_msl_transition.__qualname__ = (
    "_SparamMixin.compute_coax_msl_transition"
)
