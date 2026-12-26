"""Admit uniform drives on the same field components that carry modal energy."""

import numpy as np

from rfx.core.drives import mode_field_axes


def _components(mode):
    return tuple(field + "xyz"[axis]
                 for field, axes in zip("eh", mode_field_axes(mode)) for axis in axes)


def _require(mode, component, source, *, tilted_z=False):
    allowed = _components(mode)
    if component in allowed and not tilted_z:
        return
    from rfx.preflight._common import PreflightConfigError

    if tilted_z:
        reason = "with an Ey tilt requires Hx and variation along z"
        remedy = "Use normal incidence for TEz or mode='3d' for this tilt."
    else:
        reason = f"drives {component}"
        if source == "TF/SF":
            remedy = ("Use polarization='ey' at normal incidence or mode='3d'."
                      if mode == "2d_tez" else "Use polarization='ez' or mode='3d'.")
        else:
            remedy = "Choose a compatible drive or use mode='3d'."
    raise PreflightConfigError(
        f"{source} {reason}, but mode={mode!r} carries only {', '.join(allowed)}. "
        f"The energy stop cannot see the other polarization. {remedy}",
        code="source_mode_conflict", source="drive_modes")


def admit_declared_drives(sim):
    """Catch conflicts in preflight and even when automatic preflight is skipped."""
    mode = getattr(sim, "_mode", "3d")
    if mode not in ("2d_tez", "2d_tmz"):
        return
    from rfx._declarations import drive_groups
    from rfx.sources.tfsf import is_oblique

    for group, entries in drive_groups(sim):
        for entry in entries:
            if group == "_ports":
                _require(mode, entry.component, "Source or port")
            elif group == "_tfsf":
                _require(mode, entry.polarization, "TF/SF",
                         tilted_z=entry.polarization == "ey" and is_oblique(entry.angle_deg))
            elif group == "_msl_ports" and entry.waveform is not None and entry.mode != "eigenmode":
                from rfx.sources.msl_port import msl_normal_component
                _require(mode, msl_normal_component(entry), "Microstrip port")
            elif group == "_floquet_ports":
                from rfx.floquet import floquet_drive_component
                _require(mode, floquet_drive_component(entry), "Floquet port")


def _admit_waveguide(mode, port):
    """Only nonzero profiles of a driven port inject, including legacy soft E."""
    from rfx._traced_check import traced_check

    profiles = {
        port.e_u_component: port.hz_profile if port.h_inc_table.size > 1 else port.ey_profile,
        port.e_v_component: port.hy_profile if port.h_inc_table.size > 1 else port.ez_profile,
    }
    if port.e_inc_table.size > 1:
        profiles.update({port.h_u_component: port.ez_profile, port.h_v_component: port.ey_profile})
    outside = tuple(c for c in profiles if c not in _components(mode))

    def check(amplitude, *values):
        if np.asarray(amplitude) != 0:
            for component, profile in zip(outside, values):
                if np.any(np.asarray(profile) != 0):
                    _require(mode, component, "Waveguide port")

    if outside:
        traced_check("waveguide port", "2-D drive components", check,
                     port.src_amp, *(profiles[c] for c in outside), ordered=True)


def admit_step_drives(grid, drives):
    """Check populated J/M components after the solver selects its drive column."""
    mode = getattr(grid, "mode", "3d")
    if mode not in ("2d_tez", "2d_tmz") or drives is None:
        return
    from rfx._traced_check import traced_check

    def check(coefficients):
        for component, weights in coefficients.items():
            if np.any(np.asarray(weights) != 0):
                _require(mode, component, "Source or port")

    allowed = _components(mode)
    for layout in drives:
        if layout is not None:
            outside = {c: weights for c, weights in layout.coef.items() if c not in allowed}
            if outside:
                traced_check("Source or port", "2-D drive components", check, outside, ordered=True)


def admit_surface_drives(grid, tfsf, waveguide_ports):
    """Check incident fields and driven guide profiles outside the J/M tables."""
    mode = getattr(grid, "mode", "3d")
    if mode not in ("2d_tez", "2d_tmz"):
        return
    if tfsf is not None:
        from rfx.sources.tfsf import is_tfsf_2d
        cfg = tfsf[0]
        if getattr(cfg, "closed_box", False):
            from rfx.errors import RfxUnsupported
            raise RfxUnsupported("Closed-box TF/SF requires mode='3d'.")
        _require(mode, cfg.electric_component, "TF/SF",
                 tilted_z=is_tfsf_2d(cfg) and cfg.transverse_axis == "z")
        _require(mode, cfg.magnetic_component, "TF/SF")
    for port in waveguide_ports:
        _admit_waveguide(mode, port)
