"""Phase-referenced closed-box scattering, shared by run and forward results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from rfx.errors import RfxUnsupported

if TYPE_CHECKING:
    from rfx.rcs import ScatteringResponse


def incident_vector(cfg, state, n_steps, freqs, dt, node):
    """Move component Yee samples to a primal node using measured line phase.

    A component at node n has line coordinate m.n + proj_c. Its array
    coordinate is floor(m.n + proj_c), with sublattice fraction proj_c % 1.
    Therefore its displacement back to the primal node is -proj_c line
    nodes. The principal complex power of the adjacent-node DFT ratio
    supplies the measured per-node propagation, including record effects.
    A component that the launch weights with zero is small but travels with
    the same wave, so it takes the ratio of the strongest component.
    """
    from rfx.measurement.dft import transform
    from rfx.stepping.incident_line import record_incident_components
    from rfx.sources._sampling import field_time_step

    dt = field_time_step(dt, state.ex.dtype)
    base = np.floor(np.dot(cfg.m, node) + np.asarray(cfg.projections[:3])).astype(int) - cfg.origin
    indices = np.stack((base, base + 1), axis=1)
    record = record_incident_components(cfg, state, n_steps, dt, indices)
    spectra = transform(record, freqs, dt, kind="E")
    first, second = spectra[..., 0], spectra[..., 1]
    weights = np.abs(np.asarray(cfg.incidence["e_hat"]))
    source = np.where(weights != 0, np.arange(3), np.argmax(weights))
    ratio = second[..., source] / first[..., source]
    phase = ratio.astype(jnp.result_type(ratio, 1j)) ** (-jnp.asarray(cfg.projections[:3]))
    return first * phase


def scattering_response(
    sim: Any,
    result: Any,
    theta: Any,
    phi: Any,
    phase_reference: tuple[float, float, float],
    freqs: Any | None = None,
) -> ScatteringResponse:
    """Return E_s = A(x0) F exp(-jkR)/R in the global theta/phi basis.

    Positions are metres and angles radians. Only concrete primal nodes and
    stored NTFF bins are admitted. Incident replay has no material tangent;
    all operations on the measured far field remain JAX differentiable.
    """
    from rfx.grid import Grid
    from rfx.rcs import RCSResult, ScatteringResponse
    from rfx.measurement.farfield import (
        C0, _read_faces, _require_frequency_records, compute_far_field_jax,
        require_box_encloses_injected_region)
    from rfx.sources.tfsf import tfsf_from_declaration, tfsf_injection_planes
    from rfx._internal._precision import resolve_coefficient_dtype

    entry = sim._tfsf
    if entry is None:
        raise RfxUnsupported("scattering_response requires a TF/SF source")
    if not entry.closed_box:
        raise RfxUnsupported("scattering_response requires closed_box=True")
    grid = result.grid
    if sim._uses_nonuniform_mesh or not isinstance(grid, Grid):
        raise RfxUnsupported("scattering_response refuses non-uniform/graded mesh")
    if sim._refinement is not None:
        raise RfxUnsupported("scattering_response refuses subgrids/refinement")
    if sim._mode != "3d" or grid.is_2d:
        raise RfxUnsupported("scattering_response refuses 2-D mode")
    from rfx.runners._admission import DETECTORS
    from rfx._declarations import drive_groups
    others = ["add_source()" if name == "_ports" else f"add{name[:-1]}()"
              for name, entries in drive_groups(sim) if entries and name != "_tfsf"]
    if others:
        raise RfxUnsupported(
            "scattering_response refuses a second source beside the plane wave (" + ", ".join(others) + "): "
            "the far field holds the field of both, and only the plane wave's part belongs to F. Repeat the solve with "
            "the plane wave alone")
    if DETECTORS[("_materials", "kerr")](sim):
        raise RfxUnsupported("scattering_response refuses a Kerr χ³ material: F is linear scattering")
    for leaf in jax.tree_util.tree_leaves(result.ntff_data):
        sharding = getattr(leaf, "sharding", None)
        if sharding is not None and len(sharding.device_set) > 1:
            raise RfxUnsupported("scattering_response refuses multi-device results")
    box = result.ntff_box
    if box is None or result.ntff_data is None:
        raise ValueError("scattering_response requires an NTFF box on the result")
    n_steps = result.time_series.shape[0]
    with jax.ensure_compile_time_eval():
        cfg, state = tfsf_from_declaration(entry, grid, sim._freq_max, n_steps=n_steps,
                                          dtype=resolve_coefficient_dtype(sim._precision))
        require_box_encloses_injected_region(box, tfsf_injection_planes(cfg), shape=grid.shape)
        x0 = np.asarray(phase_reference, dtype=float)
        if x0.shape != (3,) or not np.all(np.isfinite(x0)):
            raise ValueError("phase_reference must be a finite primal grid node strictly inside the TF box")
        node = tuple(grid.index_of(a, x) for a, x in zip("xyz", x0))
        if any(x != grid.node_of(a, i) for a, x, i in zip("xyz", x0, node)):
            raise ValueError("phase_reference must be exactly a primal grid node; never snapped")
        if not all(getattr(cfg, a + "_lo") < i < getattr(cfg, a + "_hi") for a, i in zip("xyz", node)):
            raise ValueError("phase_reference must be strictly inside the TF box")
        bins = np.asarray(box.freqs)
        requested = bins if freqs is None else np.asarray(freqs)
        if requested.ndim != 1 or not requested.size or not np.all(np.isfinite(requested)):
            raise ValueError("requested frequencies must be finite NTFF bins")
        selected = []
        for f in requested:
            matches = np.flatnonzero(bins.astype(np.float64) == float(f))
            if not len(matches):
                raise ValueError(f"requested frequency {f} is not an NTFF bin")
            selected.append(int(matches[0]))
        indices = jnp.asarray(selected)
        frequencies = jnp.asarray(bins[selected])
        vector = incident_vector(cfg, state, n_steps, bins, grid.dt, node)[indices]
        e_hat = jnp.asarray(cfg.incidence["e_hat"])
        amplitude = vector @ e_hat
        if not np.all(np.isfinite(vector)) or not np.all(np.isfinite(amplitude)) or np.any(np.abs(amplitude) == 0):
            raise ValueError("zero or non-finite incident spectrum")
        residual = jnp.linalg.norm(vector - amplitude[:, None] * e_hat, axis=-1) / jnp.abs(amplitude)
    data = result.ntff_data
    _require_frequency_records(data, bins)
    if selected != list(range(len(bins))):
        data = data._replace(
            **{name: jnp.asarray(face)[indices] for name, face in _read_faces(data).items()},
            **{f"c_{name}": None for name in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")})
        box = box._replace(freqs=frequencies)
    ff = compute_far_field_jax(data, box, grid, theta, phi)
    th, ph = jnp.meshgrid(jnp.asarray(theta), jnp.asarray(phi), indexing="ij")
    s_hat = jnp.stack((jnp.sin(th) * jnp.cos(ph), jnp.sin(th) * jnp.sin(ph), jnp.cos(th)), axis=-1)
    factor = jnp.exp(-2j * jnp.pi * frequencies[:, None, None] / C0 * (s_hat @ jnp.asarray(x0))) / amplitude[:, None, None]
    ft, fp = ff.E_theta * factor, ff.E_phi * factor
    power = 4 * jnp.pi * (jnp.abs(ft) ** 2 + jnp.abs(fp) ** 2)
    rcs = RCSResult(frequencies, jnp.asarray(theta), jnp.asarray(phi),
                    10 * jnp.log10(jnp.maximum(power, 1e-30)), power, None)
    info = cfg.incidence
    return ScatteringResponse(
        rcs=rcs, F_theta=ft, F_phi=fp, incident_spectrum=amplitude,
        reference_position=jnp.asarray(x0), polarization=entry.polarization,
        k_hat=jnp.asarray(info["k_hat"]), e_hat=jnp.asarray(info["e_hat"]),
        h_hat=jnp.asarray(info["h_hat"]), requested_k_hat=jnp.asarray(info["requested_k_hat"]),
        angle_error_deg=jnp.asarray(info["angle_error_deg"]),
        incident_vector=vector, cross_polar_residual=residual)
