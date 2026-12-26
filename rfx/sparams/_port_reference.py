"""The S reference of a line port: its declared ``impedance=``.

Every S producer that admits an MSL or coax port forms its power waves at the
line impedance (Hammerstad-Jensen Z0 for MSL, built TEM Z0 for coax) and
then refers the matrix to each port's declared ``impedance=`` through
:func:`renormalize_power_waves`, once, before the opt-in passivity projection.

Import contract (as ``rfx.sparams._common``): only external ``rfx.*`` / stdlib
/ jax / numpy, never ``rfx.api``.
"""

from __future__ import annotations

from rfx.errors import ConfigurationWarning
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.scale import times_measured, working


def renormalize_power_waves(S, z_from, z_to):
    """Refer a power-wave S-matrix from one real reference per port to another.

    Power waves at a real positive reference Z: a = (V + Z I)/(2 sqrt Z),
    b = (V - Z I)/(2 sqrt Z). Changing Z to Z' per port gives
    a' = c (a - r b), b' = c (b - r a) with r = (Z' - Z)/(Z' + Z) and
    c = (Z + Z')/(2 sqrt(Z Z')), so with b = S a

        S' = C (S - R)(I - R S)^-1 C^-1,   R = diag(r), C = diag(c).

    ``S`` is ``(n, n, n_freqs)`` (``S[receiver, driven, f]``) or ``(n, n)``;
    the formula is applied per frequency bin. A jax array (or tracer) is
    transformed with ``jnp`` and stays differentiable; a NumPy array is
    transformed with NumPy at its own precision. ``z_from`` and ``z_to`` are
    ``(n,)`` real positive impedances; either may be traced (a line impedance
    that depends on a design variable), and then every port is transformed
    with ``jnp`` and the value checks are left to the caller; the NaN-column
    confinement below then does not apply.

    When ``z_to == z_from`` for every port, ``S`` itself is returned (same
    object, nothing computed). Ports whose reference does not change enter
    the product in block form: the columns driven at a changed port read
    only the columns driven at changed ports, so a NaN column driven at an
    unchanged port (a refused column) stays confined to itself. An entry that
    depends on a missing one is NaN, and gives neither ``S`` nor the
    impedances a derivative.
    """
    n = int(S.shape[0])
    if S.ndim not in (2, 3) or S.shape[1] != n:
        raise ValueError(
            "renormalize_power_waves: S must be (n, n) or (n, n, n_freqs), "
            f"got shape {tuple(S.shape)}")
    zf, zt = _concrete(z_from), _concrete(z_to)
    if zf is None or zt is None:
        xp = jnp
        zf, zt = working(z_from, z_to)
        if zf.shape != (n,) or zt.shape != (n,):
            raise ValueError(
                f"renormalize_power_waves: z_from and z_to must be ({n},), "
                f"got {zf.shape} and {zt.shape}")
        if jnp.iscomplexobj(zf) or jnp.iscomplexobj(zt):
            raise ValueError(
                "renormalize_power_waves: z_from and z_to must be real "
                f"impedances, got dtypes {zf.dtype} and {zt.dtype}")
        m, k = np.arange(n), np.arange(0)
    else:
        for name, z in (("z_from", zf), ("z_to", zt)):
            if (z.shape != (n,) or np.iscomplexobj(z)
                    or not np.all(np.isfinite(z))
                    or not np.all(z > 0)):
                raise ValueError(
                    f"renormalize_power_waves: {name} must be {n} finite "
                    f"positive real impedances, got {z!r}")
        if np.array_equal(zf, zt):
            return S
        xp = np if isinstance(S, np.ndarray) else jnp
        m = np.flatnonzero(zf != zt)
        k = np.flatnonzero(zf == zt)

    if isinstance(zf, np.ndarray):
        zf, zt = working(zf, zt, xp=np)
    out_dtype = xp.result_type(S.dtype, xp.complex64)
    r = (zt - zf) / (zt + zf)
    c = (zf + zt) / (2.0 * (np if isinstance(zf, np.ndarray) else jnp).sqrt(zf * zt))
    rm, cm = r[m], c[m]

    s_f = xp.moveaxis(S if S.ndim == 3 else S[..., None], -1, 0)
    s_mm = s_f[:, m][:, :, m]
    s_km = s_f[:, k][:, :, m]
    has_mm = xp.isfinite(s_mm).all(axis=(-2, -1), keepdims=True)
    has_km = xp.isfinite(s_km).all(axis=-1, keepdims=True)
    s_mm = xp.where(has_mm, s_mm, 0)
    s_km = xp.where(has_km, s_km, 0)
    missing = xp.asarray(complex(np.nan, np.nan), dtype=out_dtype)
    eye_m = xp.eye(m.size, dtype=out_dtype)
    kmat = eye_m - rm[:, None] * s_mm

    def _right_y(p):
        return xp.swapaxes(
            xp.linalg.solve(xp.swapaxes(kmat, -1, -2), xp.swapaxes(p, -1, -2)),
            -1, -2)

    s_mm_minus_r = s_mm - rm[:, None] * eye_m
    out_mm = xp.where(has_mm, cm[:, None] * _right_y(s_mm_minus_r) / cm[None, :], missing)
    out_km = xp.where(has_mm & has_km, _right_y(s_km) / cm[None, :], missing)
    if k.size:
        s_mk = s_f[:, m][:, :, k]
        s_kk = s_f[:, k][:, :, k]
        has_mk = xp.isfinite(s_mk).all(axis=-2, keepdims=True)
        s_mk = xp.where(has_mk, s_mk, 0)
        x = xp.linalg.solve(kmat, rm[:, None] * s_mk)
        out_mk = xp.where(has_mm & has_mk, cm[:, None] * (s_mk + s_mm_minus_r @ x), missing)
        out_kk = xp.where(has_mm & has_km & has_mk, s_kk + s_km @ x, missing)
        top = xp.concatenate([out_mm, out_mk], axis=-1)
        bottom = xp.concatenate([out_km, out_kk], axis=-1)
        blocked = xp.concatenate([top, bottom], axis=-2)
    else:
        blocked = out_mm
    inv = np.argsort(np.concatenate([m, k]))
    out = xp.moveaxis(blocked[:, inv][:, :, inv], 0, -1).astype(out_dtype)
    return out if S.ndim == 3 else out[..., 0]


def _concrete(z):
    """``z`` as a concrete NumPy array (float64 when real), or ``None`` when traced."""
    try:
        raw = np.asarray(z)
    except jax.errors.TracerArrayConversionError:
        return None
    if np.iscomplexobj(raw):
        return raw
    return np.asarray(raw, dtype=np.float64)


def warn_line_reference_mismatch(extractor, ports, *, rel_tol=0.05):
    """Say once per port when the declared reference is far from the line Z0.

    ``ports`` is ``((label, declared_ohm, line_ohm), ...)``. The
    declared ``impedance=`` is the reference of the returned S (exact for
    real references), so the gap is not an extraction error: a line whose Z0
    is far from the reference reflects at the port plane by
    |Z0 - R|/(Z0 + R), and that reflection is in S as a property of the
    declared line.
    """
    for label, declared, line in ports:
        declared, line = float(declared), float(line)
        if line <= 0.0 or abs(declared - line) / line <= rel_tol:
            continue
        warnings.warn(
            f"{extractor}: the registered {label} port impedance "
            f"({declared:.2f} ohm), which is the reference impedance of the "
            f"returned S, differs {abs(declared - line) / line * 100:.1f}% "
            f"from the {'built' if label == 'coax' else 'analytic'} {label} line Z0 ({line:.2f} ohm, "
            "line_impedances). S therefore includes the line-to-reference "
            f"mismatch at that port (|Gamma| = "
            f"{abs(declared - line) / (declared + line):.3f}). Pass a "
            "matching pin_radius/outer_radius (coax) or width/height/"
            "eps_r_sub (msl), or impedance= equal to the line Z0, if the "
            "line's own reference is wanted.", ConfigurationWarning,
            stacklevel=3,
        )


def coax_two_port_line_waves(S, grid, eps_scale, z_tem, *, center_xy,
                             pin_radius, outer_radius, ladders):
    """The coax two-port's S as power waves at each ladder's line impedance.

    Returns ``(S_line, line_impedances)``. The wave split is a
    voltage-only ratio, so its waves sit at the impedance of the line under
    each probe ladder. Without ``eps_scale`` that is the stamped fill's
    per-port ``z_tem`` from each source's solved TEM profile. ``eps_scale``
    multiplies the fill's permittivity, so the line under ladder ``i`` is
    ``z_tem[i] / sqrt(s_i)``, ``s_i`` the scale over the annulus cells of that
    ladder's planes, and a voltage ratio between ladders on unequal lines
    becomes a power-wave ratio by ``sqrt(Z_driven / Z_receiver)``. A concrete
    scale that is not uniform over a ladder is refused (the ladder fit
    assumes one uniform line there); a traced one is averaged.
    """
    z_tem = np.broadcast_to(np.asarray(z_tem, dtype=float), (len(ladders),))
    if eps_scale is None:
        root = np.sqrt(z_tem)
        if np.all(z_tem == z_tem[0]):
            return S, z_tem.copy()
        return S * (root[None, :, None] / root[:, None, None]), z_tem.copy()
    from rfx.model.coax_stamp import coax_cross_section
    annulus = (coax_cross_section(grid, center_xy, outer_radius)
               & ~coax_cross_section(grid, center_xy, pin_radius))
    scale = jnp.broadcast_to(jnp.asarray(eps_scale), grid.shape)
    z_line = []
    for i, zs in enumerate(ladders):
        zs = np.asarray(zs, dtype=int)
        cells = scale[:, :, zs][annulus]
        concrete = _concrete(cells)
        if concrete is None:
            z_line.append(float(z_tem[i]) / jnp.sqrt(jnp.mean(cells)))
            continue
        if np.ptp(concrete) > 1e-6 * float(np.max(np.abs(concrete))):
            raise ValueError(
                "compute_coaxial_two_port(): eps_scale varies over the "
                f"annulus of probe ladder {i} (from {concrete.min():.6g} to "
                f"{concrete.max():.6g}); the ladder reads one uniform line, "
                "so keep eps_scale uniform over each probe ladder and put "
                "the device between them.")
        z_line.append(float(z_tem[i]) / float(np.sqrt(concrete.mean())))
    if all(isinstance(z, float) for z in z_line):
        z_line = np.asarray(z_line, dtype=np.float64)
        if np.all(z_line == z_line[0]):
            return S, z_line
        root = np.sqrt(z_line)
    else:
        z_line = jnp.stack([jnp.asarray(z) for z in z_line])
        root = jnp.sqrt(z_line)
    return times_measured(S, root[None, :, None] / root[:, None, None]), z_line
