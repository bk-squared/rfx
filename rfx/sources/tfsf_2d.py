"""2D auxiliary grid for oblique-incidence TFSF plane waves.

Supports three auxiliary field layouts:

**TMz** (xy-plane): Ez out-of-plane, Hx/Hy in-plane.
  Used for ``ez`` polarization oblique incidence.
  Periodic in y, CFS-CPML on x boundaries.

**TEz** (xz-plane): Ey out-of-plane, Hx/Hz in-plane.
  Used for ``ey`` polarization oblique incidence.
  Periodic in z, CFS-CPML on x boundaries.

**TMxy** (xy-plane): Hz out-of-plane, Ex/Ey in-plane.
  The y-uniform envelope for ``p`` needs only a single x line.

All modes use the same cell size ``dx`` as the 3D simulation so
numerical dispersion matches exactly at any angle.

Oblique wavevector — Bloch field-transformation
-------------------------------------------------------
The intended oblique transverse wavenumber is ``k_y = k0·sinθ`` (``k0 =
2π·f0/c``).  A plain-periodic transverse wrap (``jnp.roll`` with no phase)
cannot sustain a non-commensurate ``k_y`` and pulls the effective angle DOWN
(the under-tilt: 60° injected as ~25°).  The fix uses the standard
**field-transformation** method: write the physical field as
``F_phys(x,y,t) = P(x,y,t)·exp(-j·k_y·y)`` with ``P`` genuinely L_y-periodic.
A **y-uniform** complex ``P`` then represents the oblique wave exactly.  The
transverse difference operators pick up ``exp(∓j·k_y·dx)`` on the rolled
neighbour (the wrap stays a plain ``jnp.roll``); ``(e^{-j k_y dx}-1)/dx`` is
the exact discrete Yee y-derivative for wavenumber ``k_y``, so 3D-grid
dispersion match — and thus low TFSF leakage — is preserved.  Fields are
COMPLEX on the aux grid; the physical (real) incident field re-applied to the
3D faces is ``Re(P·exp(-j·k_y·y))``.

Because ``k_y`` is fixed at f0, the oblique source is **narrowband**: a
complex analytic modulated Gaussian (carrier ``exp(-j·2π·f0·(t-t0))``,
y-uniform).  Accuracy is best when the pulse energy sits at f0 (fractional
``bandwidth`` ≲ 0.3 keeps the injected Poynting angle within a few % of the
request; broadband oblique would need a 1D-aux-along-k̂ method).  Normal
incidence (``angle_deg=0``) does NOT use this path — it stays on the 1D aux
grid (``rfx/sources/tfsf.py``) and is unaffected.

Reference: Taflove & Hagness Ch. 5/13 (field-transformation / periodic FDTD);
S. C. Tan and G. E. Potter, IEEE T-AP 58(9), 2010.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.boundaries.cpml import CPMLParams, PEAK_SHIFT, _cpml_profile
from rfx.core.yee import EPS_0, MU_0, MaterialArrays, component_h_materials
from rfx.errors import RfxRefusal
from rfx.sources._tfsf_bounds import axis_nodes
from rfx.sources.launch_amplitude import carrier_drive


AUX_N_CPML = 200
AUX_CPML_ORDER = 3
AUX_CPML_KAPPA_MAX = 1.0
AUX_CPML_R_ASYMPTOTIC = 1e-28
AUX_N_MARGIN_X = 25
AUX_SRC_OFFSET = 3



class TFSF2DState(NamedTuple):
    """2D auxiliary grid state for oblique TFSF.

    Field semantics depend on mode:
      TMz: ez_2d=Ez, hx_2d=Hx, hy_2d=Hy  (xy-plane)
      TEz: ez_2d=Ey, hx_2d=Hx, hy_2d=Hz  (xz-plane)
      TMxy: ez_2d=Ey, hx_2d=Ex, hy_2d=Hz (xy-plane). ``remainder`` holds what
      rounding leaves out of each of the seven arrays, in the same order, and
      the absorber memories are those of the undivided difference.
    """
    ez_2d: jnp.ndarray
    hx_2d: jnp.ndarray
    hy_2d: jnp.ndarray
    psi_ez_xlo: jnp.ndarray
    psi_ez_xhi: jnp.ndarray
    psi_hy_xlo: jnp.ndarray
    psi_hy_xhi: jnp.ndarray
    step: jnp.ndarray
    remainder: tuple = ()


class Azimuth(NamedTuple):
    """The split of the line's wave onto the two transverse axes of the 3-D grid.

    A Yee wave with transverse phases ty and tz per cell is the rotation of the line's
    wave with one phase T, where 2 sin(T/2) is the root of the sum of the squares of
    2 sin(ty/2) and 2 sin(tz/2). ``faces`` holds (electric component, magnetic component,
    curl sign, electric weight, magnetic weight). A weight carries the direction and the
    half-cell phases, so the launch leaks as little as at zero azimuth. T is real up to |ty| + |tz| = pi, where its
    derivative in the angle has no limit unless one of the two is zero; :func:`require_travelling_carrier` ends just
    before.
    """
    phi_deg: float
    k_y: float
    k_z: float
    faces: tuple


LINE_SHARE = 1 - 1e-4
"""The part of the source line's range a turned wave may use, so that single precision still resolves the distance to
its end."""


def _turn(phi_deg):
    """Cosine and sine of the azimuth in double precision, whatever number declares it."""
    turn = np.radians(float(phi_deg))
    return np.cos(turn), np.sin(turn)


def split_azimuth(k_t, phi_deg, dx, polarization, xp):
    """Return the line's wavenumber and the split for a transverse wavenumber turned by ``phi_deg``.

    With a = |ty|/2 and b = |tz|/2 the line has sin^2(T/2) = sin^2 a + sin^2 b and cos^2(T/2) = cos(a + b) cos(a - b),
    which keeps its digits where T comes near pi.
    """
    cosine, sine = _turn(phi_deg)
    k_y, k_z = k_t * cosine, k_t * sine
    y, z = cosine * xp.sinc(k_y * dx / 2 / np.pi), sine * xp.sinc(k_z * dx / 2 / np.pi)
    size = xp.sqrt(y * y + z * z)
    both, apart = (xp.cos(k_t * float(dx / 2 * (abs(cosine) + side * abs(sine)))) for side in (1, -1))
    line = 2 * xp.arctan2(k_t * dx * size / 2, xp.sqrt(xp.maximum(both * apart, 0.))) / dx
    y, z = y / size, z / size
    shift = line if polarization == "p" else 0.
    at_y, at_z = (xp.cos(turn) - 1j * xp.sin(turn) for turn in ((k_y - shift) * dx / 2, (k_z - shift) * dx / 2))
    if polarization == "p":
        faces = (("ey", "hz", -1., y * at_y, y * at_y), ("ez", "hy", 1., z * at_z, -z * at_z))
    else:
        faces = (("ez", "hy", 1., y * at_z, y * at_z), ("ey", "hz", -1., -z * at_y, z * at_y))
    return line, Azimuth(float(phi_deg), k_y, k_z, faces)


class TFSF2DConfig(NamedTuple):
    """Configuration for 2D auxiliary grid TFSF.

    ``n2y`` counts y samples for TMz, z samples for TEz and one for TMxy.
    ``sheet`` is the TMxy magnetic drive per step for ``src_amp`` = 1, sign included,
    up to where the Gaussian is zero in float32. ``amplitude`` is the launched
    ``|E|`` declared; ``src_amp`` is the drive that launches it at this angle.
    """
    x_lo: int
    x_hi: int
    n2x: int
    n2y: int
    i0_x: int
    i0_y: int
    src_x: int
    src_amp: float
    src_t0: float
    src_tau: float
    src_fcen: float
    theta: float
    cos_theta: float
    sin_theta: float
    k_transverse: float
    electric_component: str
    magnetic_component: str
    curl_sign: float
    direction: str
    direction_sign: float
    transverse_axis: str
    n_cpml: int
    b_cpml: jnp.ndarray
    c_cpml: jnp.ndarray
    kappa_cpml: jnp.ndarray
    grid_pad: int
    angle_deg: float
    dx_1d: float
    mode: str
    magnetic_lo: CPMLParams
    magnetic_hi: CPMLParams
    far_wall: str = ""
    sheet: Any = ()
    amplitude: float = 1.0
    dt: float = 0.0
    azimuth: Azimuth | None = None


def init_tfsf_2d(
    nx: int,
    ny: int,
    dx: float,
    dt: float,
    *,
    nz: int | None = None,
    cpml_layers: int = 0,
    face_pads=None,
    tfsf_margin: int = 3,
    f0: float = 5e9,
    bandwidth: float = 0.5,
    amplitude: float = 1.0,
    polarization: str = "ez",
    direction: str = "+x",
    theta_deg: float = 0.0,
    waveform: str = "modulated_gaussian",
    aux_n_cpml: int | None = None,
    aux_cpml_order: int | None = None,
    aux_cpml_kappa_max: float | None = None,
    aux_cpml_r_asymptotic: float | None = None,
    far_wall: str = "",
    peak_shift: float = PEAK_SHIFT,
    phi_deg: float = 0.0,
) -> tuple[TFSF2DConfig, TFSF2DState]:
    """Initialize 2D auxiliary grid for oblique-incidence TFSF.

    TMz mode (ez polarization): 2D grid in xy-plane, periodic in y.
    TEz mode (ey polarization): 2D grid in xz-plane, periodic in z.
    TMxy mode (p polarization): one line with the y Bloch phase.
    A nonzero ``phi_deg`` turns the plane of incidence of ``s`` or ``p`` from xy toward xz; the line
    then has one transverse sample.
    CFS-CPML on x boundaries only.

    The auxiliary absorber profiles are float32 because run admission refuses
    float64 oblique Bloch.

    Parameters
    ----------
    nz : int | None
        Number of cells in z (3D grid).  Required for ey oblique
        (TEz mode).  Ignored for ez polarization.

    A positive incidence angle tilts the injected energy flow toward the positive transverse axis for ``direction="+x"`` and toward the negative one for ``"-x"``.
    """
    return _build_bloch(nx, ny, dx, dt, nz=nz, cpml_layers=cpml_layers, face_pads=face_pads,
                        tfsf_margin=tfsf_margin, f0=f0, bandwidth=bandwidth, amplitude=amplitude,
                        polarization=polarization, direction=direction, theta_deg=theta_deg,
                        waveform=waveform, far_wall=far_wall, peak_shift=peak_shift, phi_deg=phi_deg,
                        aux_n_cpml=aux_n_cpml,
                        aux_cpml_order=aux_cpml_order, aux_cpml_kappa_max=aux_cpml_kappa_max,
                        aux_cpml_r_asymptotic=aux_cpml_r_asymptotic)


def _build_bloch(nx, ny, dx, dt, *, nz, cpml_layers, face_pads, tfsf_margin, f0,
                 bandwidth, amplitude, polarization, direction, theta_deg, waveform,
                 far_wall, peak_shift=PEAK_SHIFT, phi_deg=0.0, angle_override=None, aux_n_cpml=None, aux_cpml_order=None,
                 aux_cpml_kappa_max=None, aux_cpml_r_asymptotic=None):
    """The declaration selects the auxiliary grid. Only the stepped angle sets propagation."""
    from rfx.sources.tfsf import pulse_timing, resolve_waveform, slab_bounds
    resolve_waveform(waveform, theta_deg, "bloch")
    if waveform != "modulated_gaussian":
        raise ValueError('Bloch requires waveform="modulated_gaussian"')
    polarization = "ez" if polarization == "s" else polarization
    if polarization not in ("ez", "ey", "p"):
        raise ValueError(f"polarization must be 'ez', 'ey', 's' or 'p', got {polarization!r}")
    if phi_deg != 0 and polarization == "ey":
        raise ValueError("nonzero phi_deg requires polarization='s' or 'p'")
    if direction not in ("+x", "-x"):
        raise ValueError(f"direction must be '+x' or '-x', got {direction!r}")
    if abs(theta_deg) >= 90.0:
        raise ValueError(f"|angle_deg| must be < 90, got {theta_deg}")

    mode = {"ez": "TMz", "ey": "TEz", "p": "TMxy"}[polarization]

    inner = axis_nodes("x", nx, tfsf_margin, cpml_layers, face_pads)
    x_lo, x_hi = slab_bounds(nx, inner, far_wall)

    if mode == "TMxy" or phi_deg != 0:
        n2y = 1
    elif mode == "TMz":
        n2y = ny
    else:
        if nz is None:
            raise ValueError(
                "nz is required for ey oblique TFSF (TEz mode)"
            )
        n2y = nz

    n_cpml_2d = AUX_N_CPML if aux_n_cpml is None else int(aux_n_cpml)
    n_tfsf_x = x_hi - x_lo + 2
    n_margin_x = AUX_N_MARGIN_X

    n2x = n_cpml_2d + n_margin_x + n_tfsf_x + n_margin_x + n_cpml_2d

    i0_x = n_cpml_2d + n_margin_x
    i0_y = 0

    if direction == "+x":
        src_x = n_cpml_2d + AUX_SRC_OFFSET
    else:
        src_x = n2x - n_cpml_2d - AUX_SRC_OFFSET - 2

    profile_options: dict[str, Any] = dict(
        order=AUX_CPML_ORDER if aux_cpml_order is None else int(aux_cpml_order),
        kappa_max=AUX_CPML_KAPPA_MAX if aux_cpml_kappa_max is None else float(aux_cpml_kappa_max),
        R_asymptotic=(AUX_CPML_R_ASYMPTOTIC if aux_cpml_r_asymptotic is None
                      else float(aux_cpml_r_asymptotic)),
        alpha_max=peak_shift,
    )
    prof = _cpml_profile(n_cpml_2d, dt, dx, dtype=jnp.float32, **profile_options)
    magnetic_lo = _cpml_profile(
        n_cpml_2d, dt, dx, dtype=jnp.float32, sample_offset=0.5, **profile_options)
    magnetic_hi = _cpml_profile(
        n_cpml_2d, dt, dx, dtype=jnp.float32, sample_offset=-0.5, **profile_options)
    b_prof, c_prof, kappa_prof = prof.b, prof.c, prof.kappa

    require_travelling_carrier(theta_deg if angle_override is None else angle_override, f0, dx, dt, phi_deg)
    tau, t0 = pulse_timing(waveform, f0, bandwidth)

    if polarization == "ez":
        electric_component = "ez"
        magnetic_component = "hy"
        curl_sign = 1.0
        transverse_axis = "y"
    else:
        electric_component = "ey"
        magnetic_component = "hz"
        curl_sign = -1.0
        transverse_axis = "y" if mode == "TMxy" else "z"

    direction_sign = 1.0 if direction == "+x" else -1.0

    theta, cos_theta, sin_theta, k_transverse = oblique_angle_fields(
        float(theta_deg), f0, direction_sign, np)
    azimuth = None
    if phi_deg != 0:
        k_transverse, azimuth = split_azimuth(k_transverse, phi_deg, float(dx), polarization, np)

    launch = float(carrier_drive(f0, float(dt), float(dx), float(k_transverse) * dx / 2))

    config = TFSF2DConfig(
        x_lo=x_lo, x_hi=x_hi,
        n2x=n2x, n2y=n2y,
        i0_x=i0_x, i0_y=i0_y,
        src_x=src_x,
        src_amp=float(amplitude) * launch,
        amplitude=float(amplitude),
        dt=float(dt),
        src_t0=float(t0),
        src_tau=float(tau),
        src_fcen=float(f0),
        theta=float(theta),
        cos_theta=float(cos_theta),
        sin_theta=float(sin_theta),
        k_transverse=float(k_transverse),
        electric_component=electric_component,
        magnetic_component=magnetic_component,
        curl_sign=float(curl_sign),
        direction=direction,
        direction_sign=float(direction_sign),
        transverse_axis=transverse_axis,
        n_cpml=n_cpml_2d,
        b_cpml=jnp.asarray(b_prof, dtype=jnp.float32),
        c_cpml=jnp.asarray(c_prof, dtype=jnp.float32),
        kappa_cpml=jnp.asarray(kappa_prof, dtype=jnp.float32),
        grid_pad=inner[0] - tfsf_margin,
        angle_deg=float(theta_deg),
        dx_1d=float(dx),
        mode=mode,
        magnetic_lo=magnetic_lo,
        magnetic_hi=magnetic_hi,
        far_wall=far_wall,
        azimuth=azimuth,
    )

    state = TFSF2DState(
        ez_2d=jnp.zeros((n2x, n2y), dtype=jnp.complex64),
        hx_2d=jnp.zeros((n2x, n2y), dtype=jnp.complex64),
        hy_2d=jnp.zeros((n2x, n2y), dtype=jnp.complex64),
        psi_ez_xlo=jnp.zeros((n_cpml_2d, n2y), dtype=jnp.complex64),
        psi_ez_xhi=jnp.zeros((n_cpml_2d, n2y), dtype=jnp.complex64),
        psi_hy_xlo=jnp.zeros((n_cpml_2d, n2y), dtype=jnp.complex64),
        psi_hy_xhi=jnp.zeros((n_cpml_2d, n2y), dtype=jnp.complex64),
        step=jnp.array(0, dtype=jnp.int32),
    )
    if mode == "TMxy":
        from rfx.stepping.tfsf_2d import _magnetic_sheet
        config = config._replace(sheet=_magnetic_sheet(config, float(dt)))
        state = state._replace(remainder=tuple(
            jnp.zeros_like(getattr(state, name)) for name in _AUX_CARRY_FIELDS))

    if angle_override is not None:
        config = with_angle(config, angle_override)
    return config, state


















_AUX_CARRY_FIELDS = ("ez_2d", "hx_2d", "hy_2d",
                     "psi_ez_xlo", "psi_ez_xhi", "psi_hy_xlo", "psi_hy_xhi")


def _narrow_to_carry(st_in: TFSF2DState, st_out: TFSF2DState) -> TFSF2DState:
    """Return ``st_out`` with every complex field back at ``st_in``'s dtype.

    ``dx``/``dt``/``t`` reach the update bodies as numpy float64
    scalars (derived from ``grid.dt``), and numpy scalars are strongly typed
    in JAX. Under ``jax_enable_x64`` they promote the scalar precomputes
    (``dt/MU_0``, ``exp(-1j*k_y*dx)``, the source term) and hence the whole
    returned aux state to complex128, while the carry was allocated
    complex64 — a lax.scan carry-type mismatch.

    The narrowing is done on the OUTPUT rather than by casting dx/dt/t on the
    way in, and that ordering is deliberate: those scalar precomputes are
    evaluated in float64/complex128 today and rounded once at the point they
    meet the complex64 arrays. Casting the inputs first would move the
    rounding earlier (``float32(dt)/MU_0`` instead of ``float32(dt/MU_0)``,
    ``exp`` evaluated in complex64 instead of complex128-then-rounded) and
    perturb the default path by an ULP. Narrowing the output cannot: with x64
    off every field here is ALREADY the carry dtype, so this is a no-op and
    the path is bit-identical by construction.

    Derived from the state, never pinned to complex64, so the complex
    aux-grid carry the oblique-Bloch path needs is preserved and a
    complex128 aux state would stay complex128.
    """
    repl = {}
    for name in _AUX_CARRY_FIELDS:
        want = getattr(st_in, name).dtype
        cur = getattr(st_out, name)
        if cur.dtype != want:
            repl[name] = cur.astype(want)
    return st_out._replace(**repl) if repl else st_out


def update_tfsf_2d_h(cfg: TFSF2DConfig, st: TFSF2DState,
                      dx: float, dt: float) -> TFSF2DState:
    """Advance 2D auxiliary H: H^{n-1/2} -> H^{n+1/2}.

    TMxy includes the magnetic drive here.
    """
    from rfx.stepping.tfsf_2d import _update_h_tez
    from rfx.stepping.tfsf_2d import _update_h_tmz
    if cfg.mode == "TMxy":
        from rfx.stepping.tfsf_2d import _update_h_tmxy
        out = _update_h_tmxy(cfg, st, dx, dt)
    elif cfg.mode == "TEz":
        out = _update_h_tez(cfg, st, dx, dt)
    else:
        out = _update_h_tmz(cfg, st, dx, dt)
    return _narrow_to_carry(st, out)


def update_tfsf_2d_e(cfg: TFSF2DConfig, st: TFSF2DState,
                      dx: float, dt: float, t: float) -> TFSF2DState:
    """Advance 2D auxiliary E: E^n -> E^{n+1} + source injection.

    TMxy updates both in-plane electric fields from Hz.
    """
    from rfx.stepping.tfsf_2d import _update_e_tez
    from rfx.stepping.tfsf_2d import _update_e_tmz
    if cfg.mode == "TMxy":
        from rfx.stepping.tfsf_2d import _update_e_tmxy
        out = _update_e_tmxy(cfg, st, dx, dt)
    elif cfg.mode == "TEz":
        out = _update_e_tez(cfg, st, dx, dt, t)
    else:
        out = _update_e_tmz(cfg, st, dx, dt, t)
    return _narrow_to_carry(st, out)





def _sample_e_at_x(cfg: TFSF2DConfig, st: TFSF2DState,
                    ix_2d: int, n_trans: int) -> jnp.ndarray:
    """Read the tangential electric envelope, possibly a singleton."""
    return st.ez_2d[ix_2d, :n_trans]


def _sample_h2_at_x(cfg: TFSF2DConfig, st: TFSF2DState,
                     ix_2d: int, n_trans: int) -> jnp.ndarray:
    """Sample H2 (x-derivative component: Hy for TMz, Hz for TEz).

    Returns (n_trans,).
    """
    return st.hy_2d[ix_2d, :n_trans]


_sample_ez_at_x = _sample_e_at_x
_sample_hy_at_x = _sample_h2_at_x






def _face_incident(sample_vals, cfg: TFSF2DConfig, n_trans: int, dx: float,
                   transformed: bool):
    """Per-transverse-cell incident field to inject at a TFSF face.

    Transformed frame (complex 3D grid): the 3D grid evolves the
    SAME Bloch envelope ``P`` as the aux grid, so inject ``P`` DIRECTLY (complex,
    no phase re-application, no ``jnp.real``).  Real frame (Phase-A / open /
    CPML-transverse): reconstruct the physical field ``Re(P·exp(-j·k_t·y))``.
    """
    from rfx.stepping.tfsf_2d import _transverse_phase
    if transformed:
        return sample_vals
    return jnp.real(sample_vals * _transverse_phase(cfg, n_trans, dx))



def _apply_turned(state, cfg, coeff, driven, weight, low, high):
    """Correct both components of a field at the two launch planes of a wave turned out of xy."""
    fields = {}
    for face in cfg.azimuth.faces:
        field = getattr(state, face[driven])
        for (plane, value), sign, wall in ((low, -1., "x_lo"), (high, 1., "x_hi")):
            if cfg.far_wall != wall:
                field = field.at[plane].add((sign * face[2] * coeff * face[weight] * value).astype(field.dtype))
        fields[face[driven]] = field
    return state._replace(**fields)


def apply_tfsf_2d_e(state, cfg: TFSF2DConfig, tfsf_st: TFSF2DState,
                     dx: float, dt: float):
    """Apply E-field TFSF correction using 2D aux grid (call AFTER update_e).

    TMz mode: incident fields vary in y, broadcast along z.
      E_inc[x_lo, j, :] -= coeff * H_aux[x_lo-0.5, j]
      E_inc[x_hi+1, j, :] += coeff * H_aux[x_hi+0.5, j]

    TEz mode: incident fields vary in z, broadcast along y.
      E_inc[x_lo, :, k] -= coeff * H_aux[x_lo-0.5, k]
      E_inc[x_hi+1, :, k] += coeff * H_aux[x_hi+0.5, k]

    Signs are fixed (-coeff at x_lo, +coeff at x_hi+1) for both modes.

    Both correction signs are multiplied by ``curl_sign``, which is -1 for the ``ey`` (TEz) polarization.
    """
    coeff = dt / (EPS_0 * dx)
    if cfg.azimuth is not None:
        lo, hi = (tfsf_st.hy_2d[i, 0] for i in (cfg.i0_x - 1, cfg.i0_x + cfg.x_hi - cfg.x_lo))
        return _apply_turned(state, cfg, coeff, 0, 4, (cfg.x_lo, lo), (cfg.x_hi + 1, hi))
    i0 = cfg.i0_x
    e_ref = getattr(state, cfg.electric_component)
    ny_3d = e_ref.shape[1]
    nz_3d = e_ref.shape[2]
    transformed = bool(jnp.iscomplexobj(e_ref))

    if cfg.transverse_axis == "z":
        h_inc_lo = _face_incident(_sample_h2_at_x(cfg, tfsf_st, i0 - 1, nz_3d), cfg, nz_3d, dx, transformed)
        h_inc_hi = _face_incident(_sample_h2_at_x(cfg, tfsf_st, i0 + (cfg.x_hi - cfg.x_lo), nz_3d), cfg, nz_3d, dx, transformed)

        h_lo_3d = jnp.broadcast_to(h_inc_lo[None, :], (ny_3d, nz_3d))
        h_hi_3d = jnp.broadcast_to(h_inc_hi[None, :], (ny_3d, nz_3d))
    else:
        h_inc_lo = _face_incident(_sample_h2_at_x(cfg, tfsf_st, i0 - 1, ny_3d), cfg, ny_3d, dx, transformed)
        h_inc_hi = _face_incident(_sample_h2_at_x(cfg, tfsf_st, i0 + (cfg.x_hi - cfg.x_lo), ny_3d), cfg, ny_3d, dx, transformed)

        h_lo_3d = jnp.broadcast_to(h_inc_lo[:, None], (ny_3d, nz_3d))
        h_hi_3d = jnp.broadcast_to(h_inc_hi[:, None], (ny_3d, nz_3d))

    e_field = e_ref
    if cfg.far_wall != "x_lo":
        e_field = e_field.at[cfg.x_lo, :, :].add(
            (-cfg.curl_sign * coeff * h_lo_3d).astype(e_ref.dtype))
    if cfg.far_wall != "x_hi":
        e_field = e_field.at[cfg.x_hi + 1, :, :].add(
            (cfg.curl_sign * coeff * h_hi_3d).astype(e_ref.dtype))

    return state._replace(**{cfg.electric_component: e_field})


def apply_tfsf_2d_h(state, cfg: TFSF2DConfig, tfsf_st: TFSF2DState,
                     dx: float, dt: float):
    """Apply H-field TFSF correction using 2D aux grid (call AFTER update_h).

    TMz mode: incident fields vary in y, broadcast along z.
    TEz mode: incident fields vary in z, broadcast along y.

    H_mag[x_lo-1, ...] -= curl_sign * coeff * E_aux[x_lo, ...]
    H_mag[x_hi, ...]   += curl_sign * coeff * E_aux[x_hi+1, ...]
    """
    mu_abs = component_h_materials(MaterialArrays(None, None, 1.0), high_wall=(False, False, False))[0] * MU_0
    coeff = dt / (mu_abs * dx)
    if cfg.azimuth is not None:
        lo, hi = (tfsf_st.ez_2d[i, 0] for i in (cfg.i0_x, cfg.i0_x + cfg.x_hi + 1 - cfg.x_lo))
        return _apply_turned(state, cfg, coeff, 1, 3, (cfg.x_lo - 1, lo), (cfg.x_hi, hi))
    i0 = cfg.i0_x
    h_ref = getattr(state, cfg.magnetic_component)
    ny_3d = h_ref.shape[1]
    nz_3d = h_ref.shape[2]
    transformed = bool(jnp.iscomplexobj(h_ref))

    if cfg.transverse_axis == "z":
        e_inc_lo = _face_incident(_sample_e_at_x(cfg, tfsf_st, i0, nz_3d), cfg, nz_3d, dx, transformed)
        e_inc_hi = _face_incident(_sample_e_at_x(cfg, tfsf_st, i0 + (cfg.x_hi + 1 - cfg.x_lo), nz_3d), cfg, nz_3d, dx, transformed)

        e_lo_3d = jnp.broadcast_to(e_inc_lo[None, :], (ny_3d, nz_3d))
        e_hi_3d = jnp.broadcast_to(e_inc_hi[None, :], (ny_3d, nz_3d))
    else:
        e_inc_lo = _face_incident(_sample_e_at_x(cfg, tfsf_st, i0, ny_3d), cfg, ny_3d, dx, transformed)
        e_inc_hi = _face_incident(_sample_e_at_x(cfg, tfsf_st, i0 + (cfg.x_hi + 1 - cfg.x_lo), ny_3d), cfg, ny_3d, dx, transformed)

        e_lo_3d = jnp.broadcast_to(e_inc_lo[:, None], (ny_3d, nz_3d))
        e_hi_3d = jnp.broadcast_to(e_inc_hi[:, None], (ny_3d, nz_3d))

    h_field = h_ref
    if cfg.far_wall != "x_lo":
        h_field = h_field.at[cfg.x_lo - 1, :, :].add(
            (-cfg.curl_sign * coeff * e_lo_3d).astype(h_ref.dtype))
    if cfg.far_wall != "x_hi":
        h_field = h_field.at[cfg.x_hi, :, :].add(
            (cfg.curl_sign * coeff * e_hi_3d).astype(h_ref.dtype))

    return state._replace(**{cfg.magnetic_component: h_field})


_LAZY_EXPORTS = {
    "bloch_phase_tuple": "rfx.stepping.tfsf_2d",
}


def __getattr__(name):
    from rfx._moved_names import resolve_moved
    return resolve_moved(__name__, _LAZY_EXPORTS, name)


def oblique_angle_fields(theta_deg, f0, direction_sign, xp):
    """Carrier-angle fields in NumPy or JAX, with the launch direction's sign."""
    theta = xp.radians(theta_deg)
    cos_theta = xp.cos(theta)
    sin_theta = xp.sin(theta)
    c0 = 1.0 / np.sqrt(EPS_0 * MU_0)
    k0 = 2.0 * np.pi * f0 / c0
    k_transverse = -direction_sign * k0 * sin_theta
    return theta, cos_theta, sin_theta, k_transverse


def require_travelling_carrier(theta_deg, f0, dx, dt, phi_deg=0.0):
    """Refuse a carrier for which the mesh or the source's line has no travelling plane wave at this angle.

    The phases per cell along y and z must each stay below half a wavelength on the mesh: beyond it the cells show a
    wave that travels the other way. The line has one phase T for the two, sin^2(T/2) = sin^2(ty/2) + sin^2(tz/2),
    which is real only where |ty| + |tz| stays within half a wavelength. A turned wave may use ``LINE_SHARE`` of it.
    """
    from rfx._traced_check import traced_check

    from rfx.sources.launch_amplitude import require_carrier
    c0 = 1.0 / np.sqrt(EPS_0 * MU_0)
    turn = _turn(phi_deg)

    def check_angle(angle):
        angle = float(angle)
        across = np.pi * f0 * dx * abs(np.sin(np.radians(angle))) / c0
        along = [across * abs(part) for part in turn]
        if phi_deg != 0 and max(along) < np.pi / 2:
            if sum(along) > np.pi / 2 * LINE_SHARE:
                raise RfxRefusal(
                    f"TF/SF: at {f0 / 1e9:g} GHz, {angle:g} degrees and phi_deg={phi_deg:g} the phase of the wave turns "
                    f"by {along[0] / np.pi:.3g} and {along[1] / np.pi:.3g} wavelengths per cell along y and z. The line "
                    f"that launches a turned wave carries at most {LINE_SHARE / 2:.5g} wavelengths for the two together, "
                    "both counted without sign; use smaller cells or a lower f0")
            across = np.arcsin(np.hypot(*np.sin(along)))
        require_carrier(f0, dt, dx, angle=angle, across=across)

    traced_check("tfsf_angle_override", "travelling carrier", check_angle, theta_deg)


def with_angle(cfg, theta_deg):
    """Replace stepped angle fields; retain the declaration's kind and sizes."""
    xp = jnp if isinstance(theta_deg, jax.Array) else np
    theta_deg = float(theta_deg) if xp is np else theta_deg.astype(jnp.promote_types(theta_deg.dtype, jnp.float32))
    theta, cosine, sine, transverse = oblique_angle_fields(
        theta_deg, cfg.src_fcen, cfg.direction_sign, xp)
    azimuth = None
    if cfg.azimuth is not None:
        transverse, azimuth = split_azimuth(transverse, cfg.azimuth.phi_deg, cfg.dx_1d,
                                            "p" if cfg.mode == "TMxy" else "s", xp)
    drive = cfg.amplitude * carrier_drive(cfg.src_fcen, cfg.dt, cfg.dx_1d, transverse * cfg.dx_1d / 2, xp)
    if xp is np:
        theta, cosine, sine, transverse, drive = map(float, (theta, cosine, sine, transverse, drive))
    return cfg._replace(theta=theta, cos_theta=cosine, sin_theta=sine,
                        k_transverse=transverse, src_amp=drive, azimuth=azimuth)
