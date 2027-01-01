"""Rectangular waveguide geometry and analytical and discrete mode profiles."""

from __future__ import annotations

from rfx.model.graded_admission import host_cells

from collections import Counter
from hashlib import sha256
from typing import Any, NamedTuple
from rfx.model.host_assembly import commit_like, commit_to_device, single_committed_device
import warnings
import jax
import jax.numpy as jnp
import numpy as np
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import EPS_0, MU_0
from rfx.errors import RfxRefusal
from rfx.model.waveguide_waveform import waveguide_waveform_error
from rfx.model.waveguide_mode_solver import (
    _area_pair,
    _axis_mode,
    _component_areas,
    _galerkin_stiffness_mass_1d,
    _node_derivative,
    _node_stiffness_mass_1d,
    _orthonormalize_profile_arrays,
    _scale_h_to_unit_cross,
)


C0_LOCAL = 1.0 / np.sqrt(EPS_0 * MU_0)


class PortMedium(NamedTuple):
    """Realized homogeneous, isotropic, lossless section medium."""
    eps_r: float = 1.0
    mu_r: float = 1.0


def port_light_speed(cfg) -> float:
    """Speed in a port config (or its medium during compilation)."""
    medium = cfg.medium if hasattr(cfg, "medium") else cfg
    return C0_LOCAL / np.sqrt(medium.eps_r * medium.mu_r)


class WaveguidePort(NamedTuple):
    """Waveguide port definition.

    x_index : int
        Plane index along the port normal axis (legacy name kept for
        backwards compatibility).
    y_slice : (y_lo, y_hi) or None
        Legacy x-normal first transverse slice (y) when `normal_axis='x'`.
    z_slice : (z_lo, z_hi) or None
        Legacy x-normal second transverse slice (z) when `normal_axis='x'`.
    a : float
        Waveguide width in meters along the first local transverse axis.
    b : float
        Waveguide height in meters along the second local transverse axis.
    mode : (m, n)
        Mode indices. (1, 0) for TE10 dominant mode.
    mode_type : str
        "TE" or "TM". Default "TE".
    direction : str
        Propagation direction when the port is driven. ``"+x"`` for a left
        port launching into the guide, ``"-x"`` for a right port launching
        back toward the guide interior.
    x_position : float | None
        Physical location (metres) of the source plane along the port normal
        axis. If omitted, helpers fall back to `x_index * dx`.
    normal_axis : {"x","y","z"}
        Port-normal axis. Default `"x"` for the original straight-guide model.
    u_slice, v_slice : tuple[int, int] or None
        Generic transverse aperture slices used for non-x-normal ports.

        CELL spans, not node spans: these index the FIELD ARRAYS through
        :func:`_plane_indexer`, so ``hi - lo`` is the number of aperture cells
        the transverse mode operator is built on and ``sum(widths)`` over the
        slice must equal ``a`` (resp. ``b``). A node span — which is what
        ``rfx/api/_compile.py::_range_to_slice`` and
        ``rfx/runners/nonuniform.py::_range_to_slice_nu`` produce, both
        reporting the physical aperture as ``(hi - lo - 1) * d`` — has ONE
        ENTRY TOO MANY and must be converted at the call site (unconverted, it puts ``f_cutoff`` on
        a guide one cell wider than the
        walls make, 10 % low at ``dx = a/9`` and 2.7 % low at ``dx = a/36``).
    """
    x_index: int
    y_slice: tuple[int, int] | None
    z_slice: tuple[int, int] | None
    a: float
    b: float
    mode: tuple[int, int] = (1, 0)
    mode_type: str = "TE"
    direction: str = "+x"
    x_position: float | None = None
    normal_axis: str = "x"
    u_slice: tuple[int, int] | None = None
    v_slice: tuple[int, int] | None = None
    incident_table_tol: float | None = None


INCIDENT_TABLE_TOL = 1e-5


def admit_incident_table_tol(value) -> float | None:
    """The declared incident-table tolerance, a fraction of the H peak in (0, 1e-5]."""
    if value is None:
        return None
    if isinstance(value, (str, bytes, bool, np.bool_)):
        raise RfxRefusal("incident_table_tol must be a real scalar")
    try:
        tol = float(value)
    except (TypeError, ValueError, OverflowError):
        raise RfxRefusal(f"incident_table_tol must be a finite scalar, got {value!r}") from None
    if not np.isfinite(tol) or tol <= 0.0 or tol > INCIDENT_TABLE_TOL:
        raise ValueError(
            f"incident_table_tol must be in (0, {INCIDENT_TABLE_TOL:g}] of the H peak, got {value!r}; "
            f"{INCIDENT_TABLE_TOL:g} is the default stop rule and a declared tolerance only tightens it")
    return tol


class IncidentDC(NamedTuple):
    """Signed unit-pulse area in seconds, absolute L1 fraction and relative peak shift."""

    area_s: float
    fraction_l1: float
    peak_shift: float


class WaveguidePortConfig(NamedTuple):
    """Compiled waveguide port config for time-stepping.

    Incident magnetic samples are half a time step later and half a cell upstream of incident electric samples.
    """
    x_index: int
    ref_x: int
    probe_x: int
    y_lo: int
    y_hi: int
    z_lo: int
    z_hi: int
    normal_axis: str
    u_lo: int
    u_hi: int
    v_lo: int
    v_hi: int
    e_u_component: str
    e_v_component: str
    h_u_component: str
    h_v_component: str

    ey_profile: jnp.ndarray
    ez_profile: jnp.ndarray
    hy_profile: jnp.ndarray
    hz_profile: jnp.ndarray

    mode_type: str
    direction: str
    f_cutoff: float
    a: float
    b: float
    dx: float
    dt: float
    u_widths: jnp.ndarray
    v_widths: jnp.ndarray
    source_x_m: float
    reference_x_m: float
    probe_x_m: float
    dft_total_steps: int

    src_amp: float
    src_t0: float
    src_tau: float
    src_fcen: float
    waveform: str

    freqs: jnp.ndarray

    v_probe_t: jnp.ndarray
    v_ref_t: jnp.ndarray
    i_probe_t: jnp.ndarray
    i_ref_t: jnp.ndarray
    v_inc_t: jnp.ndarray
    n_steps_recorded: jnp.ndarray

    e_inc_table: jnp.ndarray
    h_inc_table: jnp.ndarray

    aperture_dA: jnp.ndarray = jnp.zeros((0, 0), dtype=jnp.float32)
    e_u_dA: jnp.ndarray = jnp.zeros((0, 0), dtype=jnp.float32)
    e_v_dA: jnp.ndarray = jnp.zeros((0, 0), dtype=jnp.float32)
    mode_indices: tuple[int, int] = (0, 0)
    mode_profile: str = "discrete"
    segment_planes: tuple[float, ...] = ()
    port_name: str = ""
    medium: PortMedium = PortMedium()
    probe_medium_matches: bool = True
    probe_medium_description: str = ""
    splits_probe_wave: bool = True
    h_weights: tuple[tuple[float, float], ...] = ()
    h_offsets: tuple[tuple[float, float], ...] = ()
    multimode: bool = False
    incident_table_tol: float | None = None
    incident_dc: IncidentDC | None = None
    cut_rows: str = ""
    normal_pitch: float | None = None
    section_change: Any = None
    table_pulse: tuple[float, ...] = ()


def propagation_pitch(cfg):
    """Older port records used one pitch for the aperture and the guide axis."""
    pitch = getattr(cfg, "normal_pitch", None)
    return cfg.dx if pitch is None else pitch


def _analytic_profiles(ey, ez, y_coords, z_coords, a, b, u_widths, v_widths, aperture_dA):
    """Evaluate ``ey(y, z)`` and ``ez(y, z)`` and normalize them to unit power.

    Without cell widths both are evaluated at the given coordinates. With them the coordinates are cell centres, and
    each component is evaluated on its own Yee points: Ey and Hz at (centre, lower node), Ez and Hy at
    (lower node, centre). H is the paired E with the sign for propagation along +x.
    """
    y, z = np.asarray(y_coords), np.asarray(z_coords)
    if u_widths is not None and v_widths is not None:
        areas = _component_areas(u_widths, v_widths, aperture_dA)
        ey = ey(y[:, None], (z - 0.5 * np.asarray(v_widths))[None, :])
        ez = ez((y - 0.5 * np.asarray(u_widths))[:, None], z[None, :])
    else:
        ey, ez = ey(y[:, None], z[None, :]), ez(y[:, None], z[None, :])
        dy = y[1] - y[0] if len(y) > 1 else a
        dz = z[1] - z[0] if len(z) > 1 else b
        areas = _area_pair(np.full(ey.shape, dy * dz) if aperture_dA is None else np.asarray(aperture_dA, np.float64))
    return _unit_power(ey, ez, areas)


def _unit_power(ey, ez, areas):
    """Scale E to unit ∫E² dA and pair it with the H that carries unit ∫(e×h)·n dA."""
    power = float(np.sum(ey**2 * areas[0] + ez**2 * areas[1]))
    if power > 0:
        ey, ez = ey / np.sqrt(power), ez / np.sqrt(power)
    return (ey, ez, *_scale_h_to_unit_cross(ey, ez, -ez, ey.copy(), areas))


def _te_mode_profiles(a: float, b: float, m: int, n: int,
                      y_coords: np.ndarray, z_coords: np.ndarray,
                      *,
                      u_widths: np.ndarray | None = None,
                      v_widths: np.ndarray | None = None,
                      aperture_dA: np.ndarray | None = None,
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute TE_mn E and H transverse mode profiles.

    Returns (ey, ez, hy, hz) each of shape (ny, nz), normalized so that
    integral(Ey² + Ez²) dA = 1.

    Derivation: TE_mn eigenfunction Hx = cos(mπy/a) cos(nπz/b).
    Transverse E from Maxwell (propagation along +x):
        Ey = -(nπ/b) cos(mπy/a) sin(nπz/b)
        Ez =  (mπ/a) sin(mπy/a) cos(nπz/b)

    The (mπ/a) and (nπ/b) derivative weights are essential for correct
    relative amplitudes in higher-order modes (e.g., TE11 with a != b).
    The positions are those of :func:`_analytic_profiles`.
    """
    ku, kv = m * np.pi / a, n * np.pi / b
    return _analytic_profiles(
        lambda y, z: -kv * np.cos(ku * y) * np.sin(kv * z), lambda y, z: ku * np.sin(ku * y) * np.cos(kv * z),
        y_coords, z_coords, a, b, u_widths, v_widths, aperture_dA)


def _tm_mode_profiles(a: float, b: float, m: int, n: int,
                      y_coords: np.ndarray, z_coords: np.ndarray,
                      *,
                      u_widths: np.ndarray | None = None,
                      v_widths: np.ndarray | None = None,
                      aperture_dA: np.ndarray | None = None,
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute TM_mn E and H transverse mode profiles.

    TM modes require both m >= 1 and n >= 1.
    Eigenfunction: Ex_z = sin(mπy/a) sin(nπz/b).
    Transverse E from grad_t:
        Ey = (mπ/a) cos(mπy/a) sin(nπz/b)
        Ez = (nπ/b) sin(mπy/a) cos(nπz/b)
    The positions are those of :func:`_analytic_profiles`.
    """
    if m < 1 or n < 1:
        raise ValueError(f"TM modes require m >= 1 and n >= 1, got ({m}, {n})")
    ku, kv = m * np.pi / a, n * np.pi / b
    return _analytic_profiles(
        lambda y, z: ku * np.cos(ku * y) * np.sin(kv * z), lambda y, z: kv * np.sin(ku * y) * np.cos(kv * z),
        y_coords, z_coords, a, b, u_widths, v_widths, aperture_dA)


def cutoff_frequency(a: float, b: float, m: int, n: int) -> float:
    """TE_mn or TM_mn cutoff frequency for rectangular waveguide."""
    kc = np.sqrt((m * np.pi / a) ** 2 + (n * np.pi / b) ** 2)
    return kc * C0_LOCAL / (2 * np.pi)


def _refuse_unheld_mode(mode_type, m, n, nu, nv):
    """Refuse a mode that nu x nv cells between walls cannot hold, for the discrete and the analytic profile alike.

    Order m needs m + 1 cells along u, and n likewise: with fewer, its transverse field is zero on every node inside.
    """
    if not (0 <= m < nu and 0 <= n < nv) or m + n == 0:
        raise RfxRefusal(
            f"Requested {mode_type}{m}{n} on {nu} x {nv} cells: the grid holds no such mode. A mode has at least one index "
            "above zero, and index m needs at least m + 1 cells along its side. Refine the mesh across the aperture or "
            "ask for a lower mode.")


def _product_mode(sides, order, shapes):
    """Unit-mass scalar mode and cutoff wavenumber of a rectangular aperture.

    The transverse operator is a sum of one operator per side, so mode (m, n) is the product of one eigenvector of
    each, on graded widths too, and needs no search among the modes of the aperture. ``sides`` holds (K, M) per side
    and ``order`` the eigenvector asked for on each.
    """
    (ku2, u), (kv2, v) = (_axis_mode(*side, rank, shape) for side, rank, shape in zip(sides, order, shapes))
    return np.outer(u, v), float(np.sqrt(ku2 + kv2))


def _zero_dropped_profiles(
    ey: np.ndarray,
    ez: np.ndarray,
    hy: np.ndarray,
    hz: np.ndarray,
    dA: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero E and H profile components on aperture cells with non-positive area."""
    dropped = dA <= 0.0
    return (
        np.where(dropped, 0.0, ey),
        np.where(dropped, 0.0, ez),
        np.where(dropped, 0.0, hy),
        np.where(dropped, 0.0, hz),
    )


def _discrete_te_mode_profiles(m: int, n: int,
                                u_widths: np.ndarray,
                                v_widths: np.ndarray,
                                *,
                                free: tuple[np.ndarray, np.ndarray] | None = None,
                                aperture_dA: np.ndarray | None = None,
                                _orthogonalize: bool = True,
                                ) -> tuple[np.ndarray, np.ndarray,
                                           np.ndarray, np.ndarray, float]:
    """Discrete Yee-grid TE_mn mode profile.

    Solves (∇_t² + kc²) Hx = 0 on the cell-centred transverse grid with
    Neumann BC (PEC walls, ∂Hx/∂n = 0). Transverse E is the difference of
    the discrete Hx across each node, which is where Yee holds that
    component: Ey at (centre, node), Ez at (node, centre). Hz shares the
    points of Ey and Hy those of Ez, so each H template is its paired E
    template with the sign of the mode. The mode is the one of order m along u
    and n along v (:func:`_product_mode`). Entry ``i`` of a node axis is node
    ``i``; the upper wall node, where the template is zero, is left out.

    ``free`` holds the free width of every cell where a conformal wall runs inside it. Faraday's law of a cut cell
    takes its free area, so the free widths are the mass of Hx; the distance between two Hx points stays whole.

    Returns `(ey, ez, hy, hz, kc_num)`, amplitude-normalized so that
    `∫(ey²+ez²) dA = 1` with the areas of `_component_areas`.
    The profiles use positive x-directed Poynting flux as the forward convention.
    """
    _refuse_unheld_mode("TE", m, n, len(u_widths), len(v_widths))
    hx, kc = _product_mode(
        [(_galerkin_stiffness_mass_1d(widths, bc="neumann")[0], open_widths)
         for widths, open_widths in zip((u_widths, v_widths), free or (u_widths, v_widths))], (m, n),
        [np.cos(order * np.pi * (np.cumsum(w) - 0.5 * w) / np.sum(w)) for order, w in ((m, u_widths), (n, v_widths))])

    ey = _node_derivative(hx, v_widths, axis=1)
    ez = -_node_derivative(hx, u_widths, axis=0)
    areas = _component_areas(u_widths, v_widths, aperture_dA)
    if aperture_dA is not None:
        ey, ez = np.where(areas[0] > 0.0, ey, 0.0), np.where(areas[1] > 0.0, ez, 0.0)
    ey, ez, hy, hz = _unit_power(ey, ez, areas)
    if aperture_dA is not None and _orthogonalize:
        previous: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if n == 0 and m > 1:
            lower_modes = [(k, 0) for k in range(1, m)]
        elif m == 0 and n > 1:
            lower_modes = [(0, k) for k in range(1, n)]
        else:
            lower_modes = []
        for lm, ln in lower_modes:
            ley, lez, lhy, lhz, _ = _discrete_te_mode_profiles(
                lm, ln, u_widths, v_widths, aperture_dA=aperture_dA, _orthogonalize=False,
            )
            if previous:
                ley, lez, lhy, lhz = _orthonormalize_profile_arrays(
                    ley, lez, lhy, lhz, areas, previous,
                )
                ley, lez, lhy, lhz = _zero_dropped_profiles(ley, lez, lhy, lhz, aperture_dA)
            previous.append((ley, lez, lhy, lhz))
        if previous:
            ey, ez, hy, hz = _orthonormalize_profile_arrays(
                ey, ez, hy, hz, areas, previous,
            )
            ey, ez, hy, hz = _zero_dropped_profiles(ey, ez, hy, hz, aperture_dA)
    return ey, ez, hy, hz, kc


def _discrete_tm_mode_profiles(m: int, n: int,
                                u_widths: np.ndarray,
                                v_widths: np.ndarray,
                                *,
                                free: tuple[np.ndarray, np.ndarray] | None = None,
                                aperture_dA: np.ndarray | None = None,
                                ) -> tuple[np.ndarray, np.ndarray,
                                           np.ndarray, np.ndarray, float]:
    """Discrete Yee-grid TM_mn mode profile.

    Solves (∇_t² + kc²) Ex = 0 on the nodes between the PEC walls, where
    Yee holds Ex. Transverse E is its difference along each cell edge:
    Ey at (centre, node), Ez at (node, centre), the points of the TE
    components too. TM requires m,n ≥ 1. With ``free``, as for TE, Ex falls to the wall over the free width of a cut cell.
    """
    if m < 1 or n < 1:
        raise ValueError(f"TM modes require m >= 1 and n >= 1, got ({m}, {n})")
    _refuse_unheld_mode("TM", m, n, len(u_widths), len(v_widths))
    free = free or (u_widths, v_widths)
    ex, kc = _product_mode(
        [(_node_stiffness_mass_1d(open_widths)[0], _node_stiffness_mass_1d(widths)[1])
         for widths, open_widths in zip((u_widths, v_widths), free)], (m - 1, n - 1),
        [np.sin(order * np.pi * np.cumsum(w)[:-1] / np.sum(w)) for order, w in ((m, u_widths), (n, v_widths))])

    ex = np.pad(ex, 1)
    ey = (np.diff(ex, axis=0) / np.asarray(free[0], dtype=np.float64)[:, None])[:, :-1]
    ez = (np.diff(ex, axis=1) / np.asarray(free[1], dtype=np.float64)[None, :])[:-1, :]
    areas = _component_areas(u_widths, v_widths, aperture_dA)
    if aperture_dA is not None:
        ey, ez = np.where(areas[0] > 0.0, ey, 0.0), np.where(areas[1] > 0.0, ez, 0.0)
    return (*_unit_power(ey, ez, areas), kc)


def _node_span_to_cell_span(span: tuple[int, int]) -> tuple[int, int]:
    """NODE-index span -> the CELL span it encloses.

    ``_range_to_slice`` / ``_range_to_slice_nu`` return NODE indices: they
    report the physical aperture as ``(hi - lo - 1) * d``, so the ``hi - lo``
    nodes bracket ``hi - lo - 1`` cells (cell k lies between node k and node
    k+1). ``WaveguidePort.u_slice`` / ``.v_slice`` are FIELD-ARRAY slices —
    ``hi - lo`` is the number of aperture cells the transverse mode operator
    is built on — so the span has to be narrowed by one before it gets there.

    Passing the node span straight through solved the port's Neumann/Dirichlet
    eigenproblem on a guide ONE CELL WIDER than the walls make, which put
    ``WaveguidePortConfig.f_cutoff`` — and with it every ``_compute_beta``
    reference-plane rotation and every ``_compute_mode_impedance`` Z_TE — on
    the wrong guide: 5.877 instead of 6.524 GHz on WR-90 at
    dx = a/9, 6.378 instead of 6.555 GHz at dx = a/36. Corrected, the port's
    cutoff is the discrete TE10 cutoff of the N-cell guide,
    ``(2/dx)·sin(π/(2N))·c/2π``, which is what the guide propagates with.

    The invariant it restores, and the cheapest check that it holds:
    ``sum(u_widths) == a`` (``_range_to_slice``'s own reported span).
    """
    lo, hi = int(span[0]), int(span[1])
    if hi - lo < 2:
        raise ValueError(
            f"transverse aperture node span {span!r} encloses no guide cell")
    return (lo, hi - 1)


def init_waveguide_port(
    port: WaveguidePort,
    dx,
    freqs: jnp.ndarray,
    f0: float = 5e9,
    bandwidth: float = 0.5,
    amplitude: float = 1.0,
    probe_offset: int = 10,
    ref_offset: int = 3,
    dft_total_steps: int = 0,
    dt: float = 0.0,
    waveform: str = "modulated_gaussian",
    mode_profile: str = "discrete",
    grid=None,
    field_dtype=jnp.float32,
    medium: PortMedium = PortMedium(),
) -> WaveguidePortConfig:
    """Initialize a waveguide port with precomputed mode profiles.

    Parameters
    ----------
    dx : float or grid
        Either a scalar Yee cell size (uniform grid path) or a Grid-like
        object exposing per-axis cell-width arrays. NonUniformGrid is
        supported via duck-typing on ``dx_arr``/``dy_arr``/``dz``.
    probe_offset : int
        Cells downstream from source for measurement probe.
    ref_offset : int
        Cells downstream from source for reference probe.
    grid : Grid or None
        Validate the aperture against a uniform Grid's declared electric,
        magnetic and periodic boundaries.

    Each template lies on the Yee points of its component: E_u and H_v between the nodes along u and on them along
    v, E_v and H_u the other way round. ``e_u_dA`` and ``e_v_dA`` of the config are the areas of the two pairs.

    For y-normal ports the transverse order ``(x, z)`` is left-handed about +y, so the magnetic templates are negated to keep the measured power flowing along +y.
    """
    from rfx.grid import Grid

    aperture_grid = dx if isinstance(dx, Grid) else grid
    grid_obj = None
    if isinstance(dx, Grid):
        dx = float(dx.dx)
    elif hasattr(dx, "dx_arr") and hasattr(dx, "dz"):
        grid_obj = dx
        dx = float(grid_obj.dx)
    m, n = port.mode
    normal_axis = port.normal_axis
    if normal_axis not in ("x", "y", "z"):
        raise ValueError(f"normal_axis must be 'x', 'y', or 'z', got {normal_axis!r}")
    if port.direction not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise ValueError(f"direction must be one of '+x', '-x', '+y', '-y', '+z', '-z', got {port.direction!r}")
    if port.direction[1] != normal_axis:
        raise ValueError(
            f"direction {port.direction!r} is inconsistent with normal_axis {normal_axis!r}"
        )

    if port.u_slice is not None and port.v_slice is not None:
        u_lo, u_hi = port.u_slice
        v_lo, v_hi = port.v_slice
    elif normal_axis == "x":
        if port.y_slice is None or port.z_slice is None:
            raise ValueError("x-normal legacy ports require y_slice and z_slice")
        u_lo, u_hi = port.y_slice
        v_lo, v_hi = port.z_slice
    else:
        raise ValueError(
            "non-x-normal ports require u_slice and v_slice explicit transverse aperture slices"
        )

    if isinstance(aperture_grid, Grid):
        from rfx._internal._uniform_specs import resolve_periodic
        from rfx.boundaries.pec import resolve_wall_faces
        from rfx.model.waveguide_aperture import validate_waveguide_aperture

        periodic = resolve_periodic(
            aperture_grid, tuple(axis in aperture_grid.periodic_axes for axis in "xyz"),
        )
        faces, _ = resolve_wall_faces(aperture_grid, periodic, None)
        try:
            validate_waveguide_aperture(
                normal_axis, (u_lo, u_hi), (v_lo, v_hi), aperture_grid.shape,
                faces, name=port.direction,
            )
        except ValueError as error:
            raise ValueError(
                f"{error} These walls are the Grid's declared faces; overrides by a run "
                "or extractor (an axis made periodic, a PMC face, or an axis withheld "
                "by pec_axes) must be declared on the Grid."
            ) from error

    nu_port = u_hi - u_lo
    nv_port = v_hi - v_lo

    if grid_obj is not None:
        dx_arr_np = host_cells(grid_obj, "x", store=True)
        dy_arr_np = host_cells(grid_obj, "y", store=True)
        dz_arr_np = host_cells(grid_obj, "z", store=True)
        if normal_axis == "x":
            u_widths_np = dy_arr_np[u_lo:u_hi]
            v_widths_np = dz_arr_np[v_lo:v_hi]
        elif normal_axis == "y":
            u_widths_np = dx_arr_np[u_lo:u_hi]
            v_widths_np = dz_arr_np[v_lo:v_hi]
        else:
            u_widths_np = dx_arr_np[u_lo:u_hi]
            v_widths_np = dy_arr_np[u_lo:u_hi] if False else dy_arr_np[v_lo:v_hi]
    else:
        u_widths_np = np.full(nu_port, float(dx))
        v_widths_np = np.full(nv_port, float(dx))

    if not isinstance(aperture_grid, Grid):
        transverse_axes = [axis for axis in "xyz" if axis != normal_axis]
        oversized_axes = [
            axis for axis, widths, declared_size in zip(
                transverse_axes, (u_widths_np, v_widths_np), (port.a, port.b),
            )
            if len(widths) and np.sum(widths) - declared_size > 0.5 * widths[-1]
        ]
        if oversized_axes:
            from rfx.preflight._common import PreflightWarning

            warnings.warn(PreflightWarning(
                "The aperture reaches past the declared guide size on "
                f"{', '.join(oversized_axes)}; the walls are not checked on this path "
                "(a configuration built from a scalar dx or a graded grid); "
                "build with a uniform Grid to have them checked, or use the "
                "cell span `(lo, hi - 1)`.",
                code="waveguide_aperture_size_unchecked", source="init_waveguide_port",
            ), stacklevel=2)

    u_coords = np.cumsum(u_widths_np) - 0.5 * u_widths_np
    v_coords = np.cumsum(v_widths_np) - 0.5 * v_widths_np

    aperture_dA_np = u_widths_np[:, None] * v_widths_np[None, :]

    if mode_profile not in ("analytic", "discrete"):
        raise ValueError(
            "mode_profile must be 'analytic' or 'discrete', "
            f"got {mode_profile!r}"
        )
    areas_np = _component_areas(u_widths_np, v_widths_np)
    if mode_profile == "discrete":
        if port.mode_type == "TE":
            ey, ez, hy, hz, kc_num = _discrete_te_mode_profiles(
                m, n, u_widths_np, v_widths_np,
                aperture_dA=aperture_dA_np,
            )
        else:
            ey, ez, hy, hz, kc_num = _discrete_tm_mode_profiles(
                m, n, u_widths_np, v_widths_np,
                aperture_dA=aperture_dA_np,
            )
        f_c = kc_num * port_light_speed(medium) / (2.0 * np.pi)
    else:
        _refuse_unheld_mode(port.mode_type, m, n, nu_port, nv_port)
        if port.mode_type == "TE":
            ey, ez, hy, hz = _te_mode_profiles(
                port.a, port.b, m, n, u_coords, v_coords,
                u_widths=u_widths_np, v_widths=v_widths_np,
                aperture_dA=aperture_dA_np,
            )
        else:
            ey, ez, hy, hz = _tm_mode_profiles(
                port.a, port.b, m, n, u_coords, v_coords,
                u_widths=u_widths_np, v_widths=v_widths_np,
                aperture_dA=aperture_dA_np,
            )
        f_c = cutoff_frequency(port.a, port.b, m, n) / np.sqrt(medium.eps_r * medium.mu_r)

    if waveform != "modulated_gaussian":
        raise ValueError(
            waveguide_waveform_error(waveform)
        )
    if waveform == "modulated_gaussian":
        fwidth = f0 * bandwidth
        width = 1.0 / fwidth
        tau = np.sqrt(2.0) * width
        t0 = 5.0 * width
    else:
        tau = 1.0 / (f0 * bandwidth * np.pi)
        t0 = 3.0 * tau

    step_sign = 1 if port.direction.startswith("+") else -1
    ref_x = port.x_index + step_sign * ref_offset
    probe_x = port.x_index + step_sign * probe_offset
    source_x_m = float(port.x_position) if port.x_position is not None else float(port.x_index * dx)
    normal_pitch = float(dx)
    if grid_obj is not None:
        d_axis = host_cells(grid_obj, normal_axis, store=True)
        widths = host_cells(grid_obj, normal_axis) if hasattr(grid_obj, "cells") else d_axis
        normal_pitch = float(widths[port.x_index])

        def _cum_offset(from_idx: int, to_idx: int) -> float:
            if to_idx == from_idx:
                return 0.0
            lo = min(from_idx, to_idx)
            hi = max(from_idx, to_idx)
            return float(np.sum(d_axis[lo:hi])) * (1.0 if to_idx > from_idx else -1.0)

        reference_x_m = source_x_m + _cum_offset(port.x_index, ref_x)
        probe_x_m = source_x_m + _cum_offset(port.x_index, probe_x)
    else:
        reference_x_m = source_x_m + step_sign * ref_offset * dx
        probe_x_m = source_x_m + step_sign * probe_offset * dx

    if normal_axis == "x":
        e_u_component, e_v_component = "ey", "ez"
        h_u_component, h_v_component = "hy", "hz"
        y_lo, y_hi = u_lo, u_hi
        z_lo, z_hi = v_lo, v_hi
    elif normal_axis == "y":
        ey = ey.copy()
        ez = ez.copy()
        hy = -hy
        hz = -hz
        e_u_component, e_v_component = "ex", "ez"
        h_u_component, h_v_component = "hx", "hz"
        y_lo, y_hi = 0, 0
        z_lo, z_hi = 0, 0
    else:
        e_u_component, e_v_component = "ex", "ey"
        h_u_component, h_v_component = "hx", "hy"
        y_lo, y_hi = 0, 0
        z_lo, z_hi = 0, 0

    n_t = max(int(dft_total_steps), 1)
    real_dtype = jnp.zeros((), dtype=freqs.dtype).dtype if hasattr(freqs, 'dtype') else jnp.float32
    zeros_t = jnp.zeros((n_t,), dtype=real_dtype)

    tol = admit_incident_table_tol(port.incident_table_tol)
    e_inc_table, h_inc_table, incident_dc = _incident_source(
        f_c=f_c, medium=medium, dt=dt, dx=normal_pitch, dft_total_steps=dft_total_steps,
        t0=t0, tau=tau, f0=f0, waveform=waveform, mode_profile=mode_profile,
        mode_type=port.mode_type, field_dtype=field_dtype,
        tol=tol)

    return commit_to_device(WaveguidePortConfig(
        x_index=port.x_index,
        ref_x=ref_x,
        probe_x=probe_x,
        y_lo=y_lo, y_hi=y_hi,
        z_lo=z_lo, z_hi=z_hi,
        normal_axis=normal_axis,
        u_lo=u_lo,
        u_hi=u_hi,
        v_lo=v_lo,
        v_hi=v_hi,
        e_u_component=e_u_component,
        e_v_component=e_v_component,
        h_u_component=h_u_component,
        h_v_component=h_v_component,
        ey_profile=jnp.array(ey, dtype=field_dtype),
        ez_profile=jnp.array(ez, dtype=field_dtype),
        hy_profile=jnp.array(hy, dtype=field_dtype),
        hz_profile=jnp.array(hz, dtype=field_dtype),
        mode_type=port.mode_type,
        direction=port.direction,
        f_cutoff=float(f_c),
        a=port.a, b=port.b,
        dx=float(dx),
        normal_pitch=normal_pitch,
        dt=float(dt),
        u_widths=jnp.asarray(u_widths_np, dtype=field_dtype),
        v_widths=jnp.asarray(v_widths_np, dtype=field_dtype),
        source_x_m=float(source_x_m),
        reference_x_m=float(reference_x_m),
        probe_x_m=float(probe_x_m),
        dft_total_steps=int(dft_total_steps),
        src_amp=float(amplitude),
        src_t0=float(t0),
        src_tau=float(tau),
        src_fcen=float(f0),
        waveform=str(waveform),
        freqs=freqs,
        v_probe_t=zeros_t,
        v_ref_t=zeros_t,
        i_probe_t=zeros_t,
        i_ref_t=zeros_t,
        v_inc_t=zeros_t,
        n_steps_recorded=jnp.zeros((), dtype=jnp.int32),
        e_inc_table=e_inc_table,
        h_inc_table=h_inc_table,
        aperture_dA=jnp.asarray(aperture_dA_np, dtype=field_dtype),
        e_u_dA=jnp.asarray(areas_np[0], dtype=field_dtype),
        e_v_dA=jnp.asarray(areas_np[1], dtype=field_dtype),
        mode_indices=(int(m), int(n)),
        mode_profile=str(mode_profile),
        medium=medium,
        incident_table_tol=tol, incident_dc=incident_dc,
    ), single_committed_device(freqs))


def _corrected_pulse(dt, t0, tau, f0, *, tol):
    """Cancel the area on the complete sampled support, independently of FFT length."""
    if not np.isfinite(dt) or dt <= 0:
        raise RfxRefusal("incident_table_tol requires a positive finite dt")
    if 2 * t0 / dt >= 2**23:
        raise RfxRefusal("incident_table_tol requires the pulse to fit in the causal half at L=2^24")
    tt = np.arange(int(2 * t0 / dt) + 2, dtype=np.float64) * float(dt) - t0
    tt = tt[np.abs(tt) <= t0]
    envelope = np.exp(-(tt / tau) ** 2)
    raw = np.cos(2.0 * np.pi * f0 * tt) * envelope
    area = raw.sum()
    if not envelope.sum() > 0 or not np.abs(raw).sum() > 0:
        raise RfxRefusal("incident_table_tol requires a nonzero sampled pulse")
    corrected = raw - (area / envelope.sum()) * envelope
    shift = np.max(np.abs(corrected - raw)) / np.max(np.abs(raw))
    if not np.any(corrected) or not shift <= np.exp(-12.5):
        raise RfxRefusal(
            f"incident_table_tol={tol:g}, f0={f0:g} Hz, bandwidth={np.sqrt(2.0) / (tau * f0):g}: "
            f"DC removal would give max|ΔE|/max|E|={shift:.8g}, above the exp(-12.5) cut level. "
            "Narrow the bandwidth or omit incident_table_tol to keep the original pulse.")
    return corrected, IncidentDC(float(dt * area), float(abs(area) / np.abs(raw).sum()), float(shift))


def _incident_table_build(*, length, f_c, medium, dt, dx, t0, tau,
                          f0, waveform, mode_profile, mode_type, pulse=None):
    """One periodic host build, including its negative-time (discarded) half.

    The phase convention is ``exp(j(omega*t - beta*x))`` with magnetic samples half a cell upstream and half a time step later.
    """
    if pulse is not None:
        e_spec = np.fft.rfft(pulse, n=length)
    else:
        tt = np.arange(length, dtype=np.float64) * float(dt) - t0
        arg = tt / tau
        if waveform == "modulated_gaussian":
            e_raw = np.cos(2.0 * np.pi * f0 * tt) * np.exp(-arg ** 2)
            e_raw = np.where(np.abs(tt) > t0, 0.0, e_raw)
        else:
            e_raw = -2.0 * arg * np.exp(-arg ** 2)
        e_spec = np.fft.rfft(e_raw)
    freqs = np.fft.rfftfreq(length, d=float(dt))
    if waveform != "modulated_gaussian":
        ratio = np.clip((freqs - f_c) / (0.2 * f_c), 0.0, 1.0)
        e_spec *= 0.5 * (1.0 - np.cos(np.pi * ratio))
    kw = dict(dt=dt if mode_profile == "discrete" else 0.0, dx=dx, _table=True)
    dispersion = guided_dispersion(freqs, f_c, medium=medium, **kw)
    beta = dispersion.beta
    impedance = _compute_mode_impedance(freqs, f_c, mode_type, medium=medium, dispersion=dispersion, **kw)
    if np.any(impedance == 0):
        raise ValueError(
            f"waveguide incident table: a bin of the length-{length} build falls exactly on the "
            f"{mode_type} cutoff (f0={f0}, f_c={f_c}), where the admittance is infinite; "
            "move f0 so the source spectrum at f_c is below about 1e-3 of its peak")
    phase = np.exp(0.5j * beta * float(dx) + 1j * np.pi * freqs * float(dt))
    h_spec = e_spec / impedance * phase
    h_spec[0] = 0.0
    return np.fft.irfft(e_spec, length), np.fft.irfft(h_spec, length)


def _incident_tables(**kwargs):
    e, h, _ = _incident_source(**kwargs)
    return e, h


def _incident_source(*, f_c, medium, dt, dx, dft_total_steps, t0, tau,
                     f0, waveform, mode_profile, mode_type, field_dtype,
                     tol=None):
    """Build a causal pulse independently of the requested recorder length."""
    n = int(dft_total_steps)
    if tol is not None and (not np.isfinite(dt) or dt <= 0):
        raise RfxRefusal("incident_table_tol requires a positive finite dt")
    if n <= 1 or dt <= 0.0:
        return (jnp.zeros((1,), dtype=field_dtype),
                jnp.zeros((1,), dtype=field_dtype), None)
    e, h, dc = _converged_incident_tables(
        f_c=f_c, medium=medium, dt=dt, dx=dx, t0=t0, tau=tau,
        f0=f0, waveform=waveform, mode_profile=mode_profile, mode_type=mode_type,
        tol=tol)

    def table(values):
        result = np.zeros(n, dtype=np.float64)
        count = min(n, len(values))
        result[:count] = values[:count]
        return jnp.asarray(result, dtype=field_dtype)
    return table(e), table(h), dc


def _is_rebuilt_table(applied, uncut):
    """The stored table is the rebuilt one, rounded, whichever machine built it.

    Another SIMD path moves the float64 build by a unit in its last place at the
    peak, so the stored value may be the rounding of anything within 1e-12 of it.
    """
    count = min(len(applied), len(uncut))
    stored, rebuilt = applied[:count].astype(np.float64), np.asarray(uncut[:count], dtype=np.float64)
    allowed = .5 * np.spacing(np.abs(applied[:count])).astype(np.float64) + 1e-12 * np.max(np.abs(uncut))
    return bool(np.all(np.abs(stored - rebuilt) <= allowed) and not np.any(applied[count:]))


def incident_tables_uncut(cfg):
    """Host E/H samples through the converged build's causal half, or no tables.

    A traced section medium leaves the declared drive as it is. Other traced
    configurations and the size-1 legacy sentinel are left untouched.
    The rebuild must reproduce the tables the port applies: a config whose
    timing fields were changed without rebuilding its tables (rfx/sparams/
    waveguide.py copies port 0's t0 and tau to every port) raises ValueError,
    so the record check reads "cannot judge" rather than a drive never applied.
    """
    import jax
    from rfx.core.jax_utils import is_tracer

    from rfx.model.waveguide_medium import declared_drive
    cfg = declared_drive(cfg)
    values = cfg._asdict() if hasattr(cfg, '_asdict') else vars(cfg)
    if any(is_tracer(x) for x in jax.tree_util.tree_leaves(values)):
        return ()
    if (getattr(cfg, 'e_inc_table', np.zeros(1)).size <= 1
            or getattr(cfg, 'h_inc_table', np.zeros(1)).size <= 1 or not cfg.src_amp):
        return ()
    e, h, _ = _converged_incident_tables(
        f_c=cfg.f_cutoff, medium=cfg.medium, dt=cfg.dt, dx=propagation_pitch(cfg),
        t0=cfg.src_t0, tau=cfg.src_tau, f0=cfg.src_fcen,
        waveform=cfg.waveform, mode_profile=cfg.mode_profile, mode_type=cfg.mode_type,
        tol=getattr(cfg, "incident_table_tol", None))
    tables = e, h
    for name, uncut in zip(("e_inc_table", "h_inc_table"), tables):
        applied = np.asarray(getattr(cfg, name))
        if not _is_rebuilt_table(applied, uncut):
            raise ValueError(f"waveguide port {getattr(cfg, 'port_name', '')!r}: its {name} is not the table its "
                             "configuration rebuilds, so its known drive beyond the record cannot be judged")
    return tables


def _converged_incident_tables(*, f_c, medium, dt, dx, t0, tau,
                               f0, waveform, mode_profile, mode_type,
                               tol=None):
    """The shared float64 build and stop rule, independent of record length."""
    pulse, dc = (None, None) if tol is None else _corrected_pulse(dt, t0, tau, f0, tol=tol)
    threshold = INCIDENT_TABLE_TOL if tol is None else tol
    previous = None
    for exponent in range(14, 25):
        length = 1 << exponent
        if pulse is not None and len(pulse) > length // 2:
            continue
        e, h = _incident_table_build(
            length=length, f_c=f_c, medium=medium, dt=dt, dx=dx,
            t0=t0, tau=tau, f0=f0, waveform=waveform,
            mode_profile=mode_profile, mode_type=mode_type, pulse=pulse)
        keep = length // 2
        peak = np.max(np.abs(h))
        if tol is not None and (not np.isfinite(peak) or peak == 0):
            raise RfxRefusal(f"incident_table_tol={tol:g} requires a finite nonzero H peak")
        tail = np.max(np.abs(h[keep - keep // 16:keep]))
        change = (0.0 if previous is None else
                  np.max(np.abs(h[:len(previous)] - previous)))
        discarded = np.max(np.abs(h[keep:]))
        failed = [(name, value) for name, value, scale in (
            ("tail", tail, 1), ("change", change, 1), ("discarded", discarded, 2)
        ) if not value <= scale * threshold * peak]
        if not failed:
            return e[:keep].copy(), h[:keep].copy(), dc
        previous = h[:keep].copy()
    bandwidth = np.sqrt(2.0) / (tau * f0)
    if tol is not None:
        ratios = ", ".join(f"{name}={value / peak:.8g}" for name, value in failed)
        cut = ""
        if pulse is not None and any(name == "discarded" for name, _ in failed):
            step = abs(pulse[0]) / np.max(np.abs(pulse))
            cut = (f"The first E sample is {step:.8g} of peak E in magnitude. "
                   "The carrier phase at this cut can limit the discarded H accuracy. ")
        raise RfxRefusal(
            f"waveguide incident table did not converge by L=2^24: f0={f0}, bandwidth={bandwidth}, "
            f"f_c={f_c}, incident_table_tol={tol:g}. Failed checks relative to peak H: {ratios}. "
            f"{cut}Adjust the bandwidth or relax the declared tolerance.")
    raise ValueError(
        "waveguide incident table did not converge by L=2^24: "
        f"f0={f0}, bandwidth={bandwidth}, f_c={f_c}. The source spectrum reaches the "
        f"{mode_type} cutoff, where the forward wave's H decays too slowly to tabulate (a TM "
        "admittance diverges at cutoff; a TE one at DC); raise f0 or narrow the bandwidth so "
        "the source spectrum at f_c is below about 1e-3 of its peak")


def with_port_medium(cfg, medium):
    """Resolve the cutoff and source tables without rebuilding geometric profiles."""
    if cfg.medium == medium:
        return cfg
    return _with_cutoff(cfg, cfg.f_cutoff * port_light_speed(medium) / port_light_speed(cfg), medium)


def _with_cutoff(cfg, f_c, medium):
    e, h, dc = _incident_source(
        f_c=f_c, medium=medium, dt=cfg.dt, dx=propagation_pitch(cfg),
        dft_total_steps=cfg.dft_total_steps, t0=cfg.src_t0, tau=cfg.src_tau,
        f0=cfg.src_fcen, waveform=cfg.waveform, mode_profile=cfg.mode_profile,
        mode_type=cfg.mode_type, field_dtype=cfg.e_inc_table.dtype,
        tol=cfg.incident_table_tol)
    return commit_to_device(
        cfg._replace(medium=medium, f_cutoff=float(f_c), e_inc_table=e, h_inc_table=h,
                     incident_dc=dc),
        single_committed_device(cfg))


_OTHER_WALLS = ("This waveguide port was fitted to the conformal walls of another run (it came back in that run's result). "
                "Build the port again for these walls.")


def _edge_shares(cfg, conformal_weights):
    """The free share of the aperture's E edges along u and along v."""
    plane = [slice(cfg.u_lo, cfg.u_hi), slice(cfg.v_lo, cfg.v_hi)]
    plane.insert("xyz".index(cfg.normal_axis), cfg.x_index)
    return tuple(np.asarray(conformal_weights["xyz".index(c[1])])[tuple(plane)].astype(np.float64) + 0.0
                 for c in (cfg.e_u_component, cfg.e_v_component))


def _open_shares(share_u, share_v):
    """The shares with 1 for an edge inside metal, and the free share of each cell row along u and along v."""
    return tuple(np.where(s > 0, s, 1.0) for s in (share_u, share_v, share_u.max(axis=1), share_v.max(axis=0)))


def free_shares(cfg, conformal_weights):
    """Of the aperture's E edges and of its cell rows; ones without conformal walls."""
    if conformal_weights is None:
        return 1., 1., np.ones(len(cfg.u_widths)), np.ones(len(cfg.v_widths))
    return _open_shares(*_edge_shares(cfg, conformal_weights))


def on_cut_rows(cfg, conformal_weights):
    """The profiles of an aperture whose conformal walls run inside its outer cells.

    ``conformal_weights`` is the free share of every E edge. The E array of a cut edge holds the field times its
    share, so ``E . e_mode`` over whole cells is already the integral over the free part. H is held as it is: its
    profile takes the share of the edge it drives and is paired with. A discrete mode and its cutoff are solved again
    with the free widths; an analytic one keeps its shape. Both profiles then carry unit power over the free part.
    A port that has been through here keeps its profiles, and is refused beside other walls.
    """
    if conformal_weights is None:
        if cfg.cut_rows:
            raise RfxRefusal(_OTHER_WALLS)
        return cfg
    share_u, share_v = _edge_shares(cfg, conformal_weights)
    walls = sha256(share_u.tobytes() + share_v.tobytes()).hexdigest()
    if cfg.cut_rows:
        if cfg.cut_rows != walls:
            raise RfxRefusal(_OTHER_WALLS)
        return cfg
    share_u, share_v, open_u, open_v = _open_shares(share_u, share_v)
    if np.all(share_u == 1) and np.all(share_v == 1):
        return cfg
    area_u, area_v = (np.asarray(area, dtype=np.float64) for area in component_areas(cfg))
    profiles = [np.asarray(p, dtype=np.float64) for p in (cfg.ey_profile, cfg.ez_profile, cfg.hy_profile, cfg.hz_profile)]
    f_c = cfg.f_cutoff
    if cfg.mode_profile == "discrete":
        cells = [np.asarray(widths, dtype=np.float64) for widths in (cfg.u_widths, cfg.v_widths)]
        build = _discrete_te_mode_profiles if cfg.mode_type == "TE" else _discrete_tm_mode_profiles
        *profiles, kc = build(*cfg.mode_indices, *cells, free=(cells[0] * open_u, cells[1] * open_v))
        if cfg.normal_axis == "y":
            profiles[2:] = -profiles[2], -profiles[3]
        f_c = kc * port_light_speed(cfg) / (2.0 * np.pi)
    ey, ez, hy, hz = profiles
    scale = 1 / np.sqrt(np.sum(ey ** 2 * share_u * area_u + ez ** 2 * share_v * area_v))
    hy, hz = hy * share_v, hz * share_u
    h_scale = 1 / (scale * abs(np.sum(ey * hz * area_u - ez * hy * area_v)))
    placed = lambda profile, like: jnp.asarray(profile, dtype=like.dtype)
    cfg = cfg._replace(ey_profile=placed(ey * scale, cfg.ey_profile), ez_profile=placed(ez * scale, cfg.ez_profile),
                       hy_profile=placed(hy * h_scale, cfg.hy_profile), hz_profile=placed(hz * h_scale, cfg.hz_profile),
                       cut_rows=walls)
    return cfg if f_c == cfg.f_cutoff else _with_cutoff(cfg, f_c, cfg.medium)


def ports_on_cut_rows(ports, conformal_weights):
    """:func:`on_cut_rows` for every port. The modes of one port, in a list of their own or among the other ports, are
    made orthogonal over the free part of its aperture again.
    """
    if any(isinstance(p, list) for p in ports):
        return [ports_on_cut_rows(p, conformal_weights) if isinstance(p, list)
                else ports_on_cut_rows([p], conformal_weights)[0] for p in ports]
    apertures: dict = {}
    seen: Counter = Counter()
    for number, cfg in enumerate(ports):
        key = (cfg.normal_axis, cfg.x_index, cfg.u_lo, cfg.u_hi, cfg.v_lo, cfg.v_hi, cfg.direction)
        mode = (*key, cfg.mode_type, tuple(cfg.mode_indices))
        apertures.setdefault((*key, seen[mode]), []).append(number)
        seen[mode] += 1
    out = list(ports)
    with jax.ensure_compile_time_eval():
        for numbers in apertures.values():
            after = [on_cut_rows(ports[n], conformal_weights) for n in numbers]
            if any(cfg is not ports[n] for cfg, n in zip(after, numbers)) or _modes_cross(after):
                for n, cfg in zip(numbers, _gram_schmidt_modes(after)):
                    out[n] = cfg
    return out


def _aperture_dA(cfg: WaveguidePortConfig) -> jnp.ndarray:
    """Per-cell area element (nu, nv) on the port aperture.

    Returns the precomputed `cfg.aperture_dA` when populated by
    `init_waveguide_port`. Falls back to the legacy `u_widths × v_widths`
    product when called on a cfg built without the precomputed area
    (low-level test fixtures predating this field).
    """
    if cfg.aperture_dA.shape[0] > 0 and cfg.aperture_dA.shape[1] > 0:
        return cfg.aperture_dA
    return cfg.u_widths[:, None] * cfg.v_widths[None, :]


def component_areas(cfg: WaveguidePortConfig) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Areas of the pairs ``(E_u, H_v)`` and ``(E_v, H_u)`` on the port aperture.

    A config built without them reads both pairs with the area of the cell.
    """
    if cfg.e_u_dA.size and cfg.e_v_dA.size:
        return cfg.e_u_dA, cfg.e_v_dA
    area = _aperture_dA(cfg)
    return area, area


def stepped_frequency(freqs, dt, *, xp=jnp):
    """The frequency the time step realizes, sin(pi f dt)/(pi dt)."""
    return xp.sin(xp.pi * freqs * dt) / (xp.pi * dt) if dt > 0.0 else freqs


def at_temporal_limit(freqs, dt):
    return freqs * dt >= .5


def _band_edges(f_cutoff, speed, dt, dx, dtype):
    """Physical and guarded cutoff, mesh limit in Hz and spare bandwidth at Nyquist.

    The squared sine at the mesh limit is linear in the squared mesh, so the spare bandwidth, never negative, carries
    the mesh's whole derivative, also below Nyquist where its value is zero. The limit in Hz keeps only the derivative of
    the time step it is divided by: its arcsine has no slope at one.
    """
    xp = jnp if any(map(is_tracer, (f_cutoff, speed, dx))) else np
    fc = xp.asarray(f_cutoff, xp.float64)
    guarded = fc * (1 + 8 * float(np.finfo(dtype).eps))
    if dt <= 0.:
        return fc, guarded, xp.inf, 0.
    scale = np.pi * dt

    def frequency(sine, outside):
        inside = sine < 1.
        return xp.where(inside, xp.arcsin(xp.where(inside, sine, 0.)) / scale, outside)

    cutoff = frequency(scale * fc, .5 / dt)
    first = frequency(scale * guarded, xp.inf)
    if dx <= 0.:
        return cutoff, first, xp.inf, 0.
    ratio = xp.asarray(speed, xp.float64) * dt / dx
    mesh = xp.hypot(ratio, scale * fc)
    square = (scale * fc)**2 + ratio**2
    held, stop = (jax.lax.stop_gradient((square, mesh)) if xp is jnp else (square, mesh))
    spare = held - 1.
    return cutoff, first, frequency(stop, xp.inf), xp.where(spare > 0., spare, 0.) + (square - held)


def _guide_band(freqs, f_cutoff, speed, dt, dx, dtype, xp):
    """Compare read frequencies and form both sine arguments before rounding offsets to read precision."""
    bins = xp.asarray(freqs, dtype)
    with jax.enable_x64():
        cutoff, first, stop, excess = _band_edges(f_cutoff, speed, dt, dx, dtype)
        f = bins.astype(xp.float64)
        limit = f >= stop
        if dt > 0.:
            limit = limit | at_temporal_limit(f, dt)
            stop = xp.where(stop < .5 / dt, stop, .5 / dt)
        travels = (f > 0.) & (f > first) & ~limit

        def offsets(edge):
            total = f + edge
            if dt > 0.:
                rest = (.5 / dt - f) + (.5 / dt - edge)
                total = xp.where(total < rest, total, rest)
            return (f - edge).astype(dtype), total.astype(dtype)

        return travels, limit, offsets(cutoff), offsets(stop), xp.asarray(excess, dtype)


def _squared_difference(offsets, dt):
    """sin²(a) − sin²(b) = sin(a − b) sin(a + b), reducing the sum about π/2."""
    delta, total = offsets
    if dt <= 0.:
        return delta * total
    turn = np.pi * dt
    return jnp.sin(turn * delta) * jnp.sin(turn * total)


def _read_phase(q2, remaining, excess, travels, limit, speed, dt, dx):
    """Invert the smaller of the half-cell sine and cosine to resolve both ends of the band."""
    sine = .5 * dx * jnp.sqrt(jnp.where(travels, q2, 1.))
    high = travels & (sine > np.sqrt(.5))
    margin = excess - _squared_difference(remaining, dt)
    cosine = jnp.sqrt(jnp.where(high, margin / (speed * dt / dx)**2, 1.))
    angle = jnp.where(high, jnp.arccos(jnp.where(high, cosine, 0.)),
                      jnp.arcsin(jnp.where(travels & ~high, sine, 0.)))
    beta = (2. / dx) * jnp.where(limit, .5 * np.pi, angle)
    return beta, jnp.where(high, cosine, jnp.cos(beta * (.5 * dx)))


class _GuidedDispersion(NamedTuple):
    """Evaluate d omega / d beta only for readers that need a transit time."""
    travels: jnp.ndarray
    at_mesh_limit: jnp.ndarray
    beta: jnp.ndarray
    omega: jnp.ndarray
    speed: float
    dt: float
    pitch: float
    half_cos: jnp.ndarray | None

    @property
    def group_velocity(self):
        xp = np if isinstance(self.omega, np.ndarray) else jnp
        if self.dt > 0.0 and self.pitch > 0.0:
            numerator = self.speed**2 * self.dt / self.pitch * xp.sin(self.beta.real * self.pitch)
            denominator = xp.sin(self.omega * self.dt)
        else:
            numerator = self.speed**2 * self.beta.real
            denominator = self.omega
        return xp.where(self.travels, numerator / xp.where(self.travels, denominator, 1.), xp.nan)


def guided_dispersion(freqs, f_cutoff, *, medium, dt=0.0, dx=0.0, _table=False, _read_dtype=None):
    """One propagation band for the port's normal pitch dx, before clipping the phase.

    Host source tables retain their phase convention and float64 arithmetic.
    Both band limits are read in float64, including with JAX x64 off and for traced bins.
    """
    xp = np if _table else jnp
    omega = 2 * xp.pi * freqs
    speed = port_light_speed(medium)
    kc = 2 * xp.pi * f_cutoff / speed
    discrete = dt > 0.0 and dx > 0.0
    if discrete:
        if _table:
            s_t = xp.sin(omega * 0.5 * dt) / (0.5 * dt)
            s_x_sq = (s_t / speed) ** 2 - kc ** 2
        else:
            s_t_over_c = xp.sin(omega * 0.5 * dt) / (speed * 0.5 * dt)
            s_x_sq = s_t_over_c ** 2 - kc ** 2
    else:
        s_x_sq = (omega / speed) ** 2 - kc ** 2

    kind = _read_dtype or (np.float64 if _table else jnp.result_type(freqs, jnp.float32))
    travels, at_mesh_limit, lower, upper, excess = _guide_band(freqs, f_cutoff, speed, dt, dx, kind, xp)
    half_cos = None
    if not _table:
        near = travels & (s_x_sq < kc**2)
        if discrete:
            stable = _squared_difference(lower, dt) * (2 / (speed * dt))**2
        else:
            stable = _squared_difference(lower, 0.) * (2 * np.pi / speed)**2 if dt <= 0. else s_x_sq
        s_x_sq = xp.where(near, stable, s_x_sq)
    if discrete:
        if _table:
            arg = xp.sqrt(xp.minimum(xp.maximum(s_x_sq, 0.0) * (0.5 * dx) ** 2, 1.0))
            prop = (2.0 / dx) * xp.arcsin(arg)
        else:
            prop, half_cos = _read_phase(s_x_sq, upper, excess, travels, at_mesh_limit, speed, dt, dx)
    else:
        prop = xp.where(s_x_sq > 0., xp.sqrt(xp.where(s_x_sq > 0., s_x_sq, 1.)), 0.)
    alpha = xp.sqrt(xp.where(s_x_sq < 0, -s_x_sq, 1.0))
    if _table and discrete:
        alpha = (2.0 / dx) * xp.arcsinh(alpha * dx * 0.5)
    beta = xp.where(s_x_sq >= 0, prop, (-1j if _table else 1j) * alpha)
    return _GuidedDispersion(travels, at_mesh_limit, beta, omega, speed, dt, dx, half_cos)


def guided_wave_travels(freqs, f_cutoff, *, medium, dt=0.0, dx=0.0):
    kind = jnp.result_type(freqs, jnp.float32)
    return _guide_band(freqs, f_cutoff, port_light_speed(medium), dt, dx, kind, jnp)[0]


def port_dispersion(cfg, freqs=None, *, host=False, plane=None):
    """Read over the crossed cells, or at the two cells beside a snapshot plane."""
    from rfx.model.waveguide_planes import longest_cell

    freqs = cfg.freqs if freqs is None else freqs
    if host:
        freqs = np.asarray(freqs, np.float64)
    return guided_dispersion(freqs, cfg.f_cutoff, medium=cfg.medium, dt=cfg.dt, dx=longest_cell(cfg, plane),
                             _table=host, _read_dtype=jnp.result_type(cfg.freqs, jnp.float32))


def slowest_group_factor(cfg):
    """Least group speed relative to the section light speed, or 1 without a travelling bin."""
    dispersion = port_dispersion(cfg, host=True)
    factors = dispersion.group_velocity / dispersion.speed
    return min([1.0, *factors[factors > 0].tolist()])


def _compute_beta(freqs, f_cutoff, *, medium, dt=0.0, dx=0.0, _table=False):
    return guided_dispersion(freqs, f_cutoff, medium=medium, dt=dt, dx=dx, _table=_table).beta


def _compute_mode_impedance(freqs, f_cutoff, mode_type, *, medium,
                            dt=0.0, dx=0.0, _table=False, dispersion=None):
    """TE/TM impedance using the same discrete beta as injection and extraction."""
    xp = np if _table else jnp
    omega = 2 * xp.pi * freqs
    if dispersion is None:
        dispersion = guided_dispersion(freqs, f_cutoff, medium=medium, dt=dt, dx=dx, _table=_table)
    beta = dispersion.beta
    mu, eps = MU_0 * medium.mu_r, EPS_0 * medium.eps_r
    if _table:
        if dt > 0.0 and dx > 0.0:
            w = 2.0 / dt * np.sin(omega * dt * 0.5)
            b = 2.0 / dx * np.sin(beta * dx * 0.5)
        else:
            w, b = omega, beta
        if mode_type == "TE":
            numerator, denominator = mu * w, b
        elif mode_type == "TM":
            numerator, denominator = b, eps * w
        else:
            raise ValueError(f"mode_type must be 'TE' or 'TM', got {mode_type!r}")
        z = np.full(beta.shape, complex(np.inf), dtype=np.complex128)
        np.divide(numerator, denominator, out=z, where=denominator != 0)
        return np.where(omega == 0, complex(np.inf), z)
    safe_beta = xp.where(xp.abs(beta) > 1e-30, beta, 1e-30 * xp.ones_like(beta))
    safe_omega = xp.where(xp.abs(omega) > 1e-30, omega, 1e-30 * xp.ones_like(omega))
    if dt > 0.0 and dx > 0.0:
        s_w = xp.where(dispersion.travels, xp.sin(omega * 0.5 * dt), 1.)
        s_b = xp.where(dispersion.travels, xp.sin(beta * 0.5 * dx), 1.)
        if mode_type == "TE":
            z = mu * dx * s_w / xp.maximum(dt * s_b, 1e-30)
        elif mode_type == "TM":
            z = dt * s_b / xp.maximum(eps * dx * s_w, 1e-30)
        else:
            raise ValueError(f"mode_type must be 'TE' or 'TM', got {mode_type!r}")
        sentinel = jnp.asarray(1e30, dtype=jnp.float32) if mode_type == "TE" else 0.0
        return xp.where(dispersion.travels, z, sentinel)
    if mode_type == "TE":
        z = omega * mu / safe_beta
    elif mode_type == "TM":
        z = beta / (safe_omega * eps)
    else:
        raise ValueError(f"mode_type must be 'TE' or 'TM', got {mode_type!r}")
    return z


def solve_rectangular_modes(
    a: float,
    b: float,
    freq_max: float,
    n_modes: int = 3,
) -> list[dict]:
    """Compute TE and TM modes for a rectangular waveguide.

    Enumerates analytical modes sorted by cutoff frequency and returns the
    lowest ``n_modes`` that have cutoff below ``freq_max``.

    Parameters
    ----------
    a, b : float
        Waveguide cross-section dimensions (metres). By convention ``a >= b``.
    freq_max : float
        Maximum frequency in Hz.  Only modes with cutoff below this value
        are included.
    n_modes : int
        Maximum number of modes to return.

    Returns
    -------
    list of dict
        Each dict has keys: ``mode_type`` (``"TE"`` or ``"TM"``), ``m``, ``n``,
        ``f_cutoff``.
    """
    candidates: list[dict] = []

    max_idx = max(2 * n_modes, 6)
    for m in range(0, max_idx + 1):
        for n in range(0, max_idx + 1):
            if m == 0 and n == 0:
                continue
            fc = cutoff_frequency(a, b, m, n)
            if fc <= freq_max:
                candidates.append({
                    "mode_type": "TE", "m": m, "n": n, "f_cutoff": fc,
                })

    for m in range(1, max_idx + 1):
        for n in range(1, max_idx + 1):
            fc = cutoff_frequency(a, b, m, n)
            if fc <= freq_max:
                candidates.append({
                    "mode_type": "TM", "m": m, "n": n, "f_cutoff": fc,
                })

    candidates.sort(key=lambda x: x["f_cutoff"])
    return candidates[:n_modes]


def init_multimode_waveguide_port(
    port: WaveguidePort,
    dx: float,
    freqs: jnp.ndarray,
    n_modes: int = 1,
    *,
    f0: float = 5e9,
    bandwidth: float = 0.5,
    amplitude: float = 1.0,
    probe_offset: int = 10,
    ref_offset: int = 3,
    dft_total_steps: int = 0,
    dt: float = 0.0,
    waveform: str = "modulated_gaussian",
    mode_profile: str = "discrete",
    grid=None,
    field_dtype=jnp.float32,
) -> list[WaveguidePortConfig]:
    """Initialize a multi-mode waveguide port.

    Expands a single physical port into ``n_modes`` independent
    ``WaveguidePortConfig`` objects, one per analytical eigenmode.
    Each config has the profile of a different waveguide mode, but shares
    the same physical location and aperture.

    Only the first mode (lowest cutoff, typically TE10) is driven with a
    source; higher-order modes are passive listeners that extract modal
    amplitudes via overlap integrals.

    Parameters
    ----------
    port : WaveguidePort
        Physical port definition (location, aperture, direction).
        The ``mode`` and ``mode_type`` fields are ignored when
        ``n_modes > 1``; modes are auto-enumerated by cutoff.
    dx : float
        Cell size (metres).
    freqs : jnp.ndarray
        Frequency array for DFT extraction.
    n_modes : int
        Number of lowest-cutoff modes to include.
    f0, bandwidth, amplitude, probe_offset, ref_offset : ...
        Passed to ``init_waveguide_port`` for each mode config.
    dft_total_steps : int
        Total simulation steps; sets the time-series record length used
        by the post-scan rectangular full-record DFT.

    Returns
    -------
    list[WaveguidePortConfig]
        One config per mode, sorted by cutoff frequency.
        Only the first config has a nonzero source amplitude.
    """
    if n_modes == 1:
        cfg = init_waveguide_port(
            port, dx, freqs, f0=f0, bandwidth=bandwidth,
            amplitude=amplitude, probe_offset=probe_offset,
            ref_offset=ref_offset, dft_total_steps=dft_total_steps,
            dt=dt, waveform=waveform, mode_profile=mode_profile,
            grid=grid, field_dtype=field_dtype,
        )
        return [cfg]

    freq_max = float(jnp.max(freqs)) * 2.0
    mode_list = solve_rectangular_modes(port.a, port.b, freq_max, n_modes)
    if len(mode_list) == 0:
        raise ValueError(
            f"No waveguide modes found below freq_max={freq_max:.3e} Hz "
            f"for aperture a={port.a}, b={port.b}"
        )

    cfgs = []
    for mode_idx, mode_info in enumerate(mode_list):
        m, n = mode_info["m"], mode_info["n"]
        mode_type = mode_info["mode_type"]

        mode_port = port._replace(
            mode=(m, n),
            mode_type=mode_type,
        )

        mode_amplitude = amplitude if mode_idx == 0 else 0.0

        from rfx.preflight._common import PreflightWarning

        with warnings.catch_warnings():
            if mode_idx:
                warnings.filterwarnings(
                    "ignore", message="The aperture reaches past the declared guide size",
                    category=PreflightWarning,
                )
            cfg = init_waveguide_port(
                mode_port, dx, freqs, f0=f0, bandwidth=bandwidth,
                amplitude=mode_amplitude, probe_offset=probe_offset,
                ref_offset=ref_offset, dft_total_steps=dft_total_steps,
                dt=dt, waveform=waveform, mode_profile=mode_profile,
                grid=grid, field_dtype=field_dtype,
            )
        cfgs.append(cfg._replace(multimode=True))

    return commit_like(_gram_schmidt_modes(cfgs), freqs)


def _modes_cross(cfgs):
    """Whether the E profile of a mode carries power with the H profile of another one, beyond single precision."""
    area_u, area_v = (np.asarray(area, dtype=np.float64) for area in component_areas(cfgs[0]))
    parts = [[np.asarray(p, dtype=np.float64) for p in (c.ey_profile, c.ez_profile, c.hy_profile, c.hz_profile)]
             for c in cfgs if c.cut_rows]
    power = np.array([[np.sum(e[0] * h[3] * area_u - e[1] * h[2] * area_v) for h in parts] for e in parts])
    return len(parts) > 1 and bool(np.max(np.abs(power - np.diag(np.diag(power)))) > 1e-6)


def _gram_schmidt_modes(
    cfgs: list[WaveguidePortConfig],
) -> list[WaveguidePortConfig]:
    """Jointly orthonormalise stored modal profiles under the areas of their components."""
    if len(cfgs) <= 1:
        return cfgs
    area_u, area_v = (np.asarray(area, dtype=np.float64) for area in component_areas(cfgs[0]))
    out: list[WaveguidePortConfig] = []
    for cfg in cfgs:
        ey = np.asarray(cfg.ey_profile, dtype=np.float64).copy()
        ez = np.asarray(cfg.ez_profile, dtype=np.float64).copy()
        hy = np.asarray(cfg.hy_profile, dtype=np.float64).copy()
        hz = np.asarray(cfg.hz_profile, dtype=np.float64).copy()

        for prev in out:
            pey = np.asarray(prev.ey_profile, dtype=np.float64)
            pez = np.asarray(prev.ez_profile, dtype=np.float64)
            phy = np.asarray(prev.hy_profile, dtype=np.float64)
            phz = np.asarray(prev.hz_profile, dtype=np.float64)
            c_prev = float(np.sum(pey * phz * area_u - pez * phy * area_v))
            if abs(c_prev) <= 1e-30:
                continue
            in_e = float(np.sum(ey * phz * area_u - ez * phy * area_v)) / c_prev
            in_h = float(np.sum(pey * hz * area_u - pez * hy * area_v)) / c_prev
            ey -= in_e * pey
            ez -= in_e * pez
            hy -= in_h * phy
            hz -= in_h * phz

        c_self = float(np.sum(ey * hz * area_u - ez * hy * area_v))
        if abs(c_self) <= 1e-30:
            raise ValueError(
                "Cannot orthonormalize waveguide modes: zero self-overlap"
            )
        scale = np.sqrt(abs(c_self))
        out.append(commit_like(cfg._replace(
            ey_profile=jnp.asarray(ey / scale, dtype=cfg.ey_profile.dtype),
            ez_profile=jnp.asarray(ez / scale, dtype=cfg.ez_profile.dtype),
            hy_profile=jnp.asarray(hy / scale, dtype=cfg.hy_profile.dtype),
            hz_profile=jnp.asarray(hz / scale, dtype=cfg.hz_profile.dtype),
        ), cfg))
    return out
