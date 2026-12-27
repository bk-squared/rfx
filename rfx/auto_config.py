"""Automatic simulation configuration from geometry + frequency range.

Derives all simulation parameters (dx, domain, CPML, n_steps, source)
from user-specified geometry and frequency band. Based on validated rules
from Meep/OpenEMS best practices and rfx convergence testing.

Usage
-----
>>> config = auto_configure(
...     geometry=[(Box(...), "FR4"), (Box(...), "pec")],
...     freq_range=(1e9, 4e9),
...     accuracy="standard",
... )
>>> sim = Simulation(**config.to_sim_kwargs())
>>> # add every shape translated by config.offset: the domain holds one
>>> # margin below and one above the geometry
"""

from __future__ import annotations
from rfx._warning_origin import user_stacklevel

from typing import Any, TYPE_CHECKING, cast

if TYPE_CHECKING:
    from rfx.sources.sources import GaussianPulse, ModulatedGaussian, CWSource, CustomWaveform
    from collections.abc import Iterable
    from rfx.materials.thin_conductor import ThinConductor

from rfx.errors import ConfigurationWarning, RfxRefusal
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from rfx.boundaries.spec import declared_name
from rfx.core.yee import EPS_0
from rfx.materials.library import MATERIAL_LIBRARY

if TYPE_CHECKING:
    from rfx.api import Simulation

C0 = 299792458.0
_NTFF_FREQS_ESTIMATE = 10


def _auto_grid_shape(domain, dx, cpml_layers, dz_profile=None):
    """Planning grid shape ``(nx, ny, nz)`` including boundary pads.

    ``+ 1 + 2*cpml_layers`` per axis is the uniform :class:`~rfx.grid.Grid`
    rule. When ``dz_profile`` is set the z axis is counted from the PROFILE
    instead — ``len(profile) + 1 + 2*cpml_layers``, which is what
    :class:`~rfx.nonuniform.NonUniformGrid` builds. A graded stackup
    normally refines below ``dx``, so ``ceil(domain_z/dx)`` describes a
    uniform grid this configuration will never build AND under-counts it.

    This stays the coarse pre-``Simulation`` heuristic: it does not model
    per-face pads or 2-D mode. ``Simulation._ad_memory_static_accounting``
    reads the built grid and is the accurate one; see its docstring.
    """
    nx = int(math.ceil(domain[0] / dx)) + 1 + 2 * cpml_layers
    ny = int(math.ceil(domain[1] / dx)) + 1 + 2 * cpml_layers
    if dz_profile is not None:
        nz = int(len(dz_profile)) + 1 + 2 * cpml_layers
    else:
        nz = int(math.ceil(domain[2] / dx)) + 1 + 2 * cpml_layers
    return (nx, ny, nz)


def _auto_memory_mb(cells: int, cpml_layers: int) -> float:
    """Planning memory heuristic in megabytes for ``cells`` cells.

    6 field + 6 material float32 arrays, ~24 CPML psi arrays over ~15 % of
    the domain, an NTFF surface-DFT term, 4 dispersion auxiliaries, and a
    10x reverse-mode-AD factor. See
    :attr:`SimConfig.estimated_memory_mb` for what each term stands for
    and why this is not the production AD-memory contract.
    """
    cells = int(cells)
    base_bytes = cells * 12 * 4
    cpml_bytes = int(cells * 0.15 * 24 * 4) if cpml_layers > 0 else 0
    ntff_bytes = int(6 * (cells ** 0.67) * _NTFF_FREQS_ESTIMATE * 4 * 8)
    disp_bytes = cells * 4 * 4
    return (base_bytes + cpml_bytes + ntff_bytes + disp_bytes) * 10 / 1e6


class FeatureInfo(NamedTuple):
    """Geometry feature summary for auto-configuration.

    ``estimated_Q`` holds the largest ``sigma / eps_r`` over the geometry's materials with
    ``0 < sigma <`` the PEC threshold and ``eps_r > 1``, not a quality factor.
    """
    min_thickness: float
    max_extent: float
    bbox: tuple
    max_eps_r: float
    has_pec: bool
    estimated_Q: float
    z_features: list = []
    z_sheet_planes: list = []
    z_conductor_planes: list = []
    z_conductors: list = []


def _sheet_z_plane(shape) -> float | None:
    """The z plane a conductor SHEET declares, or ``None``.

    A sheet is a zero-thickness Box (the canonical declaration, §1.5) or a
    thin-conductor shape whose thinnest bounding-box axis is z; its plane is
    the shape's own mid-plane along that axis. The mesh has to put a node
    there — a sheet snapped to a node half a cell away is a different board
    (the dx = 80 um / h_sub = 254 um microstrip, design note §1.3).
    """
    lo = getattr(shape, "corner_lo", None)
    hi = getattr(shape, "corner_hi", None)
    if lo is None or hi is None:
        bbox = getattr(shape, "bounding_box", None)
        if bbox is None:
            return None
        try:
            lo, hi = bbox()
        except NotImplementedError:
            return None
    ext = [abs(float(hi[i]) - float(lo[i])) for i in range(3)]
    if min(range(3), key=lambda i: ext[i]) != 2:
        return None
    return 0.5 * (float(lo[2]) + float(hi[2]))


def analyze_features(geometry: list, materials: dict, pec_threshold: float = 1e6,
                     thin_conductors: Iterable[ThinConductor] | None = ()) -> FeatureInfo:
    """Extract critical dimensions and material properties from geometry.

    Parameters
    ----------
    geometry : list of (Shape, material_name) tuples
    materials : dict of material_name -> MaterialSpec or dict
    pec_threshold : sigma above which material is PEC
    thin_conductors : iterable of ThinConductor
        Declared sheets (``sim.add_thin_conductor``). Their planes join the
        zero-thickness PEC boxes found in ``geometry`` as z FEATURES: a sheet has no thickness to
        resolve, but the mesh must
        carry a node at its plane.
    """
    thicknesses = []
    extents = []
    all_corners_lo = []
    all_corners_hi = []
    max_eps_r = 1.0
    has_pec = False
    max_loss_tangent = 0.0
    z_features = []
    z_sheet_planes = []
    z_conductor_planes: list[float] = []
    z_conductors: list[tuple[Any, bool, str]] = []
    from rfx.geometry.csg import Box
    thin_shapes = {id(getattr(tc, "shape", tc)) for tc in thin_conductors or ()}

    from rfx.model.volume_order import visible_geometry
    materials = {**MATERIAL_LIBRARY, **materials}
    for geometry_index, shape, mat_name, metal in visible_geometry(geometry, materials, pec_threshold):
        mat = materials.get(mat_name, {})
        sigma = mat.get("sigma", 0.0) if isinstance(mat, dict) else getattr(mat, "sigma", 0.0)
        eps_r = mat.get("eps_r", 1.0) if isinstance(mat, dict) else getattr(mat, "eps_r", 1.0)

        if metal:
            has_pec = True
        else:
            max_eps_r = max(max_eps_r, eps_r)
            if sigma > 0 and eps_r > 1:
                max_loss_tangent = max(max_loss_tangent, sigma / eps_r)

        if hasattr(shape, "bounding_box"):
            try:
                c1, c2 = shape.bounding_box()
            except NotImplementedError:
                continue
        elif hasattr(shape, "corner_lo") and hasattr(shape, "corner_hi"):
            c1, c2 = shape.corner_lo, shape.corner_hi
        else:
            continue

        dims = [abs(c2[i] - c1[i]) for i in range(3)]
        nonzero_dims = [d for d in dims if d > 1e-12]
        if nonzero_dims:
            thicknesses.append(min(nonzero_dims))
            extents.append(max(dims))
        all_corners_lo.append(c1)
        all_corners_hi.append(c2)

        z_lo, z_hi = min(c1[2], c2[2]), max(c1[2], c2[2])
        z_thickness = z_hi - z_lo
        if z_thickness > 1e-12 and not metal:
            z_features.append((z_lo, z_hi, eps_r))
        if metal and id(shape) not in thin_shapes:
            if isinstance(shape, Box) and all(d > 0 for d in dims):
                z_conductor_planes.extend((z_lo, z_hi))
                z_conductors.append((shape, False, f"geometry[{geometry_index}]"))
            plane = _sheet_z_plane(shape)
            if plane is not None and z_thickness <= 1e-12:
                z_sheet_planes.append(plane)
                z_conductor_planes.append(plane)
                z_conductors.append((shape, True, f"geometry[{geometry_index}]"))

    for thin_index, tc in enumerate(thin_conductors or ()):
        plane = _sheet_z_plane(getattr(tc, "shape", tc))
        if plane is not None:
            z_sheet_planes.append(plane)
            z_conductor_planes.append(plane)
            z_conductors.append((getattr(tc, "shape", tc), True, f"thin_conductor[{thin_index}]"))

    if all_corners_lo:
        bbox_lo = tuple(min(c[i] for c in all_corners_lo) for i in range(3))
        bbox_hi = tuple(max(c[i] for c in all_corners_hi) for i in range(3))
    else:
        bbox_lo = (0, 0, 0)
        bbox_hi = (0.01, 0.01, 0.01)

    min_thickness = min(thicknesses) if thicknesses else 0.001
    max_extent = max(extents) if extents else 0.01

    estimated_Q = max_loss_tangent

    return FeatureInfo(
        min_thickness=min_thickness,
        max_extent=max_extent,
        bbox=(bbox_lo, bbox_hi),
        max_eps_r=max_eps_r,
        has_pec=has_pec,
        estimated_Q=estimated_Q,
        z_features=z_features,
        z_sheet_planes=sorted(set(z_sheet_planes)),
        z_conductor_planes=sorted(set(z_conductor_planes)),
        z_conductors=z_conductors,
    )


@dataclass
class SimConfig:
    """Auto-derived simulation configuration."""
    dx: float
    domain: tuple[float, float, float]
    cpml_layers: int
    n_steps: int
    freq_range: tuple[float, float]
    margin: float
    dt: float
    accuracy: str
    source_type: str = "j_source"
    source_info: str = ""
    warnings: list[str] = field(default_factory=list)
    dz_profile: np.ndarray | None = None
    boundary: str = "cpml"
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    z_rebuild_reason: tuple | None = None
    z_merges: tuple = ()
    z_rebuild_inputs: tuple = ()
    phase_index_bound: float | None = 1.

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        """Estimated grid shape (nx, ny, nz) including CPML padding.

        When ``dz_profile`` is set the z axis is counted from
        the PROFILE, not from ``ceil(domain_z / dx)``. The z term matches ``NonUniformGrid``'s
        ``len(profile) + pads + 1``.
        """
        return _auto_grid_shape(self.domain, self.dx, self.cpml_layers,
                                self.dz_profile)

    @property
    def estimated_memory_mb(self) -> float:
        """Coarse auto-configuration memory heuristic in megabytes.

        This property is used while choosing a draft mesh from geometry
        before a ``Simulation`` object exists. It intentionally remains a
        conservative planning heuristic, not the calibrated AD-memory
        contract for production runs.

        For user-facing memory reports and inverse-design sizing, prefer
        ``Simulation.estimate_ad_memory(...)`` or
        ``Simulation.mesh_intelligence_report(...)``. Those APIs know the
        final grid/profiles, NTFF state, and segmented scan-of-scan
        checkpointing semantics.

        Accounts for:
        - 6 field arrays (Ex, Ey, Ez, Hx, Hy, Hz)
        - ~6 material coefficient arrays (eps_r, sigma, mu_r, Ca, Cb, etc.)
        - CPML auxiliary fields (~24 psi arrays in absorbing region)
        - NTFF DFT accumulators (6 faces × n_freqs × face_cells × 4 components)
        - Debye/Lorentz auxiliary polarization fields (2 per pole)
        - ~10x overhead for reverse-mode AD through jax.lax.scan
          (XLA compilation buffers, reverse-mode tape for scan unrolling,
          CPML auxiliary arrays replicated for AD, jax.checkpoint reduces
          but does not eliminate this)

        Returns
        -------
        float
            Estimated memory in megabytes.
        """
        from rfx.stepping.vector_pad import planned_extents
        nx, ny, nz = planned_extents(self.grid_shape, graded=self.dz_profile is not None)
        return _auto_memory_mb(nx * ny * nz, self.cpml_layers)

    @property
    def cells_per_wavelength(self) -> float | None:
        return self.resolution(self.dx, self.dx, self.dz_profile if self.dz_profile is not None else self.dx)

    def resolution(self, *widths) -> float | None:
        """Conservative phase resolution on the widest realized interval."""
        if self.phase_index_bound is None:
            return None
        widest = max(float(np.max(axis)) for axis in widths)
        return C0 / self.freq_range[1] / self.phase_index_bound / widest

    @property
    def sim_time_ns(self) -> float:
        return self.n_steps * self.dt * 1e9

    @property
    def uses_nonuniform(self) -> bool:
        return self.dz_profile is not None

    def to_sim_kwargs(self) -> dict:
        """Convert to keyword arguments for Simulation constructor."""
        kwargs = {
            "freq_max": self.freq_range[1],
            "domain": self.domain,
            "boundary": self.boundary,
            "cpml_layers": self.cpml_layers,
            "dx": self.dx,
        }
        if self.dz_profile is not None:
            kwargs["dz_profile"] = self.dz_profile
        return kwargs

    def summary(self) -> str:
        cpw = self.cells_per_wavelength
        resolution = "phase resolution unknown" if cpw is None else f"{cpw:.2f} cells/λ_min"
        lines = [
            f"SimConfig (accuracy={self.accuracy!r}):",
            f"  dx = {self.dx*1e3:.3f} mm ({resolution})",
            f"  domain = {self.domain[0]*1e3:.1f} × {self.domain[1]*1e3:.1f} × {self.domain[2]*1e3:.1f} mm",
            f"  offset = {self.offset[0]*1e3:.3f} × {self.offset[1]*1e3:.3f} × {self.offset[2]*1e3:.3f} mm",
            f"  absorber budget = {self.cpml_layers} layers (boundary={self.boundary})",
            f"  n_steps = {self.n_steps} ({self.sim_time_ns:.1f} ns)",
            f"  freq = {self.freq_range[0]/1e9:.2f} – {self.freq_range[1]/1e9:.2f} GHz",
            f"  source = {self.source_type} ({self.source_info})" if self.source_info else f"  source = {self.source_type}",
        ]
        if self.dz_profile is not None:
            dz_min = np.min(self.dz_profile) * 1e3
            dz_max = np.max(self.dz_profile) * 1e3
            lines.append(f"  dz = {dz_min:.3f} – {dz_max:.3f} mm ({len(self.dz_profile)} cells, non-uniform)")
        if self.warnings:
            lines.append("  WARNINGS:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


def auto_configure(
    geometry: list,
    freq_range: tuple[float, float],
    materials: dict | None = None,
    accuracy: str = "standard",
    *,
    boundary: str = "cpml",
    dx_override: float | None = None,
    margin_override: float | None = None,
    n_steps_override: int | None = None,
    max_memory_mb: float | None = None,
    waveform: GaussianPulse | ModulatedGaussian | CWSource | CustomWaveform | None = None,
    thin_conductors: Iterable[ThinConductor] | None = (),
    domain: tuple[float, float, float] | None = None,
    dt_override: float | None = None,
    snap: str = "strict",
) -> SimConfig:
    """Derive all simulation parameters from geometry + frequency range.

    Parameters
    ----------
    geometry : list of (Shape, material_name) tuples
    freq_range : (f_min, f_max) in Hz
    materials : dict of material definitions (name -> {eps_r, sigma, ...})
    accuracy : "draft", "standard", or "high"
        draft:    10 cells/λ, 0.15λ margin  (fast)
        standard: 20 cells/λ, 0.25λ margin
        high:     40 cells/λ, 0.50λ margin
        No test measures the accuracy at these resolutions; a mesh
        series decides it.
    boundary : "cpml" or "pec"
        Boundary condition type. Determines source type recommendation:
        - "cpml": J-source with Cb/dV normalization (Meep convention)
        - "pec": raw E-field source (no Cb normalization needed)
    dx_override : force specific cell size
    margin_override : force specific margin
    n_steps_override : force specific step count
    max_memory_mb : float or None
        GPU memory budget in megabytes.  When set, ``dx`` is
        automatically coarsened (increased) until
        ``estimated_memory_mb <= max_memory_mb``.  Useful for
        keeping reverse-mode AD within a 24 GB GPU.  Ignored when
        *dx_override* is provided.

        Practical limits (approximate, with gradient checkpointing):

        - 8 GB GPU:  ``max_memory_mb=6000``
        - 24 GB GPU: ``max_memory_mb=18000``
        - 48 GB GPU: ``max_memory_mb=36000``
    waveform : source waveform or None
        Used only for the source-time term of the ``n_steps`` estimate:
        when the waveform exposes ``t0`` (``GaussianPulse`` /
        ``ModulatedGaussian``: ``t0 = cutoff*tau``), the source window is
        ``2*t0`` so a longer-onset pulse (e.g. ``cutoff=4.5`` →
        ``9*tau``) is fully covered. Without a waveform the historical
        cutoff=3 envelope (``6*tau`` at bw=0.8) is used, bitwise-identical
        to the previous hardcode.
    thin_conductors : iterable of ThinConductor
        Each declared z-normal sheet or zero-thickness PEC Box gets a z
        node in the returned plan. An off-grid sheet can require grading
        even without a thin dielectric. If two planes cannot be retained
        separately, choose a finer dx_override or supply a custom profile.

    domain : (Lx, Ly, Lz) or None
        Keep these positive extents and the drawn coordinates. Without a
        domain, add each shape translated by the returned ``offset`` so
        the geometry has free-space margins on both sides.

    Returns
    -------
    SimConfig with all derived parameters.
    """
    return _configure(
        geometry, freq_range, materials, accuracy, boundary=boundary,
        dx_override=dx_override, margin_override=margin_override,
        n_steps_override=n_steps_override, max_memory_mb=max_memory_mb,
        waveform=waveform, thin_conductors=thin_conductors, domain=domain,
        dt_override=dt_override, plan_sheets=True)


def _configure(
    geometry, freq_range, materials=None, accuracy="standard", *,
    boundary="cpml", dx_override=None, margin_override=None, n_steps_override=None,
    max_memory_mb=None, waveform=None, thin_conductors=(), domain=None,
    dt_override=None, plan_sheets: bool,
) -> SimConfig:
    """Build either a final plan or the initial proposal judged on Simulation's grid."""
    from rfx._traced_inputs import refuse_traced_auto_material
    materials = {**MATERIAL_LIBRARY, **(materials or {})}
    if dx_override is None:
        for name in dict.fromkeys(name for _, name in geometry):
            refuse_traced_auto_material(name, materials.get(name, {}))
    boundary = declared_name(boundary)

    f_min, f_max = freq_range
    if f_min <= 0 or f_max <= f_min:
        raise ValueError(f"freq_range must be (f_min, f_max) with 0 < f_min < f_max, got {freq_range}")

    lambda_min = C0 / f_max
    lambda_max = C0 / f_min
    f_center = (f_min + f_max) / 2

    presets = {
        "draft":    {"cpw": 10, "cpf": 2, "margin_frac": 0.15, "pml_frac": 0.10},
        "standard": {"cpw": 20, "cpf": 4, "margin_frac": 0.25, "pml_frac": 0.20},
        "high":     {"cpw": 40, "cpf": 8, "margin_frac": 0.50, "pml_frac": 0.15},
    }
    if accuracy not in presets:
        raise ValueError(f"accuracy must be 'draft', 'standard', or 'high', got {accuracy!r}")
    preset = presets[accuracy]

    thin_conductors = tuple(thin_conductors or ())
    features = analyze_features(geometry, materials,
                                thin_conductors=thin_conductors)
    warnings = []

    _empty_geometry = len(geometry) == 0

    if _empty_geometry:
        import warnings as _w
        _w.warn(
            "auto_configure called with empty geometry — domain and dx are "
            "derived from frequency range only. Add geometry before running.", ConfigurationWarning,
            stacklevel=user_stacklevel(),
        )
        warnings.append(
            "Empty geometry: domain uses lambda_min/10 cell size and minimal "
            "margins. Add geometry for accurate auto-configuration."
        )

    from rfx.model.phase_resolution import geometry_bound
    try:
        phase_index = geometry_bound(geometry, materials, f_max)
    except RfxRefusal as exc:
        if dx_override is None:
            raise
        warnings.append(f"Phase resolution unknown at dx_override={dx_override:g} m. {exc}")
        phase_index = None
    dx_wavelength = lambda_min / phase_index / preset["cpw"] if phase_index is not None else dx_override

    if _empty_geometry:
        dx = _round_dx(lambda_min / 10)
    else:
        dx_feature = features.min_thickness / preset["cpf"] if features.min_thickness > 0 else dx_wavelength
        dx = min(dx_wavelength, dx_feature)

    if dx_override is not None:
        dx = dx_override
    else:
        dx = _round_dx(dx)

    needs_nonuniform_z = False
    if features.z_features:
        dx_wave_rounded = _round_dx(dx_wavelength) if phase_index is not None else dx_override
        for z_lo, z_hi, _ in features.z_features:
            z_thick = z_hi - z_lo
            if z_thick > 0 and z_thick / dx_wave_rounded < 4:
                needs_nonuniform_z = True
                if dx_override is None:
                    dx = dx_wave_rounded
                break

    if not _empty_geometry and features.min_thickness > 0 and features.min_thickness / dx < 2 and not needs_nonuniform_z:
        warnings.append(
            f"Thinnest feature ({features.min_thickness*1e3:.2f} mm) has only "
            f"{features.min_thickness/dx:.1f} cells — consider finer dx or subgridding"
        )

    if _empty_geometry:
        margin = lambda_min * 0.1
    else:
        margin = lambda_max * preset["margin_frac"]
    if margin_override is not None:
        margin = margin_override

    bbox_lo, bbox_hi = features.bbox
    declared_domain = None if domain is None else tuple(domain)
    requested = features.z_sheet_planes if plan_sheets else ()
    if requested and not np.all(np.isfinite(requested)):
        raise RfxRefusal("auto_configure requires finite z sheet planes in metres")
    if requested and declared_domain is None:
        lo, hi = requested[0], requested[-1]
        if lo < bbox_lo[2] - margin or hi > bbox_hi[2] + margin:
            bbox_lo = (*bbox_lo[:2], min(bbox_lo[2], lo))
            bbox_hi = (*bbox_hi[:2], max(bbox_hi[2], hi))
    if declared_domain is not None and (
            len(declared_domain) != 3 or any(d <= 0 for d in declared_domain)):
        raise ValueError(f"domain dimensions must be positive, got {domain}")
    offset = (tuple(margin - lo for lo in bbox_lo) if domain is None
              else (0.0, 0.0, 0.0))
    phys_extent = tuple(bbox_hi[i] - bbox_lo[i] + 2 * margin for i in range(3))
    domain = (tuple(max(d, 8 * dx) for d in phys_extent)
              if declared_domain is None else declared_domain)
    z_features = [(max(0.0, lo + offset[2]), min(domain[2], hi + offset[2]), eps)
                  for lo, hi, eps in features.z_features
                  if hi + offset[2] > 0 and lo + offset[2] < domain[2]]
    sheet_planes = [z + offset[2] for z in features.z_sheet_planes
                    if 0 <= z + offset[2] <= domain[2]]
    if requested and len(sheet_planes) != len(requested):
        raise RfxRefusal("auto_configure found a z sheet plane outside the declared "
                         "domain. Enlarge the domain or move the sheet inside it.")

    conductor_planes = [z + offset[2] for z in features.z_conductor_planes
                        if 0 <= z + offset[2] <= domain[2]]

    def resolved_z(column):
        profile = (_make_dz_profile(z_features, column, dx, sheet_planes=sheet_planes)
                   if needs_nonuniform_z else None)
        if requested:
            proposed = _sheet_plan_z(profile, z_features, column, dx, sheet_planes)
            if proposed is not None and dt_override is not None:
                raise RfxRefusal("auto_configure needs a graded z mesh for a sheet plane. "
                                 "Remove dt_override or choose a pitch that hits the plane.")
            profile = proposed
        return _checked_profile(profile, dx), None, ()

    min_cpml_thickness = preset["pml_frac"] * lambda_max
    min_cpml_cells = int(np.ceil(min_cpml_thickness / dx))
    cpml_cells = {"draft": 6, "standard": 8, "high": 12}[accuracy]
    cpml_layers = max(min_cpml_cells, cpml_cells)

    if max_memory_mb is not None and dx_override is None:
        for _ in range(20):
            _domain = (tuple(max(d, 8 * dx) for d in phys_extent)
                       if declared_domain is None else declared_domain)
            _cpml_cells_now = int(np.ceil(min_cpml_thickness / dx))
            _cpml = max(_cpml_cells_now, cpml_cells)
            _dz_prof, _reason, _merges = resolved_z(_domain[2])
            from rfx.stepping.vector_pad import planned_extents
            _nx, _ny, _nz = planned_extents(_auto_grid_shape(_domain, dx, _cpml, _dz_prof),
                                            graded=_dz_prof is not None)
            _cells = _nx * _ny * _nz
            _est_mb = _auto_memory_mb(_cells, _cpml)
            if _est_mb <= max_memory_mb:
                domain = _domain
                cpml_layers = _cpml
                break
            old_dx = dx
            dx = _round_dx(dx * 1.5)
            if dx <= old_dx:
                dx = _round_dx(dx * 2.0)
            if dx <= old_dx:
                dx = old_dx * 2.0
        else:
            domain = _domain
            cpml_layers = _cpml
            warnings.append(
                f"Could not fit within {max_memory_mb:.0f} MB budget "
                f"(estimated {_est_mb:.0f} MB at dx={dx*1e3:.3f} mm). "
                f"Consider reducing domain size or using mixed precision."
            )

    dz_profile, z_rebuild_reason, z_merges = resolved_z(domain[2])
    if dx_override is None and dx > dx_wavelength and max_memory_mb is not None:
        warnings.append(f"Memory budget reduces phase resolution below {preset['cpw']} cells/λ. "
                        "Raise max_memory_mb to meet the requested accuracy.")
    if dz_profile is not None:
        warnings.append(
            f"Non-uniform z mesh enabled: {len(dz_profile)} cells, "
            f"dz={np.min(dz_profile)*1e3:.3f}–{np.max(dz_profile)*1e3:.3f} mm"
        )

    if dz_profile is not None:
        dz_min = float(np.min(dz_profile))
        dt = 0.99 / (C0 * math.sqrt(1/dx**2 + 1/dx**2 + 1/dz_min**2))
    else:
        dt = 0.99 * dx / (C0 * math.sqrt(3))

    if dz_profile is None and dt_override is not None:
        dt = float(dt_override)

    bw = 0.8
    tau = 1.0 / (f_center * bw * math.pi)
    t_source = 2.0 * float(getattr(waveform, "t0", 3.0 * tau))

    if features.estimated_Q > 0:
        tan_d = features.estimated_Q / (2 * math.pi * f_center * EPS_0)
        Q_est = min(1.0 / tan_d if tan_d > 0 else 1000.0, 1000.0)
    else:
        Q_est = 1000.0
    t_ringdown = Q_est / (math.pi * f_min)

    t_total = t_source + t_ringdown
    n_steps = int(math.ceil(t_total / dt))

    if n_steps_override is not None:
        n_steps = n_steps_override

    n_steps = min(n_steps, 100000)
    if n_steps > 50000:
        warnings.append(f"Estimated {n_steps} steps (high Q={Q_est:.0f}). Consider reducing freq_range or using decay-based stopping.")
        n_steps = min(n_steps, 500000)

    if boundary == "pec":
        source_type = "raw"
        source_info = "PEC boundary: raw E-field source (no Cb normalization needed)"
    else:
        source_type = "j_source"
        source_info = "CPML boundary: J-source with Cb/dV normalization (Meep convention)"

    return SimConfig(
        phase_index_bound=phase_index,
        z_rebuild_reason=z_rebuild_reason, z_merges=tuple(z_merges),
        z_rebuild_inputs=(z_features, conductor_planes, features.z_conductors),
        dx=dx,
        domain=domain,
        cpml_layers=cpml_layers,
        n_steps=n_steps,
        freq_range=freq_range,
        margin=margin,
        dt=dt,
        accuracy=accuracy,
        source_type=source_type,
        source_info=source_info,
        warnings=warnings,
        dz_profile=dz_profile,
        boundary=boundary,
        offset=offset,
    )


def simulation_auto(
    cls,
    freq_range: tuple[float, float],
    *,
    accuracy: str = "standard",
    **kwargs: object,
) -> "Simulation":
    """Create a Simulation with auto-derived parameters.

        Parameters
        ----------
        freq_range : (f_min, f_max) in Hz
            Analysis frequency range. All parameters (dx, domain, CPML,
            n_steps) are derived from this.
        accuracy : "draft", "standard", or "high"
        **kwargs : additional Simulation constructor args (override auto values)

        Returns
        -------
        Simulation with optimal configuration for the frequency range.

        Example
        -------
        >>> sim = Simulation.auto(freq_range=(1.5e9, 3.5e9))
        >>> sim.add(Box(...), material="pec")
        >>> result = sim.run(until_decay=1e-5)
        >>> modes = result.find_resonances()
        """
    import warnings
    warnings.warn(
        "Simulation.auto() called without geometry — the auto-derived "
        "domain and grid may not match your intended structure. "
        "Add geometry after construction or pass domain/dx overrides.", ConfigurationWarning,
        stacklevel=2,
    )

    from rfx.auto_config import auto_configure
    config = auto_configure([], freq_range, accuracy=accuracy)

    if config.warnings:
        for w in config.warnings:
            warnings.warn(f"auto_config: {w}", ConfigurationWarning)

    sim_kwargs = config.to_sim_kwargs()
    sim_kwargs.update(kwargs)
    return cls(**sim_kwargs)


simulation_auto.__qualname__ = "Simulation.auto"
simulation_auto.__name__ = "auto"


_CUT_MERGE_FRACTION = 0.25
_FEATURE_CELL_QUOTIENT_TOL = 1e-9
_MIN_THIRDS_SUBCELL_M = 1e-7


def _checked_profile(profile, limit):
    """Reject any grading that invalidates the interval width bound."""
    if profile is not None and float(np.max(profile)) > limit * (1 + 1.e-9):
        raise RfxRefusal(f"Grading produced a cell wider than {limit:g} m. Supply an explicit dz_profile.")
    return profile


def _interval_count(length, target, limit):
    """Keep a rounded subdivision only when each interval respects the pitch."""
    return max(1, round(length / target), math.ceil(length / limit - _FEATURE_CELL_QUOTIENT_TOL))


def _uniform_run(length: float, dx: float, cuts=()) -> list[float]:
    """Fill ``length`` with near-``dx`` cells, putting an EDGE at each cut.

    ``cuts`` are offsets measured from the start of the run; each one
    strictly inside it splits the run, so a declared plane (a PEC sheet) lands on a mesh line instead of being snapped
    to whichever
    node the uniform division happens to leave nearby.

    A cut within ``dx/4`` of an edge the run already has — its own two
    ends, or a cut already taken — is MERGED into that edge rather than
    creating a cell.  A 35 µm foil declared half its thickness off a
    laminate face used to open a 17.5 µm cell in series with the board:
    one sliver cell, dt down by ~23x, and the vacuum slot realized
    with no warning.  Merging snaps the plane to the interface, which is
    where the declaration meant it.
    """
    if length <= 0:
        return []
    tol = _CUT_MERGE_FRACTION * dx
    edges = [0.0]
    for c in sorted(cuts):
        c = float(c)
        if c <= tol or c >= length - tol:
            continue
        if c - edges[-1] <= tol:
            continue
        edges.append(c)
    edges.append(float(length))
    cells: list[float] = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = b - a
        n = _interval_count(seg, dx, dx)
        cells.extend([seg / n] * n)
    return cells


def _make_dz_profile(
    z_features: list[tuple[float, float, float]],
    domain_z: float,
    dx: float,
    min_cells_per_feature: int = 4,
    sheet_planes=(),
) -> np.ndarray:
    """Generate non-uniform z cell profile from z-feature boundaries.

    For each thin z-feature (substrate layer), creates fine cells that
    exactly snap to the feature thickness. Air regions use coarse dx cells.

    Realization order:
    uniform blocks + air runs -> ``apply_thirds_rule`` at every feature
    boundary -> smoothing on the band-profile engine
    (``rfx.nonuniform._build_band_profile``). The engine
    keeps every post-thirds block verbatim, ramps each air run from the
    ACTUAL block edge cells (ascending and descending) with every
    adjacent ratio <= 1.3, renormalizes each air run to its declared
    length exactly, and refines the coarser of two ADJACENT blocks
    whose seam (the two 1/3 sub-cells) exceeds 1.3, since no ramp can ever
    sit between two protected blocks. Measured before this lane on a
    5-layer PCB stack (core|prepreg|core|prepreg|core, 0.8/0.1 mm at
    dx 0.2 mm): seam ratio 8.000 (66.7 um next to 8.33 um), 25 ratios above
    1.4; the interfaces were already exact.

    Parameters
    ----------
    z_features : list of (z_lo, z_hi, eps_r) for dielectric layers
    domain_z : total physical z domain height (excluding CPML)
    dx : uniform x/y cell size (used as coarse z cell size)
    min_cells_per_feature : minimum cells to resolve each feature
    sheet_planes : iterable of float
        Declared z planes of PEC sheets. Each one that falls in
        a free (air) run splits it so the plane is a mesh line; one that
        falls on a dielectric interface is already one.
    """
    sheet_pts = sorted(float(z) for z in (sheet_planes or ()))
    if not z_features:
        n = _interval_count(domain_z, dx, dx)
        if not sheet_pts:
            return np.full(n, domain_z / n)
        return np.asarray(_uniform_run(domain_z, dx, sheet_pts), dtype=float)

    node_tol = 1e-12
    for z_lo, z_hi, _eps in z_features:
        if z_lo < -node_tol or z_hi > domain_z + node_tol:
            raise ValueError(
                f"z feature ({z_lo}, {z_hi}) lies outside the column "
                f"[0, {domain_z}]; the profile cannot place it on a node")
    pts = sorted({0.0, float(domain_z)}
                 | {float(z) for f in z_features for z in f[:2]})
    planes = [pts[0]]
    for p in pts[1:]:
        if p - planes[-1] > node_tol:
            planes.append(p)
    planes[-1] = float(domain_z)
    planes[0] = 0.0

    def _covered(lo: float, hi: float) -> bool:
        mid = 0.5 * (lo + hi)
        return any(z_lo - node_tol <= mid <= z_hi + node_tol
                   for z_lo, z_hi, _e in z_features)

    cells = []
    boundary_indices = []
    feature_bounds = []
    block_meta = []
    running = 0.0

    for lo, hi in zip(planes[:-1], planes[1:]):
        span = hi - lo
        if not _covered(lo, hi):
            cells.extend(_uniform_run(span, dx, [p - lo for p in sheet_pts]))
            running += span
            continue

        b_lo = len(cells)
        boundary_indices.append(b_lo)

        thickness = span
        n_feat = max(min_cells_per_feature,
                     int(np.ceil(thickness / dx - _FEATURE_CELL_QUOTIENT_TOL)))
        dz_feat = thickness / n_feat
        cells.extend([dz_feat] * n_feat)

        b_hi = len(cells)
        boundary_indices.append(b_hi)
        feature_bounds.append((running, running + thickness))
        block_meta.append((thickness, n_feat, dz_feat, b_lo, b_hi))
        running += thickness

    pre = list(cells)

    def _will_split(idx: int) -> bool:
        if idx <= 0 or idx >= len(pre):
            return False
        return min(pre[idx - 1], pre[idx]) / 3 >= _MIN_THIRDS_SUBCELL_M

    split_flags = [(_will_split(b_lo), _will_split(b_hi))
                   for (_t, _n, _d, b_lo, b_hi) in block_meta]

    cells = apply_thirds_rule(cells, boundary_indices)

    return _band_smooth_post_thirds(
        cells, feature_bounds, block_meta, split_flags, dx,
        min_cells_per_feature, max_ratio=1.3)


def _band_smooth_post_thirds(
    cells: np.ndarray,
    feature_bounds: list[tuple[float, float]],
    block_meta: list[tuple[float, int, float, int, int]],
    split_flags: list[tuple[bool, bool]],
    dx: float,
    min_cells: int,
    max_ratio: float = 1.3,
    free_planes=(),
    thirds_floors=(),
) -> np.ndarray:
    """Hand the post-thirds auto-z array to the band-profile engine.

    ``feature_bounds`` are (lo, hi) cumulative-coordinate pairs that MUST
    lie on cell edges of ``cells`` (the thirds rule preserves them). Each
    block becomes a PROTECTED segment carrying its post-thirds cells
    verbatim plus the split flags the engine needs to re-derive the block
    (same arithmetic as ``apply_thirds_rule``) if the seam rule refines
    it; each free (air) run becomes a FREE segment with target ``dx``.
    Successor of ``_smooth_preserving_blocks``, which could only
    smooth free runs and left a seam between two adjacent blocks
    untouched.
    """
    from rfx.model.graded_profile import _BandSeg, _build_band_profile

    cells = np.asarray(cells, dtype=float)
    edges = np.concatenate([[0.0], np.cumsum(cells)])

    segs: list[_BandSeg] = []
    def free_segments(lo, hi):
        points = [lo] + [p for p in free_planes if lo + 1e-12 < p < hi - 1e-12] + [hi]
        return [_BandSeg(length=b-a, target=float(dx), protected=False)
                for a, b in zip(points[:-1], points[1:])]

    prev_end = 0
    for block_index, ((lo, hi), meta, (s_lo, s_hi)) in enumerate(zip(
            feature_bounds, block_meta, split_flags)):
        thickness, n_feat, dz_feat, _b_lo, _b_hi = meta
        i = int(np.argmin(np.abs(edges - lo)))
        j = int(np.argmin(np.abs(edges - hi)))
        if abs(edges[i] - lo) > 1e-12 or abs(edges[j] - hi) > 1e-12:
            raise AssertionError(
                f"feature bound ({lo}, {hi}) not on a cell edge "
                f"(nearest {edges[i]}, {edges[j]}) — thirds rule no longer "
                "preserves interface edges?"
            )
        if i > prev_end:
            if free_planes:
                segs.extend(free_segments(float(edges[prev_end]), float(edges[i])))
            else:
                segs.append(_BandSeg(length=float(np.sum(cells[prev_end:i])),
                                     target=float(dx), protected=False))
        segs.append(_BandSeg(
            length=float(thickness), target=float(dz_feat), protected=True,
            min_cells=int(min(min_cells, n_feat)), split_lo=bool(s_lo),
            split_hi=bool(s_hi),
            verbatim=tuple(float(c) for c in cells[i:j]),
            thirds_floor=thirds_floors[block_index] if thirds_floors else 0.0))
        prev_end = j
    if prev_end < len(cells):
        if free_planes:
            segs.extend(free_segments(float(edges[prev_end]), float(edges[-1])))
        else:
            segs.append(_BandSeg(length=float(np.sum(cells[prev_end:])),
                                 target=float(dx), protected=False))

    return _build_band_profile(segs, float(max_ratio))


def apply_thirds_rule(
    cells: list[float] | np.ndarray,
    boundary_indices: list[int],
) -> np.ndarray:
    """Apply the thirds rule at conductor-dielectric boundaries.

    At each boundary index, splits the cell so that the E-field sampling
    point falls at 1/3 inside the conductor and 2/3 outside.  This avoids
    placing an E-field node exactly on the material interface, which gives
    worst-case interpolation error.

    Inspired by OpenEMS thirds rule and Tidy3D corner_refinement.

    Parameters
    ----------
    cells : array-like
        Cell sizes along the graded axis.
    boundary_indices : list of int
        Indices in the cumulative cell array where material boundaries occur.
        A boundary at index *k* means the interface lies at the edge between
        cell k-1 and cell k.  The cell on the lower side (k-1) is treated
        as conductor, the cell on the upper side (k) as dielectric.

    Returns
    -------
    np.ndarray
        Cell array with boundary cells split into 1/3 + 2/3 pairs.
    """
    cells = list(np.asarray(cells, dtype=float))
    if not boundary_indices:
        return np.array(cells)

    for idx in sorted(set(boundary_indices), reverse=True):
        if idx <= 0 or idx >= len(cells):
            continue
        dz_below = cells[idx - 1]
        dz_above = cells[idx]

        min_cell = min(dz_below, dz_above) / 3
        if min_cell < _MIN_THIRDS_SUBCELL_M:
            continue

        new_cells = (
            cells[:idx - 1]
            + [dz_below * 2 / 3, dz_below / 3]
            + [dz_above / 3, dz_above * 2 / 3]
            + cells[idx + 1:]
        )
        cells = new_cells

    return np.array(cells)


def smooth_grading(
    cells: list[float] | np.ndarray,
    max_ratio: float = 1.3,
    *,
    preserve_regions: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Insert geometric transition cells where adjacent ratio exceeds max_ratio.

    Prevents numerical reflections at abrupt cell-size transitions in
    non-uniform meshes.  Inspired by OpenEMS SmoothMeshLines.

    Parameters
    ----------
    cells : array-like
        Cell sizes along the graded axis.
    max_ratio : float
        Maximum allowed ratio between adjacent cells (default 1.3).
        Values 1.2-1.4 are typical for FDTD.
    preserve_regions : list of (start, end) index pairs, optional
        Input-index ranges (half-open) whose cell sizes must remain
        unchanged. Transition cells are inserted **outside** each
        preserved block. This is the canonical Meep/OpenEMS convention
        for thin PEC on a NU mesh — metal planes must land on cell
        boundaries with symmetric neighbouring cells, which is only
        guaranteed if the fine substrate block is preserved intact.

    Returns
    -------
    np.ndarray
        Smoothed cell array with transition cells inserted.
    """
    cells = list(np.asarray(cells, dtype=float))
    n = len(cells)
    if n <= 1:
        return np.array(cells)

    protected: set[int] = set()
    regions = sorted(preserve_regions or [])
    for lo, hi in regions:
        if lo < 0 or hi > n or lo >= hi:
            raise ValueError(
                f"preserve_regions entry ({lo}, {hi}) is outside [0, {n}] "
                f"or has lo>=hi"
            )
        for k in range(lo, hi):
            protected.add(k)

    smoothed = [cells[0]]
    for i in range(1, n):
        prev = smoothed[-1]
        target = cells[i]
        both_inside = (i - 1) in protected and i in protected
        if (not both_inside) and prev > 0 and target > 0:
            while target / prev > max_ratio + 1e-12:
                prev = prev * max_ratio
                smoothed.append(prev)
            while prev / target > max_ratio + 1e-12:
                prev = prev / max_ratio
                smoothed.append(prev)
        smoothed.append(target)

    return np.array(smoothed)


def _round_dx(dx: float) -> float:
    """Round dx DOWN to a nice value (never coarser than computed)."""
    exp = math.floor(math.log10(dx))
    mantissa = dx / (10 ** exp)
    nice = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]
    candidates = [n for n in nice if n <= mantissa + 1e-9]
    best = candidates[-1] if candidates else nice[0]
    return best * (10 ** exp)


_CONDUCTOR_THIRDS_FLOOR_FRACTION = .25


def _sheet_plan_z(profile, features, column, dx, planes):
    """Keep an exact proposal, otherwise retain each plane in the band builder."""
    tol = 1e-12
    targets = np.asarray(sorted(set(planes)), dtype=float)

    def placed(widths):
        if widths is None:
            index = np.rint(targets / dx)
            nearest = index * dx
        else:
            nodes = np.r_[0., np.cumsum(widths, dtype=float)]
            right = np.minimum(nodes.searchsorted(targets), len(nodes) - 1)
            left = np.maximum(right - 1, 0)
            index = np.where(abs(targets - nodes[left]) < abs(targets - nodes[right]),
                             left, right)
            nearest = nodes[index]
        return bool(np.all(abs(targets - nearest) <= tol)
                    and np.unique(index).size == targets.size)

    if placed(profile):
        return profile
    try:
        rebuilt, merges = _conductor_dz_profile(features, column, dx, 4, targets)
    except (ValueError, RuntimeError) as exc:
        raise RfxRefusal(
            f"auto_configure could not grade z at the sheet planes. {exc} "
            "Choose a finer dx_override or supply an explicit dz_profile to Simulation."
        ) from exc
    if not placed(rebuilt):
        conflict = next(((p, q) for p, q in merges if abs(p - q) > tol), None)
        detail = (f"The quarter-cell rule would merge z={conflict[0]:.12g} m "
                  f"into z={conflict[1]:.12g} m. " if conflict else "")
        raise RfxRefusal(
            "auto_configure could not retain distinct z sheet planes. " + detail +
            "Choose a finer dx_override or supply an explicit dz_profile to Simulation.")
    return rebuilt


def _conductor_dz_profile(z_features, domain_z, dx, min_cells, conductor_planes,
                           thin_intervals=()):
    """Split runs and blocks; a thin midpoint may merge onto its own face."""
    boundaries = sorted({0., float(domain_z)} | {float(p) for f in z_features for p in f[:2]})

    def covered(lo, hi):
        return any(a <= .5 * (lo + hi) <= b for a, b, _ in z_features)

    def target(p):
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            if lo <= p <= hi and covered(lo, hi):
                n = max(min_cells, int(np.ceil((hi-lo)/dx - _FEATURE_CELL_QUOTIENT_TOL)))
                return (hi-lo)/n
        return dx

    retained = list(boundaries)
    merges = []
    for p in sorted(set(float(p) for p in conductor_planes if 0 <= p <= domain_z)):
        thin_faces = [face for lo, hi in thin_intervals if abs(.5*(lo+hi)-p) < 1e-12
                      for face in (lo, hi) if 0 <= face <= domain_z]
        nearest = min(retained + thin_faces, key=lambda q: abs(q-p))
        if abs(nearest-p) <= _CUT_MERGE_FRACTION * target(p):
            if nearest not in retained:
                retained.append(nearest)
            if nearest != p:
                merges.append((p, nearest))
        else:
            retained.append(p)
    retained.sort()
    cells, outer, feature_bounds, block_meta, floors = [], [], [], [], []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        span = hi-lo
        if not covered(lo, hi):
            cells.extend(_uniform_run(span, dx, [p-lo for p in retained]))
            continue
        n = max(min_cells, int(np.ceil(span/dx - _FEATURE_CELL_QUOTIENT_TOL)))
        dz = span/n
        pieces = [lo] + [p for p in retained if lo < p < hi] + [hi]
        lengths = [b-a for a, b in zip(pieces[:-1], pieces[1:])]
        counts = [_interval_count(t, dz, dx) for t in lengths]
        counts[int(np.argmax(lengths))] += max(0, min_cells - sum(counts))
        outer.append(len(cells))
        for a, b, count in zip(pieces[:-1], pieces[1:], counts):
            start = len(cells)
            cells.extend([(b-a)/count] * count)
            feature_bounds.append((a, b))
            floors.append(_CONDUCTOR_THIRDS_FLOOR_FRACTION * dz)
            block_meta.append((b-a, count, (b-a)/count, start, len(cells)))
        outer.append(len(cells))
    outer = [i for i in outer if 0 < i < len(cells) and
             min(cells[i-1], cells[i])/3 >= max(
                 _MIN_THIRDS_SUBCELL_M, _CONDUCTOR_THIRDS_FLOOR_FRACTION * target(sum(cells[:i])))]
    split_flags = []
    for _, _, _, start, end in block_meta:
        split_flags.append(cast(tuple[bool, bool], tuple(i in outer and 0 < i < len(cells) and
            min(cells[i-1], cells[i])/3 >= _MIN_THIRDS_SUBCELL_M for i in (start, end))))
    post = apply_thirds_rule(cells, outer)
    profile = _band_smooth_post_thirds(
        post, feature_bounds, block_meta, split_flags, dx, min_cells,
        max_ratio=1.3, free_planes=retained, thirds_floors=floors)
    return _checked_profile(profile, dx), merges
