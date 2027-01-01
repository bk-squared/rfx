"""Coaxial line stamping into material arrays and TEM plane-source specs.

The CoaxialPort declaration and V/I measurement stay in rfx.sources.coaxial_port.
The SMA radii and outer-conductor wall thickness are measured in metres.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import NamedTuple, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from rfx.grid import Grid
from rfx.core.drives import scaled_samples
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import EPS_0, MAGNETIC_WALL_MU_R, MU_0
from rfx.geometry.csg import Cylinder
from rfx.sources._laplace import _solve_laplace_2d
from rfx.sources.coax_impedance import coaxial_built_line_impedance
from rfx.sources.sources import stamp_lumped_sigma

if TYPE_CHECKING:
    from rfx.sources.coaxial_port import CoaxialPort




SMA_PIN_RADIUS   = 0.635e-3
SMA_OUTER_RADIUS = 2.055e-3
PTFE_EPS_R       = 2.1
SHELL_THICKNESS_M = 1.0e-3
PEC_SIGMA        = 1e10



_FACE_CONFIG: dict[str, tuple[str, float, str]] = {
    "top":    ("z", -1.0, "ez"),
    "bottom": ("z", +1.0, "ez"),
    "front":  ("y", -1.0, "ey"),
    "back":   ("y", +1.0, "ey"),
    "left":   ("x", +1.0, "ex"),
    "right":  ("x", -1.0, "ex"),
}


def _require_coaxial_aperture(grid, axes, center, radius):
    """A radial node aperture needs both rims; periodic images are unsupported."""
    from rfx._internal._periodic import interval_coordinates
    for axis, coordinate in zip(axes, center):
        if "xyz"[axis] not in getattr(grid, "periodic_axes", ""):
            continue
        lo, hi = interval_coordinates(grid, axis, coordinate-radius, coordinate+radius)
        if lo <= 0 or hi >= float(grid.domain[axis]):
            raise ValueError(
                f"Coaxial node-inclusive aperture on periodic axis {'xyz'[axis]!r}: "
                f"interval [{lo}, {hi}] m touches the seam of period "
                f"L={grid.domain[axis]} m; radial sampling requires an interior aperture.")


def coax_cross_section(grid: Grid, center_xy, radius: float) -> np.ndarray:
    """The cells, in x and y, whose centres lie within ``radius`` of the axis.

    Pin, bore, wall and cap all use this rule, the one a declared metal
    volume follows. A cylinder drawn on the port's axis is concentric with them.
    """
    from .coax_mesh import transverse_coordinates
    x = transverse_coordinates(grid, 0, centres=True) - float(center_xy[0])
    y = transverse_coordinates(grid, 1, centres=True) - float(center_xy[1])
    return x[:, None] ** 2 + y[None, :] ** 2 <= float(radius) ** 2 * (1.0 + 1e-9)


def coax_pin_cross_section(grid: Grid, center_xy, pin_radius: float) -> np.ndarray:
    """The pin's cells, refusing a mesh on which the pin holds no cell centre."""
    from rfx.errors import RfxUnsupported

    pin = coax_cross_section(grid, center_xy, pin_radius)
    i, j = (int(v) for v in grid.position_to_index((*center_xy, 0.0))[:2])
    if not pin[max(i - 1, 0):i + 1, max(j - 1, 0):j + 1].any():
        raise RfxUnsupported(
            f"coaxial line: the centre pin (radius {float(pin_radius) * 1e3:.4g} mm) holds no "
            f"cell centre on {float(grid.dx) * 1e3:.4g} mm cells, so no pin would be built; "
            f"use dx <= {2 ** 0.5 * float(pin_radius) * 1e3:.4g} mm or put the axis on a cell centre")
    return pin


def coax_interior_edges(cross: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ex, Ey and Ez edges, in x and y, whose adjoining cells all lie in ``cross``."""
    left = np.zeros_like(cross)
    left[1:, :] = cross[:-1, :]
    below = np.zeros_like(cross)
    below[:, 1:] = cross[:, :-1]
    corner = np.zeros_like(cross)
    corner[1:, 1:] = cross[:-1, :-1]
    return cross & below, cross & left, cross & left & below & corner


def _coaxial_port_geometry(grid: Grid, port: CoaxialPort):
    """Compute center-pin and outer-conductor geometry for the given port.

    Returns
    -------
    axis : str          — "x", "y", or "z"
    direction : float   — +1.0 or -1.0 (pin protrusion direction)
    component : str     — "ex", "ey", or "ez"
    pin_center : tuple  — (x, y, z) center of the pin cylinder
    pin_tip : tuple     — (x, y, z) coordinate of pin tip inside cavity
    gap_index : tuple   — (i, j, k) grid cell for the excitation gap
    """
    if port.face not in _FACE_CONFIG:
        raise ValueError(
            f"face must be one of {list(_FACE_CONFIG.keys())}, got {port.face!r}"
        )

    axis, direction, component = _FACE_CONFIG[port.face]
    px, py, pz = port.position

    axis_idx = {"x": 0, "y": 1, "z": 2}[axis]

    half = port.pin_length / 2.0
    offsets = [0.0, 0.0, 0.0]
    offsets[axis_idx] = direction * half

    pin_center = (px + offsets[0], py + offsets[1], pz + offsets[2])
    pin_tip_offsets = [0.0, 0.0, 0.0]
    pin_tip_offsets[axis_idx] = direction * port.pin_length
    pin_tip = (
        px + pin_tip_offsets[0],
        py + pin_tip_offsets[1],
        pz + pin_tip_offsets[2],
    )

    from rfx._internal._periodic import interval_coordinates
    for a in range(3):
        if a == axis_idx:
            interval_coordinates(grid, a, port.position[a], pin_tip[a])
        else:
            _require_coaxial_aperture(grid, (a,), (port.position[a],), port.outer_radius)
    gap_index = grid.position_to_index(port.position)
    return axis, direction, component, pin_center, pin_tip, gap_index




class CoaxialPlaneSourceSpec(NamedTuple):
    """Specs returned by :func:`build_coaxial_tem_plane_source_specs`.

    The lists carry the nonzero transverse edges of the realized TEM mode.
    The electric profile is the discrete gradient of a unit-voltage
    electrostatic potential on the staircased conductor cross-section.
    ``z_tem_ohm`` is the line impedance from that unit-voltage profile times the
    ``impedance_scale`` given to the builder. At its default of 1 this is the impedance of
    the staircase. The ports and calculators pass the factor of their fill
    (:func:`scale_coaxial_impedance`) and get the impedance of the drawn radii.
    """

    electric_sources: tuple
    magnetic_sources: tuple
    plane_axial_index: int
    plane_axis: str
    source_cell_count: int
    field_scale: float
    magnetic_ratio: float
    z_tem_ohm: float


def coax_conductor_cells(grid, port, shell_inner_radius):
    """The cells of one cross-section that the centre pin and everything outside the bore fill."""
    pin_cells = coax_pin_cross_section(grid, port.position[:2], port.pin_radius)
    return pin_cells | ~coax_cross_section(grid, port.position[:2], shell_inner_radius)


def _coaxial_tem_edge_profile(grid, port, e_plane_idx, shell_inner_radius,
                            pec_cell_mask=None):
    """Unit-voltage TEM E on the realized Ex/Ey edges (host float64).

    The potential lives on Yee nodes. A shorted Ex/Ey edge joins two nodes
    of one equipotential conductor; the component containing the pin centre
    is at 1 V and the other conductor nodes are at 0 V. Forward differences
    place -grad(phi) at Ex[i+1/2,j] and Ey[i,j+1/2]. The dual transverse H
    profile has the same indices: Hx=-Ey/eta, Hy=Ex/eta.

    Production callers supply the stamper's conductor cells. Standalone
    callers realize the same cylinders on one cross-section. All of this is
    geometry-only, including when the enclosing material solve is traced.
    The TEM profile assumes a homogeneous dielectric fill.
    """
    from rfx.boundaries.pec import realized_pec_edge_masks

    with jax.ensure_compile_time_eval():
        if pec_cell_mask is None:
            cells = coax_conductor_cells(grid, port, shell_inner_radius)[:, :, None]
            edge_plane = 0
        else:
            cells = np.asarray(pec_cell_mask, dtype=bool)
            if cells.shape != grid.shape:
                raise ValueError("coax TEM conductor mask must match the grid shape")
            edge_plane = int(e_plane_idx)
        mx, my, _ = (np.asarray(m)[:, :, edge_plane] for m in
                     realized_pec_edge_masks(cells, periodic=tuple(
                         a in getattr(grid, 'periodic_axes', '') for a in 'xyz')))

    metal = mx | my
    metal[1:, :] |= mx[:-1, :]
    metal[:, 1:] |= my[:, :-1]
    nx, ny = metal.shape
    i0, j0 = grid.position_to_index(port.position)[:2]
    if not metal[i0, j0]:
        raise ValueError("coax TEM cross-section has no realized centre pin")
    pin_nodes = np.zeros_like(metal)
    pin_nodes[i0, j0] = True
    pending = [(int(i0), int(j0))]
    while pending:
        i, j = pending.pop()
        neighbours = []
        if i + 1 < nx and mx[i, j]:
            neighbours.append((i + 1, j))
        if i > 0 and mx[i - 1, j]:
            neighbours.append((i - 1, j))
        if j + 1 < ny and my[i, j]:
            neighbours.append((i, j + 1))
        if j > 0 and my[i, j - 1]:
            neighbours.append((i, j - 1))
        for node in neighbours:
            if not pin_nodes[node]:
                pin_nodes[node] = True
                pending.append(node)
    ground_nodes = metal & ~pin_nodes
    if not ground_nodes.any():
        raise ValueError("coax TEM cross-section has no separate outer conductor")

    dx = float(grid.dx)
    phi = _solve_laplace_2d(np.ones((nx, ny)), pin_nodes, ground_nodes, dx, dx)
    phi[pin_nodes] = 1.0
    phi[ground_nodes] = 0.0
    ex = np.zeros_like(phi)
    ey = np.zeros_like(phi)
    ex[:-1, :] = -np.diff(phi, axis=0) / dx
    ey[:, :-1] = -np.diff(phi, axis=1) / dx
    return ex, ey


def _tem_incident_tables(excitation, n_steps, dt_step, dz, eps_r, z_med):
    """Sample both incident fields before the float32 per-edge stamps."""
    from rfx.grid import C0
    from rfx.sources._sampling import concrete_waveform_eval

    delta_t = 0.5 * dt_step + 0.5 * dz * float(np.sqrt(eps_r)) / float(C0)
    with concrete_waveform_eval(excitation, dt_step, delta_t):
        times_e = jnp.arange(int(n_steps), dtype=jnp.float32) * jnp.float32(dt_step)
        times_h = times_e + jnp.float32(delta_t)
        e_inc_table = jax.vmap(excitation)(times_e)
        h_samples = jax.vmap(excitation)(times_h)
    return e_inc_table, h_samples / jnp.float32(z_med)


def build_coaxial_tem_plane_source_specs(
    *,
    grid: "Grid",
    port: CoaxialPort,
    n_steps: int,
    field_scale: float = 1.0e4,
    magnetic_ratio: float = 1.0,
    reference_plane_axial_index_offset: int = 0,
    plane_axial_index: int | None = None,
    eps_r: float = PTFE_EPS_R,
    shell_inner_radius: float | None = None,
    pec_cell_mask=None,
    impedance_scale: float = 1.0,
) -> CoaxialPlaneSourceSpec:
    """Return TFSF-style transverse E/M source specs for a coaxial port.

    ``shell_inner_radius`` is the inner face of the outer conductor, i.e. the
    outer edge of the PTFE annulus. Pass the value
    :func:`stamp_coaxial_line` returned for this line; omitted, it defaults to
    the declared ``port.outer_radius``, which is where that function puts it.
    ``pec_cell_mask`` is that stamper's realized conductor-cell mask; the
    source solves Laplace on its cross-section and injects the resulting
    discrete TEM edge profile. Without a mask it realizes the declared
    cylinders on the same grid. The fill is homogeneous with relative
    permittivity ``eps_r``; the profile depends only on concrete geometry.

    Bakes a Yee-half-step-correct one-side TFSF correction pair into per-
    cell ``SourceSpec`` / ``MagneticSourceSpec`` lists. The additive
    ``src_vals`` / ``mag_src_vals`` injection in :func:`rfx.simulation.run`
    has the same leapfrog timing as the waveguide-port TFSF apply pair
    (``apply_waveguide_port_h`` / ``apply_waveguide_port_e``) so the
    additive specs reproduce its unidirectional injection without
    requiring a separate apply hook in the simulation runner.

    Three structural fixes vs the M67/M72 prototype-promotion of the
    plane-source (whose bidirectional emission held PEC-short ``|S11|``
    near 0.2-0.4 regardless of termination):

    * **Cross-coupling**: H sources are driven by the E mode profile
      (the realized electrostatic ``Ex, Ey``), and E sources are driven
      by its magnetic dual ``(-Ey, Ex) / eta``. The previous implementation
      drove H from H and E from E, which does not enforce the curl
      coupling that makes the wave unidirectional.
    * **Spatial half-cell offset**: H sources move from the source plane
      to the upstream half-cell on the scattered side of the TFSF
      boundary (``plane_index - 1`` for ``+z`` forward, ``plane_index``
      for ``-z`` forward).
    * **Yee half-step phase**: ``h_inc(t_n) = waveform(t_n + Δt) / Z₀``
      with ``Δt = dt/2 + dz·sqrt(εr)/(2c)``; the previous version sampled
      both E and H at integer ``n·dt`` so the H source carried no Yee
      half-step phase relative to E.

    The :class:`CoaxialPlaneSourceSpec` return contract is unchanged:
    ``plane_axial_index`` is still the *E* reference plane (where the V/I
    extractor reads). The mag-source list now lives one cell upstream.

    For ``face='top'`` (pin going ``-z`` into cavity), forward = ``-z``
    and the pattern follows the waveguide ``-x``-direction conventions.
    For ``face='bottom'``, forward = ``+z`` and the ``+x`` pattern is
    used.

    Parameters
    ----------
    grid:
        The simulation grid.
    port:
        :class:`CoaxialPort` with geometry and excitation waveform.
    n_steps:
        Number of FDTD timesteps the simulation will execute. The waveform
        is materialised at each step so this must match the runner.
    field_scale:
        Linear scale on the radial E waveform. Increase to lift the plane
        signal above DFT noise; the V/I extraction is amplitude-linear.
    magnetic_ratio:
        Multiplier on the ``H`` waveform after the local ``1/eta``
        factor (already baked into ``h_inc`` so a unit ratio means
        Poynting-balanced TEM). Kept for diagnostic ablation; production
        callers should leave it at ``1.0``.
    reference_plane_axial_index_offset:
        Shift of the source plane (and therefore the V/I reference plane)
        relative to ``port.pin_center`` along the port axis. ``0`` injects
        at the pin centre plane.
    plane_axial_index:
        Explicit E-plane node for a calculator's internally indexed source.
        If supplied, bypasses the physical pin-centre lookup; the offset
        above is still applied. Declared ports use the default lookup.
    eps_r:
        Coaxial dielectric permittivity for the analytic ``Z_TEM`` and the
        Yee-half-step delay (``v_phase = c / sqrt(εr)``). Default
        :data:`PTFE_EPS_R` matches the SMA helper.
    pec_cell_mask:
        Optional conductor-cell mask returned by ``stamp_coaxial_line``.
        Its source-plane cross-section sets the Laplace Dirichlet nodes.
    impedance_scale:
        The factor that multiplies the fill's permeability and divides its
        permittivity (:func:`scale_coaxial_impedance`).

    Returns
    -------
    CoaxialPlaneSourceSpec
        Lists of per-cell source specs plus bookkeeping needed by the V/I
        extractor.
    """

    from rfx._internal._axis_frame import Direction
    from rfx._internal._uniform_specs import MagneticSourceSpec, SourceSpec

    axis, direction, _component, pin_center, _pin_tip, _gap_idx = (
        _coaxial_port_geometry(grid, port)
    )
    if axis != "z":
        raise NotImplementedError(
            "build_coaxial_tem_plane_source_specs currently supports only the "
            "default z-axis coaxial port (face='top'/'bottom')."
        )

    plane_index = (int(grid.position_to_index(pin_center)[2])
                   if plane_axial_index is None else int(plane_axial_index)) + int(
        reference_plane_axial_index_offset
    )

    launch = Direction("xyz".index(axis), 1 if direction > 0 else -1)
    e_plane_idx, h_plane_idx = launch.launch_planes(plane_index)
    h_sign = -float(launch.sign)
    e_sign = -1.0

    z_med = float(np.sqrt(MU_0 / (float(eps_r) * EPS_0))) * float(impedance_scale)

    dz = float(grid.dx)
    dt_step = float(grid.dt)
    e_inc_table, h_inc_table = _tem_incident_tables(
        port.excitation, n_steps, dt_step, dz, eps_r, z_med)

    from rfx.core.yee import MaterialArrays, component_h_materials
    mu_abs = component_h_materials(MaterialArrays(None, None, 1.0), high_wall=(False, False, False))[0] * MU_0
    coeff_h = jnp.float32(dt_step / (mu_abs * float(impedance_scale) * dz))
    coeff_e = jnp.float32(dt_step * float(impedance_scale) / (float(eps_r) * EPS_0 * dz))

    if shell_inner_radius is None:
        shell_inner_radius = float(port.outer_radius)
    shell_inner_radius = float(shell_inner_radius)
    _require_coaxial_aperture(grid, (0, 1), port.position[:2], shell_inner_radius)

    traced = is_tracer(e_inc_table) or is_tracer(h_inc_table)
    with nullcontext() if traced else jax.ensure_compile_time_eval():
        h_factor = (jnp.float32(h_sign) * coeff_h * jnp.float32(field_scale) * e_inc_table).astype(jnp.float32)
        e_factor = (
            jnp.float32(-e_sign)
            * coeff_e
            * jnp.float32(field_scale)
            * jnp.float32(magnetic_ratio)
            * h_inc_table
        ).astype(jnp.float32)

    electric_sources: list = []
    magnetic_sources: list = []
    ex_profile, ey_profile = _coaxial_tem_edge_profile(
        grid, port, e_plane_idx, shell_inner_radius, pec_cell_mask,
    )
    z0 = coaxial_built_line_impedance(grid, ex_profile, ey_profile, eps_r) * float(impedance_scale)
    source_cell_count = 0
    for i in range(grid.nx):
        for j in range(grid.ny):
            ex_value = ex_profile[i, j]
            ey_value = ey_profile[i, j]
            if ex_value == 0.0 and ey_value == 0.0:
                continue
            source_cell_count += 1

            if ey_value != 0.0:
                magnetic_sources.append(
                    MagneticSourceSpec(
                        i=i, j=j, k=h_plane_idx, component="hx",
                        waveform=scaled_samples(h_factor, np.float32(ey_value)),
                    )
                )
            if ex_value != 0.0:
                magnetic_sources.append(
                    MagneticSourceSpec(
                        i=i, j=j, k=h_plane_idx, component="hy",
                        waveform=scaled_samples(h_factor, -np.float32(ex_value)),
                    )
                )

            if ex_value != 0.0:
                electric_sources.append(
                    SourceSpec(
                        i=i, j=j, k=e_plane_idx, component="ex",
                        waveform=scaled_samples(e_factor, np.float32(ex_value)),
                    )
                )
            if ey_value != 0.0:
                electric_sources.append(
                    SourceSpec(
                        i=i, j=j, k=e_plane_idx, component="ey",
                        waveform=scaled_samples(e_factor, np.float32(ey_value)),
                    )
                )

    return CoaxialPlaneSourceSpec(
        electric_sources=tuple(electric_sources),
        magnetic_sources=tuple(magnetic_sources),
        plane_axial_index=plane_index,
        plane_axis=axis,
        source_cell_count=source_cell_count,
        field_scale=float(field_scale),
        magnetic_ratio=float(magnetic_ratio),
        z_tem_ohm=float(z0),
    )


def stamp_coaxial_line(
    grid: Grid,
    materials,
    *,
    center_xy: tuple[float, float],
    z_lo_index: int,
    z_hi_index: int,
    pin_radius: float = SMA_PIN_RADIUS,
    outer_radius: float = SMA_OUTER_RADIUS,
    eps_r: float = PTFE_EPS_R,
    shell_thickness_m: float = SHELL_THICKNESS_M,
    realized_entities: list | None = None,
    port_id: str = "coaxial_port[0]",
):
    """Stamp a coextensive coax line (z-axis) and return its conductor cells.

    Fills the axial index range ``[z_lo_index, z_hi_index]`` with the dielectric
    annulus (``eps_r``) between the pin and the DECLARED outer radius, and
    reports the pin and the outer wall as a PEC CELL MASK for the caller to
    realize through :func:`rfx.boundaries.pec.realized_pec_edge_masks`.

    Returns ``(materials, shell_inner_radius, pec_cell_mask)``.

    Two things changed here, and both were measured before they were changed:

    * **The conductors are no longer a per-node conductivity.** ``sigma`` is
      applied in ``rfx/core/yee.py`` to the three E components co-indexed with a
      node, so a conductor cell damped only its three plus-side edges and the
      edges entering it from the minus side stayed live on the neighbouring
      dielectric node. That ragged, one-sided wall carried extra inductance: the
      line's fitted phase constant sat 8-18 % above ``omega sqrt(eps)/c``, and
      the open corner contacts of the rasterized ring let the mode couple to the
      region outside it, costing up to 15 % of the column power. Realizing the
      same cells through the lattice ownership contract instead — walls on BOTH
      faces, every normal edge between them shorted — puts the phase constant
      within 1 % and the column power within 0.007 of unity at every cell size
      measured.
    * **The wall's inner radius is the declared outer radius**, and its
      thickness is fixed in metres. It used to be ``outer_radius - min(dz, ...)``,
      so the dielectric annulus and hence the line's own characteristic impedance
      moved with the mesh (40.7 -> 45.3 ohm over a 4-to-9-cell ladder against a
      declared 48.59). The annulus is now ``pin_radius .. outer_radius`` as
      drawn, at every cell size.

    The conductors must NOT extend into a CPML region: running PEC into the PML
    is numerically unstable (verified: max|E| diverges to NaN). Stop the line at
    least ~2 cells short of the absorbing boundary and terminate the feed with
    :func:`stamp_coaxial_annular_resistor`.
    """

    from rfx.model.coax_admission import refuse_traced_materials
    _require_coaxial_aperture(grid, (0, 1), center_xy, outer_radius + shell_thickness_m)
    refuse_traced_materials(materials)
    dz = float(grid.dx)
    z_lo = grid.node_of(2, z_lo_index)
    z_hi = grid.node_of(2, z_hi_index)
    zc = 0.5 * (z_lo + z_hi)
    height = (z_hi - z_lo) + dz
    center = (float(center_xy[0]), float(center_xy[1]), zc)

    a = float(pin_radius)
    b = float(outer_radius)
    thickness = float(shell_thickness_m)
    if not np.isfinite(thickness) or thickness <= 0.0:
        raise ValueError(
            f"shell_thickness_m must be positive and finite, got {shell_thickness_m}"
        )

    cx, cy = float(center_xy[0]), float(center_xy[1])
    nx, ny = int(grid.shape[0]), int(grid.shape[1])
    pad_x_lo, pad_x_hi = int(grid.pad_x_lo), int(grid.pad_x_hi)
    pad_y_lo, pad_y_hi = int(grid.pad_y_lo), int(grid.pad_y_hi)
    span_x = grid.node_of(0, nx - 1 - pad_x_hi)
    span_y = grid.node_of(1, ny - 1 - pad_y_hi)
    room = []
    if pad_x_lo:
        room.append(("x-lo", pad_x_lo, cx))
    if pad_x_hi:
        room.append(("x-hi", pad_x_hi, span_x - cx))
    if pad_y_lo:
        room.append(("y-lo", pad_y_lo, cy))
    if pad_y_hi:
        room.append(("y-hi", pad_y_hi, span_y - cy))
    if room:
        pad_name, pad_cells, clearance = min(room, key=lambda t: t[2])
        allowed = clearance - b - dz
        if allowed < dz:
            raise ValueError(
                f"the coaxial line at ({cx * 1e3:.4g}, {cy * 1e3:.4g}) mm with "
                f"outer radius {b * 1e3:.4g} mm has no room for a wall before "
                f"the {pad_name} absorber: its centre is {clearance * 1e3:.4g} mm "
                f"from that pad's inner edge ({pad_cells} cells deep), which "
                f"leaves {allowed / dz:.2f} cells outside the declared radius "
                f"once one cell of clearance is kept. A conductor inside a CPML "
                f"pad diverges. Move the line further from that face, shrink "
                f"outer_radius, or enlarge the board."
            )
        thickness = min(thickness, allowed)

    shell_inner_radius = b
    shell_outer_radius = b + thickness

    length = np.zeros(int(grid.shape[2]), dtype=bool)
    length[max(int(z_lo_index), 0):int(z_hi_index) + 1] = True
    outer_mask, shell_inner_mask, pin_mask = (
        cross[:, :, None] & length for cross in (
            coax_cross_section(grid, center_xy, shell_outer_radius),
            coax_cross_section(grid, center_xy, shell_inner_radius),
            coax_pin_cross_section(grid, center_xy, a)))

    shell = outer_mask & ~shell_inner_mask
    if not shell.any():
        raise ValueError(
            f"stamp_coaxial_line: a {thickness * 1e3:.4f} mm wall outside "
            f"r = {b * 1e3:.4f} mm rasterizes to no cell at dx = {dz * 1e6:.2f} um. "
            "The mesh is too coarse for this line; refine it or widen the wall."
        )

    conductor = np.asarray(shell | pin_mask)
    for axis, name, n_axis, pad_lo_, pad_hi_ in (
        (0, "x", nx, pad_x_lo, pad_x_hi), (1, "y", ny, pad_y_lo, pad_y_hi),
    ):
        cells = np.nonzero(conductor.any(axis=tuple(t for t in range(3) if t != axis)))[0]
        gaps = []
        if pad_lo_:
            gaps.append((f"{name}-lo", int(cells.min()) - pad_lo_))
        if pad_hi_:
            gaps.append((f"{name}-hi", (n_axis - 1 - pad_hi_) - (int(cells.max()) + 1)))
        for face, gap in gaps:
            if gap < 1:
                raise ValueError(
                    f"the coaxial line at ({cx * 1e3:.4g}, {cy * 1e3:.4g}) mm with "
                    f"outer radius {b * 1e3:.4g} mm realizes its outer wall "
                    f"{gap} cell(s) from the {face} absorber's inner face; at "
                    f"least one whole cell of vacuum is required, because a "
                    f"conductor inside or on a CPML pad diverges. Move the line "
                    f"further from that face, shrink outer_radius, or enlarge "
                    f"the board."
                )

    eps = np.array(materials.eps_r)
    sig = np.array(materials.sigma)
    dielectric = shell_inner_mask & ~pin_mask
    eps = np.where(dielectric, float(eps_r), eps)
    sig = np.where(dielectric, 0.0, sig)
    materials = materials._replace(eps_r=jnp.asarray(eps), sigma=jnp.asarray(sig))
    if realized_entities is not None:
        from rfx.model.coax import coax_stamp_entities
        realized_entities.extend(coax_stamp_entities(
            grid, center=center, height=height, a=a, b=b, outer_radius=shell_outer_radius,
            pin=pin_mask, shell=shell, bore=shell_inner_mask, outer=outer_mask,
            dielectric=dielectric, port_id=port_id))
    return materials, shell_inner_radius, np.asarray(shell | pin_mask)


def stamp_coaxial_short_plane(
    grid: Grid,
    materials,
    *,
    center_xy: tuple[float, float],
    z_index: int,
    outer_radius: float = SMA_OUTER_RADIUS,
):
    """The calibration short (``Gamma = -1``): a PEC disk at one z-plane.

    Returns ``(materials, pec_cell_mask)``. Like :func:`stamp_coaxial_line` the
    disk is reported as cells rather than written as a conductivity, so the
    caller realizes it through the same lattice ownership contract as the rest
    of the conductor; ``materials`` comes back with the disk's permittivity set
    to vacuum and is otherwise unchanged.
    """

    _require_coaxial_aperture(grid, (0, 1), center_xy, outer_radius)
    eps = np.array(materials.eps_r)
    mask = np.zeros(tuple(int(n) for n in (grid.nx, grid.ny, grid.nz)), dtype=bool)
    mask[:, :, int(z_index)] = coax_cross_section(grid, center_xy, outer_radius)
    eps[mask] = 1.0
    if not mask.any():
        raise ValueError(
            "stamp_coaxial_short_plane stamped 0 cells; check geometry/resolution")
    return materials._replace(eps_r=jnp.asarray(eps)), mask


def stamp_coaxial_annular_resistor(
    grid: Grid,
    materials,
    *,
    center_xy: tuple[float, float],
    z_index: int,
    pin_radius: float = SMA_PIN_RADIUS,
    outer_radius: float = SMA_OUTER_RADIUS,
    target_impedance: float,
    shell_inner_radius: float | None = None,
    pec_cell_mask=None,
):
    """Stamp a radial annular resistor (``Γ → 0`` match) at one z-plane.

    Each live Ex and Ey edge between pin and shell at this node plane receives
    ``σ = log(b'/a) / (2π·dz·Z)`` so the radial pin-to-shell resistance matches
    ``target_impedance``. The edge-owned load is not averaged into adjacent
    planes or Ez. Used both for the matched feed termination and a matched DUT.
    The formula is that of the round line; between stairs the same sheet presents another resistance, 32.9 ohm for
    50 ohm of the default radii on 0.4 mm cells. The callers that build a line multiply ``target_impedance`` by the
    ratio of the two, so that their load presents the resistance they were asked for.
    The sheet is a conductance inside the line, not a vacuum cell, so it keeps
    the host permittivity.

    ``pec_cell_mask`` is the conductor mask :func:`stamp_coaxial_line` returns;
    the edges it shorts are skipped. It replaces the old test ``sigma >= PEC_SIGMA/2``,
    which stopped finding the conductor when the conductor stopped being a
    conductivity. Passing nothing falls back to that test, which is correct only
    for a caller that still stamps its conductors into ``sigma``.

    Returns updated materials.
    """

    _require_coaxial_aperture(grid, (0, 1), center_xy,
                             outer_radius if shell_inner_radius is None else shell_inner_radius)
    if not np.isfinite(target_impedance) or target_impedance <= 0.0:
        raise ValueError(f"target_impedance must be positive finite, got {target_impedance}")
    dz = float(grid.dx)
    if shell_inner_radius is None:
        shell_inner_radius = float(outer_radius)
    from rfx.boundaries.pec import realized_pec_edge_masks

    sigma_load = float(np.log(shell_inner_radius / float(pin_radius))) / (
        2.0 * np.pi * dz * float(target_impedance)
    )
    z = int(z_index)
    conductor = (np.asarray(materials.sigma) >= 0.5 * PEC_SIGMA if pec_cell_mask is None
                 else np.asarray(pec_cell_mask, dtype=bool))
    with jax.ensure_compile_time_eval():
        shorted = tuple(np.asarray(edge) for edge in realized_pec_edge_masks(conductor))
    from .coax_mesh import transverse_coordinates
    x = transverse_coordinates(grid, 0, centres=False) - float(center_xy[0])
    y = transverse_coordinates(grid, 1, centres=False) - float(center_xy[1])
    limit = float(shell_inner_radius) ** 2 * (1.0 + 1e-9)
    stamped = 0
    for component, dead, half_x, half_y in (("ex", shorted[0], 0.5 * dz, 0.0),
                                            ("ey", shorted[1], 0.0, 0.5 * dz)):
        inside = (x[:, None] + half_x) ** 2 + (y[None, :] + half_y) ** 2 <= limit
        i, j = np.nonzero(inside & ~dead[:, :, z])
        materials = stamp_lumped_sigma(materials, (i, j, np.full_like(i, z)), sigma_load, component)
        stamped += i.size
    if stamped == 0:
        raise ValueError("stamp_coaxial_annular_resistor stamped 0 cells; check geometry/resolution")
    return materials


def stamp_coaxial_feed_match(
    grid: Grid,
    materials,
    *,
    center_xy: tuple[float, float],
    z_index: int,
    toward_line: int,
    outer_radius: float = SMA_OUTER_RADIUS,
    eps_r: float = PTFE_EPS_R,
):
    """Close the tube behind a feed resistor so that it ends the line matched.

    ``toward_line`` is +1 when the line lies on the resistor's +z side, else
    -1. The pin's stub and its open end behind the resistor hold charge, which
    is a capacitor across the resistor that a finer mesh does not remove. The
    cell layer behind the resistor gets a very large permeability, so no field
    enters, and vacuum permittivity. The resistor's edges then still hold
    ``0.5 / eps_r`` of a cell of line capacitance more than the line's half
    cell; the layer in front gets the same excess of permeability, which keeps
    the ratio of inductance to capacitance that of the line.
    """

    if toward_line not in (-1, 1):
        raise ValueError(f"toward_line must be +1 or -1, got {toward_line!r}")
    bore = coax_cross_section(grid, center_xy, outer_radius)
    front, back = ((int(z_index), int(z_index) - 1) if toward_line > 0
                   else (int(z_index) - 1, int(z_index)))
    eps = np.array(materials.eps_r)
    mu = np.array(np.broadcast_to(np.asarray(materials.mu_r), eps.shape))
    eps[bore, back] = 1.0
    mu[bore, back] = MAGNETIC_WALL_MU_R
    mu[bore, front] = 1.0 + 0.5 / float(eps_r)
    return materials._replace(eps_r=jnp.asarray(eps), mu_r=jnp.asarray(mu, dtype=eps.dtype))


def coaxial_impedance_scale(grid, center_xy, pin_radius, plane_index, shell_inner_radius, pec_cell_mask, eps_r=PTFE_EPS_R):
    """The drawn radii's line impedance over that of the stairs which the mesh makes of them."""
    from types import SimpleNamespace
    from rfx.sources.coaxial_port import coaxial_tem_characteristic_impedance

    section = SimpleNamespace(position=(*center_xy, 0.0), pin_radius=pin_radius)
    ex, ey = _coaxial_tem_edge_profile(grid, section, plane_index, shell_inner_radius, pec_cell_mask)
    return (coaxial_tem_characteristic_impedance(pin_radius, shell_inner_radius, eps_r)
            / coaxial_built_line_impedance(grid, ex, ey, eps_r))


def coax_tube_cells(grid, center_xy, radius, z_lo_index, z_hi_index):
    """The cells within ``radius`` of the axis in the inclusive range of layers."""
    layers = np.arange(grid.shape[2])
    return coax_cross_section(grid, center_xy, radius)[:, :, None] & (layers >= z_lo_index) & (layers <= z_hi_index)


def coax_open_end_cells(grid, center_xy, outer_radius, end_index):
    """The cells below a line's open end at node ``end_index`` that hold its stray field.

    They reach 1.5 outer radii from the centre of the aperture; a reach of 3 moves the end's capacitance by
    -0.23 fF on 0.4 mm cells and by 0.01 fF on 0.45 mm. The line's factor is a measured correction of the end, not
    a law of it, and has no bound on its error. Static solves of a bare end of the default radii in vacuum on 0.5,
    0.45, 0.4, 0.36, 0.33, 0.3, 0.27, 0.25 and 0.2 mm cells give 33.2, 32.5, 31.7, 33.3, 31.9, 31.3, 30.6, 30.4 and
    30.8 fF with it and 36.0, 31.8, 47.6, 40.8, 37.2, 33.4, 33.1, 30.5 and 33.2 fF without it, for 30.1 fF of the
    round end. For radii of 0.45 and 1.9 mm on 0.4 mm it leaves 14 % (29 % without it), and for 0.5 and 2.3 mm on
    0.35 mm it adds an error of 5 % (0.2 % without it).
    In the absorber a cell takes the choice of the last cell before it.
    """
    from .coax_mesh import transverse_coordinates

    def inner(values, axis):
        low, high = (int(getattr(grid, f"pad_{'xyz'[axis]}_{side}")) for side in ("lo", "hi"))
        return np.asarray(values)[np.clip(np.arange(len(values)), low, len(values) - 2 - high)]
    x, y = (inner(transverse_coordinates(grid, a, centres=True), a) - float(center_xy[a]) for a in (0, 1))
    z = inner((np.arange(grid.shape[2]) + 0.5 - int(end_index)) * float(grid.dx), 2)
    distance = x[:, None, None] ** 2 + y[None, :, None] ** 2 + z ** 2
    return (distance <= (1.5 * float(outer_radius)) ** 2) & (np.arange(grid.shape[2]) < int(end_index))


def scale_coaxial_impedance(materials, scale, cells, pec_cell_mask):
    """Multiply the permeability of ``cells`` outside the metal by ``scale`` and divide their permittivity by it.

    The electric field keeps its shape and its speed, and the magnetic field falls by ``scale``: the line has
    the impedance of the drawn radii on every mesh. The loads take the same factor from their caller.
    """
    cells = cells & ~np.asarray(pec_cell_mask, dtype=bool)
    eps = np.array(materials.eps_r)
    mu = np.array(np.broadcast_to(np.asarray(materials.mu_r), eps.shape))
    return materials._replace(eps_r=jnp.asarray(np.where(cells, eps / scale, eps), dtype=eps.dtype),
                              mu_r=jnp.asarray(np.where(cells, mu * scale, mu), dtype=eps.dtype))
