"""Lane admission: a lane solves only the inputs it declares it carries.

A ``Simulation`` is a declaration: materials, conductors, ports, sources,
boundaries, a mesh and observers. Time-stepping lanes run it, and each
one solves only part of it. Until this module each lane listed the inputs it
refused and solved every other one as if it had not been declared: the
graded ``run()`` solved a Kerr block as linear,
a Floquet port on a graded mesh launched nothing. Here each lane lists what
it carries, and :func:`admit` refuses every other declared input before the
first time step.

``DETECTORS`` says, for every input row of the path-disposition table
(``tests/contracts/path_disposition.py``), whether a declaration switches that
input on. A detector reads only the static declaration: it never reads a
traced array, and a value that is traced (a design permittivity, say) counts
as declared. For a setting, on means a value other than the constructor's
default. ``ADMITS`` says which rows each lane admits: the rows whose table
cell on that lane is ``carries`` or ``ignorable``. The table keeps the notes
and the open issues; ``tests/contracts/test_path_disposition.py`` fails when
its cell kinds and ``ADMITS`` disagree.

Each lane calls :func:`admit` at the last point before its kernel, after its
own specific refusals, so those keep their
messages and admission answers only for what they do not name. The lane
checked is the lane that runs; unsupported multi-device sources are refused
before any step.

Owner-only magnetic-field writers supply the right Hx ghost consumed by NTFF.
"""

from __future__ import annotations

import functools
import inspect
import threading
from collections.abc import Callable
from dataclasses import fields, is_dataclass, replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.errors import ConfigurationWarning, RfxRefusal, RfxUnsupported
from rfx.runners._smoothing_admission import refuse_forward_smoothing  # noqa: F401
from rfx.runners._component_admission import admit_component_cells

Row = tuple[str, str]

LANES = ("run_uniform", "run_nonuniform", "run_subgridded", "run_distributed", "run_distributed_nu",
         "fwd_distributed", "fwd_uniform", "fwd_nonuniform", "fwd_distributed_nu")

CALCULATORS = (
    "s_matrix_scan", "mixed_s_matrix", "topology_optimize",
    "waveguide_s_matrix", "coaxial_line_reflection", "coaxial_two_port",
    "coax_msl_transition", "vmap_sweep_batched", "material_fit",
)

CALCULATOR_WORDS = {
    "s_matrix_scan": "lumped/wire S-matrix scan",
    "mixed_s_matrix": "compute_mixed_s_matrix()",
    "topology_optimize": "topology_optimize()",
    "waveguide_s_matrix": "compute_waveguide_s_matrix()",
    "coaxial_line_reflection": "compute_coaxial_line_reflection()",
    "coaxial_two_port": "compute_coaxial_two_port()",
    "coax_msl_transition": "compute_coax_msl_transition()",
    "vmap_sweep_batched": "vmap_material_sweep() batched kernel",
    "material_fit": "differentiable_material_fit()",
}

LANE_WORDS = {
    "run_uniform": "uniform run()",
    "run_nonuniform": "graded run()",
    "run_subgridded": "subgridded run()",
    "run_distributed": "multi-device run(devices=...)",
    "run_distributed_nu": "graded multi-device run(devices=...)",
    "fwd_uniform": "uniform forward()",
    "fwd_nonuniform": "graded forward()",
    "fwd_distributed": "forward(distributed=True)",
    "fwd_distributed_nu": "forward(distributed=True)",
}

SLAB_OWNER_ONLY_H_WRITERS = ("closed_box_tfsf",)


def slab_tfsf_refusal(entry) -> str | None:
    """Return the slab refusal kind for a declaration or realized config."""
    from rfx.sources.tfsf import is_oblique, is_tfsf_2d, is_tfsf_methodB
    if getattr(entry, "face_record", None) is not None:
        kind = "TFSF face_record replay"
    elif is_tfsf_methodB(entry) or (is_oblique(getattr(entry, "angle_deg", 0.))
                                    and getattr(entry, "method", None) == "methodB"):
        kind = "TFSF Method B oblique (is_tfsf_methodB)"
    elif is_tfsf_2d(entry) or is_oblique(getattr(entry, "angle_deg", 0.)):
        kind = "TFSF 2-D Bloch line (is_tfsf_2d)"
    elif getattr(entry, "closed_box", False) and (
        getattr(entry, "theta_deg", 0.) != 0 or getattr(entry, "phi_deg", 0.) != 0
    ):
        kind = "oblique closed-box TFSF (theta_deg or phi_deg != 0)"
    elif not getattr(entry, "closed_box", False):
        kind = "open-slab normal-incidence TFSF (periodic y/z is not on slabs)"
    else:
        return None
    return kind



@functools.cache
def _defaults() -> dict:
    """The defaults of rfx's own ``Simulation`` constructor, read once. Not
    ``type(sim)``'s: a subclass may take ``**kwargs``."""
    from rfx.api import Simulation
    return {name: p.default for name, p in inspect.signature(Simulation.__init__).parameters.items()
            if p.default is not inspect.Parameter.empty}


def _differs(value, default) -> bool:
    """Whether a declared value is not ``default``; a traced value is declared."""
    if value is None or default is None:
        return value is not default
    if is_tracer(value):
        return True
    if isinstance(value, str) or isinstance(default, str):
        return value != default
    return bool(np.any(np.asarray(value) != default))


def _setting(attr: str, arg: str) -> Callable:
    def active(sim) -> bool:
        return _differs(getattr(sim, attr), _defaults()[arg])
    return active


def _placed(sim):
    """The materials the geometry places, PEC excluded."""
    from rfx.model.materials import assembled_as_pec
    for entry in sim._geometry:
        if not assembled_as_pec(sim, entry):
            yield sim._resolve_material(entry.material_name)


def _pec_shapes(sim):
    from rfx.model.materials import assembled_as_pec
    for entry in sim._geometry:
        if assembled_as_pec(sim, entry):
            yield entry.shape


def _wire_lattice(sim):
    """The grid the lanes build, with the node axes and cell sizes the
    assembler classifies a wire against, or None when the mesh is traced."""
    from rfx.geometry.rasterize_grid import (
        cell_sizes_from_nonuniform_grid, cell_sizes_from_uniform_grid,
        coords_from_nonuniform_grid, coords_from_uniform_grid)
    grid = sim._build_realized_grid()
    if hasattr(grid, "dx_arr"):
        coords, sizes = coords_from_nonuniform_grid(grid), cell_sizes_from_nonuniform_grid(grid)
    else:
        coords, sizes = coords_from_uniform_grid(grid), cell_sizes_from_uniform_grid(grid)
    axes = (coords.x, coords.y, coords.z)
    if any(is_tracer(a) for a in (*axes, *sizes)):
        return None
    return grid, axes, sizes


def _pec_kind(sim, shape, lattice) -> str:
    """How the assembler realizes a PEC shape (``classify_pec_entry``): a
    Box with one zero-extent axis is a sheet, anything else but a wire a
    volume. A PolylineWire is judged by the assembler's own rule,
    ``wire_filament_nodes``, after the same conductor continuation, on the
    grid the lanes build."""
    lo, hi = getattr(shape, "corner_lo", None), getattr(shape, "corner_hi", None)
    if lo is not None and hi is not None:
        if not (is_tracer(lo) or is_tracer(hi)) and sum(
                float(a) == float(b) for a, b in zip(lo, hi)) == 1:
            return "pec_sheet"
        return "pec_volume"
    radius = getattr(shape, "radius", None)
    if (getattr(shape, "points", None) is None or radius is None or is_tracer(radius)
            or lattice is None):
        return "pec_volume"
    from rfx.geometry.rasterize_grid import wire_filament_nodes
    from rfx.geometry.smoothing import continued_conductor_shape
    grid, axes, sizes = lattice
    solved = continued_conductor_shape(sim, grid, shape, unextendable=[])
    if getattr(solved, "points", None) is None or getattr(solved, "radius", None) is None:
        return "pec_volume"
    filament = wire_filament_nodes(solved.points, solved.radius, axes, sizes, grid=grid)
    return "pec_wire" if filament is not None else "pec_volume"


def _pec(kind: str) -> Callable:
    def active(sim) -> bool:
        shapes = list(_pec_shapes(sim))
        lattice = _wire_lattice(sim) if any(getattr(s, "points", None) is not None for s in shapes) else None
        return any(_pec_kind(sim, shape, lattice) == kind for shape in shapes)
    return active


def _lorentz_like(pole, *, drude: bool) -> bool:
    omega_0 = pole.omega_0
    if is_tracer(omega_0):
        return not drude
    return (float(omega_0) == 0.0) == drude


def _thin(conductor) -> str:
    if conductor.surface_impedance_f0 is not None:
        return "surface_impedance"
    return "pec_sheet" if conductor.is_pec else "lossy_sheet"


def _soft(port) -> bool:
    from rfx.api._port_kind import is_soft_source

    return is_soft_source(port)


def _declared_drive_groups(sim):
    from rfx._declarations import drive_groups
    return dict(drive_groups(sim, include_passive=True))


def _ports(sim, *, extent: bool | None = None, excite: bool | None = None):
    return [p for p in _declared_drive_groups(sim)["_ports"] if not _soft(p)
            and (extent is None or (p.extent is not None) == extent)
            and (excite is None or bool(p.excite) == excite)]


def _series_with_inductor(element) -> bool:
    return element.topology == "series" and _differs(element.L, 0.0)


def _absorber(sim) -> bool:
    return sim._cpml_layers > 0


def _faces(sim) -> dict:
    return {f"{axis}_{side}": token for axis, side, token in sim._boundary_spec.faces()}


def _absorbing_lid(sim) -> bool:
    """A closed PEC box whose one absorbing face is a z face, opposite a PEC z face."""
    faces = _faces(sim)
    z = {faces["z_lo"], faces["z_hi"]}
    return (_absorber(sim) and all(faces[f] == "pec" for f in ("x_lo", "x_hi", "y_lo", "y_hi"))
            and "pec" in z and "cpml" in z)


def _guarded_lid(sim, grid) -> bool:
    """Whether production subgrid validation accepts this box's absorber: the
    refined slab touches a PEC z face, the opposite z face may absorb, the
    x/y faces are closed PEC, and the slab stays clear of the absorber. The
    validator's own checks decide, from the coarse grid the subgridded lane
    builds."""
    refinement = sim._refinement
    if refinement is None or sim._uses_nonuniform_mesh:
        return False
    from rfx.subgridding.validation import (
        _guarded_boundary_production_allowed, _one_sided_physical_z_boundary,
        _slab_overlaps_absorber, build_subgrid_region)
    grid = sim._build_grid() if grid is None else grid
    region = build_subgrid_region(sim, grid)
    if region is None:
        return False
    return (bool(_guarded_boundary_production_allowed(
                sim, grid, _one_sided_physical_z_boundary(sim, region, grid),
                refinement.get("xy_margin")))
            and not _slab_overlaps_absorber(sim, region, grid))


_RELAXED_DROPS = (("_materials", "debye"), ("_materials", "lorentz"),
                  ("_materials", "drude"), ("_materials", "kerr"),
                  ("_lumped_rlc", "R"), ("_lumped_rlc", "series_RL"))


def _relaxed_validation(sim) -> bool:
    refinement = sim._refinement
    if refinement is None or refinement.get("validation", "production") == "production":
        return False
    return any(DETECTORS[row](sim) for row in _RELAXED_DROPS)


def _s_matrix_ports(sim) -> bool:
    """run()'s lumped/wire S-matrix comes from the scan driver
    (``_forward_from_materials``) for one lumped port or two wire ports."""
    return bool(_ports(sim, extent=False)) or len(_ports(sim, extent=True)) >= 2



DETECTORS: dict[Row, Callable] = {
    ("_freq_max", ""): lambda sim: True,
    ("_domain", ""): lambda sim: True,
    ("_dx", ""): _setting("_dx", "dx"),
    ("_dt_pin", ""): _setting("_dt_pin", "dt"),
    ("_dt_min_cell", ""): _setting("_dt_min_cell", "dt_min_cell"),
    ("_nominal_profiles", ""): _setting("_nominal_profiles", "nominal_profiles"),
    ("_precision", ""): _setting("_precision", "precision"),
    ("_solver", ""): _setting("_solver", "solver"),
    ("_stencil_order", ""): _setting("_stencil_order", "stencil_order"),
    ("_mode", ""): _setting("_mode", "mode"),
    ("_materials", "eps"): lambda sim: any(_differs(m.eps_r, 1.0) for m in _placed(sim)),
    ("_materials", "sigma"): lambda sim: any(_differs(m.sigma, 0.0) for m in _placed(sim)),
    ("_materials", "mu"): lambda sim: any(_differs(m.mu_r, 1.0) for m in _placed(sim)),
    ("_materials", "debye"): lambda sim: any(m.debye_poles for m in _placed(sim)),
    ("_materials", "lorentz"): lambda sim: any(
        _lorentz_like(p, drude=False) for m in _placed(sim) for p in (m.lorentz_poles or ())),
    ("_materials", "drude"): lambda sim: any(
        _lorentz_like(p, drude=True) for m in _placed(sim) for p in (m.lorentz_poles or ())),
    ("_materials", "kerr"): lambda sim: any(_differs(m.chi3, 0.0) for m in _placed(sim)),
    ("_geometry", "pec_volume"): _pec("pec_volume"),
    ("_geometry", "pec_sheet"): _pec("pec_sheet"),
    ("_geometry", "pec_wire"): _pec("pec_wire"),
    ("_thin_conductors", "lossy_sheet"): lambda sim: any(
        _thin(c) == "lossy_sheet" for c in sim._thin_conductors),
    ("_thin_conductors", "pec_sheet"): lambda sim: any(
        _thin(c) == "pec_sheet" for c in sim._thin_conductors),
    ("_thin_conductors", "surface_impedance"): lambda sim: any(
        _thin(c) == "surface_impedance" for c in sim._thin_conductors),
    ("_pinned_sheets", "pec_sheet"): lambda sim: bool(sim._pinned_sheets),
    ("_ports", "source"): lambda sim: any(_soft(p) for p in _declared_drive_groups(sim)["_ports"]),
    ("_ports", "amplitude_kind"): lambda sim: any(
        _soft(p) and p.amplitude_kind == "current" for p in _declared_drive_groups(sim)["_ports"]),
    ("_ports", "lumped_port"): lambda sim: bool(_ports(sim, extent=False, excite=True)),
    ("_ports", "passive_port"): lambda sim: bool(_ports(sim, excite=False)),
    ("_ports", "wire_port"): lambda sim: bool(_ports(sim, extent=True)),
    ("_msl_ports", "msl_port"): lambda sim: bool(_declared_drive_groups(sim)["_msl_ports"]),
    ("_waveguide_ports", "waveguide_port"): lambda sim: bool(_declared_drive_groups(sim)["_waveguide_ports"]),
    ("_waveguide_ports", "n_modes"): lambda sim: any(
        p.n_modes > 1 for p in _declared_drive_groups(sim)["_waveguide_ports"]),
    ("_coaxial_ports", "coax_port"): lambda sim: bool(_declared_drive_groups(sim)["_coaxial_ports"]),
    ("_floquet_ports", "floquet_port"): lambda sim: bool(_declared_drive_groups(sim)["_floquet_ports"]),
    ("_floquet_ports", "scan_angle"): lambda sim: any(
        _differs(p.scan_theta, 0.0) for p in _declared_drive_groups(sim)["_floquet_ports"]),
    ("_lumped_rlc", "R"): lambda sim: any(
        not _series_with_inductor(e) for e in sim._lumped_rlc),
    ("_lumped_rlc", "series_RL"): lambda sim: any(
        _series_with_inductor(e) for e in sim._lumped_rlc),
    ("_tfsf", "plane_wave"): lambda sim: bool(_declared_drive_groups(sim)["_tfsf"]) and not sim._tfsf.closed_box,
    ("_tfsf", "closed_box"): lambda sim: bool(_declared_drive_groups(sim)["_tfsf"]) and sim._tfsf.closed_box,
    ("_refinement", "slab"): lambda sim: sim._refinement is not None,
    ("_refinement", "relaxed_validation"): _relaxed_validation,
    ("_boundary", "cpml"): lambda sim: sim._boundary == "cpml" and _absorber(sim),
    ("_pec_faces", "pec_face"): lambda sim: bool(sim._pec_faces) and _absorber(sim),
    ("_boundary_spec", "pmc_face"): lambda sim: bool(sim._boundary_spec.pmc_faces()),
    ("_boundary_spec", "conformal"): lambda sim: bool(sim._boundary_spec.conformal_faces()),
    ("_boundary_spec", "conformal_s_matrix"): lambda sim: (
        bool(sim._boundary_spec.conformal_faces()) and _s_matrix_ports(sim)),
    ("_boundary_spec", "absorbing_lid"): _absorbing_lid,
    ("_periodic_axes", "periodic"): lambda sim: bool(sim._periodic_axes),
    ("_cpml_layers", "layers"): _absorber,
    ("_cpml_kappa_max", "kappa"): lambda sim: _absorber(sim) and _differs(
        sim._cpml_kappa_max, _defaults()["cpml_kappa_max"]),
    ("_interface_eps", "dual_average"): _setting("_interface_eps", "interface_eps"),
    ("_dx_profile", "graded"): lambda sim: sim._dx_profile is not None,
    ("_dy_profile", "graded"): lambda sim: sim._dy_profile is not None,
    ("_dz_profile", "graded"): lambda sim: sim._dz_profile is not None,
    ("_probes", "probe"): lambda sim: bool(sim._probes),
    ("_dft_planes", "dft_plane"): lambda sim: bool(sim._dft_planes),
    ("_energy_windows", "energy"): lambda sim: bool(getattr(sim, "_energy_windows", ())),
    ("_flux_monitors", "flux"): lambda sim: bool(sim._flux_monitors),
    ("_ntff", "ntff_box"): lambda sim: sim._ntff is not None,
    ("_current_moments", "block_moments"): lambda sim: sim._current_moments is not None,
}

ROW_WORDS: dict[Row, str] = {
    ("_freq_max", ""): "freq_max",
    ("_domain", ""): "the domain",
    ("_dx", ""): "an explicit dx",
    ("_dt_pin", ""): "a pinned time step (dt=)",
    ("_dt_min_cell", ""): "dt_min_cell=",
    ("_nominal_profiles", ""): "nominal_profiles=",
    ("_precision", ""): "a precision other than 'float32'",
    ("_solver", ""): "solver",
    ("_stencil_order", ""): "stencil_order=4",
    ("_mode", ""): "a 2-D mode (mode='2d_tmz' or '2d_tez')",
    ("_materials", "eps"): "a dielectric (eps_r != 1)",
    ("_materials", "sigma"): "a conductive material (sigma > 0)",
    ("_materials", "mu"): "a magnetic material (mu_r != 1)",
    ("_materials", "debye"): "a Debye pole",
    ("_materials", "lorentz"): "a Lorentz pole",
    ("_materials", "drude"): "a Drude pole",
    ("_materials", "kerr"): "a Kerr χ³ material (chi3 != 0)",
    ("_geometry", "pec_volume"): "a PEC volume",
    ("_geometry", "pec_sheet"): "a PEC sheet (a zero-thickness PEC Box)",
    ("_geometry", "pec_wire"): "a sub-cell PEC wire (PolylineWire)",
    ("_thin_conductors", "lossy_sheet"): "a lossy thin conductor (add_thin_conductor)",
    ("_thin_conductors", "pec_sheet"): "a PEC thin conductor (add_thin_conductor)",
    ("_thin_conductors", "surface_impedance"): "a surface-impedance sheet (surface_impedance_f0)",
    ("_pinned_sheets", "pec_sheet"): "a pinned sheet (add_pinned_sheet)",
    ("_ports", "source"): "a soft source (add_source)",
    ("_ports", "amplitude_kind"): "a soft source with amplitude_kind='current'",
    ("_ports", "lumped_port"): "a driven lumped port (add_port)",
    ("_ports", "passive_port"): "a passive port (add_port(excite=False))",
    ("_ports", "wire_port"): "a wire port (add_port(extent=...))",
    ("_msl_ports", "msl_port"): "a microstrip port (add_msl_port)",
    ("_waveguide_ports", "waveguide_port"): "a waveguide port (add_waveguide_port)",
    ("_waveguide_ports", "n_modes"): "a waveguide port with several modes (add_waveguide_port(n_modes>1))",
    ("_coaxial_ports", "coax_port"): "a coaxial port (add_coaxial_port)",
    ("_floquet_ports", "floquet_port"): "a Floquet port (add_floquet_port)",
    ("_floquet_ports", "scan_angle"): "a Floquet port scanned off normal (scan_theta != 0)",
    ("_lumped_rlc", "R"): "a lumped RLC element (add_lumped_rlc)",
    ("_lumped_rlc", "series_RL"): "a series lumped RLC element with an inductance",
    ("_tfsf", "plane_wave"): "a TFSF plane-wave source (add_tfsf_source)",
    ("_tfsf", "closed_box"): "a TFSF plane-wave source (add_tfsf_source)",
    ("_refinement", "slab"): "a subgrid refinement (add_refinement)",
    ("_refinement", "relaxed_validation"): (
        "validation='research'/'off' with a dispersive pole, Kerr χ³ or a lumped RLC element"),
    ("_boundary", "cpml"): "a CPML absorber",
    ("_pec_faces", "pec_face"): "PEC faces on an absorbing box",
    ("_boundary_spec", "pmc_face"): "a PMC (magnetic wall) face",
    ("_boundary_spec", "conformal"): "Boundary(conformal=True) or conformal_pec=True",
    ("_boundary_spec", "conformal_s_matrix"): (
        "Boundary(conformal=True) or conformal_pec=True with a lumped/wire S-matrix"),
    ("_boundary_spec", "absorbing_lid"): "an absorbing z lid on a closed PEC box",
    ("_periodic_axes", "periodic"): "a periodic axis",
    ("_cpml_layers", "layers"): "an absorber thickness (cpml_layers)",
    ("_cpml_kappa_max", "kappa"): "cpml_kappa_max != 1",
    ("_interface_eps", "dual_average"): "interface_eps='dual_average'",
    ("_dx_profile", "graded"): "a dx_profile (graded x mesh)",
    ("_dy_profile", "graded"): "a dy_profile (graded y mesh)",
    ("_dz_profile", "graded"): "a dz_profile (graded z mesh)",
    ("_probes", "probe"): "a point probe",
    ("_dft_planes", "dft_plane"): "a DFT plane probe",
    ("_energy_windows", "energy"): "energy_windows",
    ("_flux_monitors", "flux"): "a flux monitor",
    ("_ntff", "ntff_box"): "an NTFF box",
    ("_current_moments", "block_moments"): "a current-moment monitor",
}



_DISTRIBUTED_NU = frozenset({"run_distributed_nu", "fwd_distributed_nu"})
_ALL = frozenset(LANES)
_OTHER_RUNNERS = _ALL - _DISTRIBUTED_NU
_GRADED = frozenset({"run_nonuniform", "fwd_nonuniform"}) | _DISTRIBUTED_NU
_UNIFORM_YEE = frozenset({"run_uniform", "fwd_uniform"})
_MESH_PINNED = _GRADED
_NO_SHEETS = _OTHER_RUNNERS - {"run_subgridded", "run_distributed"}
_PEC_EDGES = _NO_SHEETS | {"run_distributed"} | _DISTRIBUTED_NU

_ADMITTED_ON: dict[Row, frozenset] = {
    ("_solver", ""): frozenset(),
    ("_freq_max", ""): _OTHER_RUNNERS,
    ("_domain", ""): _OTHER_RUNNERS,
    ("_dx", ""): _OTHER_RUNNERS,
    ("_dt_pin", ""): _MESH_PINNED - _DISTRIBUTED_NU,
    ("_dt_min_cell", ""): _MESH_PINNED - _DISTRIBUTED_NU,
    ("_nominal_profiles", ""): _MESH_PINNED - _DISTRIBUTED_NU,
    ("_precision", ""): _UNIFORM_YEE,
    ("_stencil_order", ""): _UNIFORM_YEE,
    ("_mode", ""): _UNIFORM_YEE,
    ("_materials", "eps"): _OTHER_RUNNERS,
    ("_materials", "sigma"): _OTHER_RUNNERS,
    ("_materials", "mu"): _OTHER_RUNNERS,
    ("_materials", "debye"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_materials", "lorentz"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_materials", "drude"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_materials", "kerr"): _UNIFORM_YEE,
    ("_geometry", "pec_volume"): _OTHER_RUNNERS,
    ("_geometry", "pec_sheet"): _PEC_EDGES,
    ("_geometry", "pec_wire"): _PEC_EDGES,
    ("_thin_conductors", "lossy_sheet"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_thin_conductors", "pec_sheet"): _PEC_EDGES,
    ("_thin_conductors", "surface_impedance"): _NO_SHEETS | {"run_distributed"} | _DISTRIBUTED_NU,
    ("_pinned_sheets", "pec_sheet"): _PEC_EDGES,
    ("_ports", "source"): _OTHER_RUNNERS,
    ("_ports", "amplitude_kind"): _OTHER_RUNNERS,
    ("_ports", "lumped_port"): _OTHER_RUNNERS,
    ("_ports", "passive_port"): _OTHER_RUNNERS,
    ("_ports", "wire_port"): _OTHER_RUNNERS,
    ("_msl_ports", "msl_port"): _NO_SHEETS | {"run_distributed"},
    ("_waveguide_ports", "waveguide_port"): _NO_SHEETS - {"fwd_distributed"},
    ("_waveguide_ports", "n_modes"): frozenset(),
    ("_coaxial_ports", "coax_port"): frozenset({"run_uniform", "fwd_uniform", "run_nonuniform", "fwd_nonuniform"}),
    ("_floquet_ports", "floquet_port"): _UNIFORM_YEE,
    ("_floquet_ports", "scan_angle"): frozenset(),
    ("_lumped_rlc", "R"): _NO_SHEETS | {"run_distributed", "fwd_distributed"},
    ("_lumped_rlc", "series_RL"): _NO_SHEETS | {"run_distributed", "fwd_distributed"},
    ("_tfsf", "plane_wave"): frozenset({"run_uniform", "run_nonuniform", "fwd_uniform", "fwd_nonuniform"}),
    ("_tfsf", "closed_box"): frozenset({"run_uniform", "fwd_uniform"}),
    ("_refinement", "slab"): frozenset(),
    ("_refinement", "relaxed_validation"): frozenset(),
    ("_boundary", "cpml"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_pec_faces", "pec_face"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_boundary_spec", "pmc_face"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_boundary_spec", "conformal"): _UNIFORM_YEE,
    ("_boundary_spec", "conformal_s_matrix"): _UNIFORM_YEE,
    ("_boundary_spec", "absorbing_lid"): _OTHER_RUNNERS,
    ("_periodic_axes", "periodic"): _UNIFORM_YEE | {"run_nonuniform", "fwd_nonuniform"},
    ("_cpml_layers", "layers"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_cpml_kappa_max", "kappa"): frozenset({"run_uniform", "run_distributed", "fwd_uniform"}),
    ("_interface_eps", "dual_average"): frozenset({"run_nonuniform", "fwd_nonuniform"}),
    ("_dx_profile", "graded"): _MESH_PINNED - _DISTRIBUTED_NU,
    ("_dy_profile", "graded"): _MESH_PINNED - _DISTRIBUTED_NU,
    ("_dz_profile", "graded"): _MESH_PINNED - _DISTRIBUTED_NU,
    ("_probes", "probe"): _OTHER_RUNNERS,
    ("_dft_planes", "dft_plane"): _NO_SHEETS | {"run_distributed"},
    ("_energy_windows", "energy"): _NO_SHEETS | (frozenset(CALCULATORS) - {"topology_optimize"}),
    ("_flux_monitors", "flux"): _NO_SHEETS | {"run_distributed"},
    ("_ntff", "ntff_box"): _OTHER_RUNNERS - {"run_subgridded"},
    ("_current_moments", "block_moments"): _NO_SHEETS | {"run_distributed"},
}

_DISTRIBUTED_NU_ROWS = frozenset({
    ("_msl_ports", "msl_port"),
    ('_lumped_rlc', 'R'),
    ('_lumped_rlc', 'series_RL'),
    ('_dft_planes', 'dft_plane'),
    ('_flux_monitors', 'flux'),
    ('_ntff', 'ntff_box'),
    ('_current_moments', 'block_moments'),
    ('_boundary_spec', 'pmc_face'),
    ('_boundary', 'cpml'),
    ('_boundary_spec', 'absorbing_lid'),
    ('_cpml_layers', 'layers'),
    ('_domain', ''),
    ('_dt_min_cell', ''),
    ('_dt_pin', ''),
    ('_nominal_profiles', ''),
    ('_dx', ''),
    ('_dx_profile', 'graded'),
    ('_dy_profile', 'graded'),
    ('_dz_profile', 'graded'),
    ('_freq_max', ''),
    ('_geometry', 'pec_volume'),
    ('_geometry', 'pec_sheet'),
    ('_geometry', 'pec_wire'),
    ('_thin_conductors', 'pec_sheet'),
    ('_pinned_sheets', 'pec_sheet'),
    ('_materials', 'debye'),
    ('_materials', 'drude'),
    ('_materials', 'eps'),
    ('_materials', 'lorentz'),
    ('_materials', 'mu'),
    ('_materials', 'sigma'),
    ('_pec_faces', 'pec_face'),
    ('_ports', 'amplitude_kind'),
    ('_ports', 'source'),
    ('_ports', 'lumped_port'),
    ('_ports', 'wire_port'),
    ('_ports', 'passive_port'),
    ('_probes', 'probe'),
    ('_thin_conductors', 'lossy_sheet'),
})
for _row in _DISTRIBUTED_NU_ROWS:
    _ADMITTED_ON[_row] = _ADMITTED_ON[_row] | _DISTRIBUTED_NU


NTFF_UNFORMED_LANES = frozenset({"waveguide_s_matrix", "material_fit"})

for _row in (
    ("_freq_max", ""), ("_domain", ""), ("_dx", ""),
    ("_precision", ""), ("_mode", ""),
    ("_materials", "eps"), ("_materials", "sigma"), ("_materials", "mu"),
    ("_materials", "debye"), ("_materials", "lorentz"), ("_materials", "drude"),
    ("_geometry", "pec_volume"), ("_geometry", "pec_sheet"), ("_geometry", "pec_wire"),
    ("_thin_conductors", "lossy_sheet"), ("_thin_conductors", "pec_sheet"),
    ("_thin_conductors", "surface_impedance"), ("_pinned_sheets", "pec_sheet"),
    ("_waveguide_ports", "waveguide_port"), ("_waveguide_ports", "n_modes"),
    ("_boundary", "cpml"), ("_pec_faces", "pec_face"),
    ("_boundary_spec", "conformal"),
    ("_boundary_spec", "absorbing_lid"),
    ("_cpml_layers", "layers"), ("_cpml_kappa_max", "kappa"),
    ("_dx_profile", "graded"), ("_dy_profile", "graded"), ("_dz_profile", "graded"),
    ("_probes", "probe"), ("_dft_planes", "dft_plane"),
    ("_flux_monitors", "flux"), ("_ntff", "ntff_box"),
    ("_current_moments", "block_moments"),
):
    _ADMITTED_ON[_row] = _ADMITTED_ON[_row] | {"waveguide_s_matrix"}


_CALCULATOR_ROWS = {
    's_matrix_scan': (
        ('_freq_max', ''),
        ('_domain', ''),
        ('_dx', ''),
        ('_precision', ''),
        ('_stencil_order', ''),
        ('_mode', ''),
        ('_materials', 'eps'),
        ('_materials', 'sigma'),
        ('_materials', 'mu'),
        ('_materials', 'debye'),
        ('_materials', 'lorentz'),
        ('_materials', 'drude'),
        ('_geometry', 'pec_volume'),
        ('_geometry', 'pec_sheet'),
        ('_geometry', 'pec_wire'),
        ('_thin_conductors', 'lossy_sheet'),
        ('_thin_conductors', 'pec_sheet'),
        ('_thin_conductors', 'surface_impedance'),
        ('_pinned_sheets', 'pec_sheet'),
        ('_ports', 'source'),
        ('_ports', 'amplitude_kind'),
        ('_ports', 'lumped_port'),
        ('_ports', 'passive_port'),
        ('_ports', 'wire_port'),
        ('_msl_ports', 'msl_port'),
        ('_waveguide_ports', 'waveguide_port'),
        ('_floquet_ports', 'floquet_port'),
        ('_lumped_rlc', 'R'),
        ('_lumped_rlc', 'series_RL'),
        ('_tfsf', 'plane_wave'),
        ('_tfsf', 'closed_box'),
        ('_boundary', 'cpml'),
        ('_pec_faces', 'pec_face'),
        ('_boundary_spec', 'pmc_face'),
        ('_boundary_spec', 'conformal'),
        ('_boundary_spec', 'conformal_s_matrix'),
        ('_boundary_spec', 'absorbing_lid'),
        ('_periodic_axes', 'periodic'),
        ('_cpml_layers', 'layers'),
        ('_cpml_kappa_max', 'kappa'),
        ('_dx_profile', 'graded'), ('_dy_profile', 'graded'), ('_dz_profile', 'graded'),
        ('_probes', 'probe'), ('_dft_planes', 'dft_plane'), ('_flux_monitors', 'flux'),
        ('_ntff', 'ntff_box'), ('_current_moments', 'block_moments'),
    ),
    'mixed_s_matrix': (
        ('_freq_max', ''),
        ('_domain', ''),
        ('_dx', ''),
        ('_precision', ''),
        ('_stencil_order', ''),
        ('_mode', ''),
        ('_materials', 'eps'),
        ('_materials', 'sigma'),
        ('_materials', 'mu'),
        ('_materials', 'debye'),
        ('_materials', 'lorentz'),
        ('_materials', 'drude'),
        ('_geometry', 'pec_volume'),
        ('_geometry', 'pec_sheet'),
        ('_geometry', 'pec_wire'),
        ('_thin_conductors', 'lossy_sheet'),
        ('_thin_conductors', 'pec_sheet'),
        ('_pinned_sheets', 'pec_sheet'),
        ('_ports', 'lumped_port'),
        ('_ports', 'passive_port'),
        ('_ports', 'wire_port'),
        ('_msl_ports', 'msl_port'),
        ('_lumped_rlc', 'R'),
        ('_lumped_rlc', 'series_RL'),
        ('_boundary', 'cpml'),
        ('_pec_faces', 'pec_face'),
        ('_boundary_spec', 'pmc_face'),
        ('_boundary_spec', 'absorbing_lid'),
        ('_periodic_axes', 'periodic'),
        ('_cpml_layers', 'layers'),
        ('_cpml_kappa_max', 'kappa'),
        ('_probes', 'probe'),
        ('_dft_planes', 'dft_plane'),
        ('_flux_monitors', 'flux'),
        ('_ntff', 'ntff_box'),
        ('_current_moments', 'block_moments'),
    ),
    'topology_optimize': (
        ('_freq_max', ''),
        ('_domain', ''),
        ('_dx', ''),
        ('_solver', ''),
        ('_precision', ''),
        ('_stencil_order', ''),
        ('_mode', ''),
        ('_materials', 'eps'),
        ('_materials', 'sigma'),
        ('_materials', 'mu'),
        ('_materials', 'debye'),
        ('_materials', 'lorentz'),
        ('_materials', 'drude'),
        ('_geometry', 'pec_volume'),
        ('_geometry', 'pec_sheet'),
        ('_geometry', 'pec_wire'),
        ('_thin_conductors', 'lossy_sheet'),
        ('_thin_conductors', 'pec_sheet'),
        ('_pinned_sheets', 'pec_sheet'),
        ('_ports', 'source'),
        ('_ports', 'amplitude_kind'),
        ('_ports', 'lumped_port'),
        ('_ports', 'passive_port'),
        ('_ports', 'wire_port'),
        ('_msl_ports', 'msl_port'),
        ('_waveguide_ports', 'waveguide_port'),
        ('_floquet_ports', 'floquet_port'),
        ('_lumped_rlc', 'R'),
        ('_lumped_rlc', 'series_RL'),
        ('_tfsf', 'plane_wave'),
        ('_tfsf', 'closed_box'),
        ('_boundary', 'cpml'),
        ('_pec_faces', 'pec_face'),
        ('_boundary_spec', 'pmc_face'),
        ('_boundary_spec', 'absorbing_lid'),
        ('_periodic_axes', 'periodic'),
        ('_cpml_layers', 'layers'),
        ('_cpml_kappa_max', 'kappa'),
        ('_probes', 'probe'),
        ('_dft_planes', 'dft_plane'),
        ('_flux_monitors', 'flux'),
        ('_ntff', 'ntff_box'),
        ('_current_moments', 'block_moments'),
    ),
    'coaxial_line_reflection': (
        ('_freq_max', ''),
        ('_domain', ''),
        ('_dx', ''),
        ('_coaxial_ports', 'coax_port'),
        ('_boundary', 'cpml'),
        ('_cpml_layers', 'layers'),
        ('_cpml_kappa_max', 'kappa'),
        ('_current_moments', 'block_moments'),
    ),
    'coaxial_two_port': (
        ('_freq_max', ''),
        ('_domain', ''),
        ('_dx', ''),
        ('_coaxial_ports', 'coax_port'),
        ('_boundary', 'cpml'),
        ('_cpml_layers', 'layers'),
        ('_cpml_kappa_max', 'kappa'),
        ('_current_moments', 'block_moments'),
    ),
    'coax_msl_transition': (
        ('_freq_max', ''),
        ('_domain', ''),
        ('_dx', ''),
        ('_materials', 'eps'),
        ('_materials', 'sigma'),
        ('_materials', 'mu'),
        ('_geometry', 'pec_volume'),
        ('_geometry', 'pec_sheet'),
        ('_geometry', 'pec_wire'),
        ('_thin_conductors', 'lossy_sheet'),
        ('_thin_conductors', 'pec_sheet'),
        ('_pinned_sheets', 'pec_sheet'),
        ('_coaxial_ports', 'coax_port'),
        ('_msl_ports', 'msl_port'),
        ('_boundary', 'cpml'),
        ('_cpml_layers', 'layers'),
        ('_cpml_kappa_max', 'kappa'),
        ('_current_moments', 'block_moments'),
    ),
    'vmap_sweep_batched': (
        ('_freq_max', ''),
        ('_domain', ''),
        ('_dx', ''),
        ('_mode', ''),
        ('_materials', 'eps'),
        ('_materials', 'sigma'),
        ('_materials', 'mu'),
        ('_geometry', 'pec_volume'),
        ('_geometry', 'pec_sheet'),
        ('_geometry', 'pec_wire'),
        ('_thin_conductors', 'lossy_sheet'),
        ('_thin_conductors', 'pec_sheet'),
        ('_pinned_sheets', 'pec_sheet'),
        ('_ports', 'source'),
        ('_ports', 'amplitude_kind'),
        ('_boundary', 'cpml'),
        ('_pec_faces', 'pec_face'),
        ('_boundary_spec', 'absorbing_lid'),
        ('_periodic_axes', 'periodic'),
        ('_cpml_layers', 'layers'),
        ('_cpml_kappa_max', 'kappa'),
        ('_probes', 'probe'),
        ('_dft_planes', 'dft_plane'),
    ),
    'material_fit': (
        ('_freq_max', ''),
        ('_domain', ''),
        ('_dx', ''),
        ('_mode', ''),
        ('_materials', 'eps'),
        ('_materials', 'sigma'),
        ('_materials', 'mu'),
        ('_materials', 'debye'),
        ('_materials', 'lorentz'),
        ('_materials', 'drude'),
        ('_geometry', 'pec_volume'),
        ('_geometry', 'pec_sheet'),
        ('_geometry', 'pec_wire'),
        ('_thin_conductors', 'lossy_sheet'),
        ('_thin_conductors', 'pec_sheet'),
        ('_pinned_sheets', 'pec_sheet'),
        ('_ports', 'lumped_port'),
        ('_boundary', 'cpml'),
        ('_pec_faces', 'pec_face'),
        ('_boundary_spec', 'pmc_face'),
        ('_boundary_spec', 'absorbing_lid'),
        ('_cpml_layers', 'layers'),
        ('_cpml_kappa_max', 'kappa'),
        ('_periodic_axes', 'periodic'),
        ('_probes', 'probe'),
        ('_dft_planes', 'dft_plane'),
        ('_flux_monitors', 'flux'),
        ('_ntff', 'ntff_box'),
        ('_current_moments', 'block_moments'),
    ),
}
for _calculator, _rows in _CALCULATOR_ROWS.items():
    for _row in _rows:
        _ADMITTED_ON[_row] = _ADMITTED_ON[_row] | {_calculator}

for _kind in ("plane_wave", "closed_box"):
    _entry = SimpleNamespace(closed_box=_kind == "closed_box", angle_deg=0.,
                             theta_deg=0., phi_deg=0., face_record=None)
    if slab_tfsf_refusal(_entry) is None:
        _row = ("_tfsf", _kind)
        _ADMITTED_ON[_row] = _ADMITTED_ON[_row] | {"run_distributed"}

for _row, _lanes in _ADMITTED_ON.items():
    _ADMITTED_ON[_row] = (_lanes - {"fwd_distributed"}) | (
        {"fwd_distributed"} if "run_distributed" in _lanes else set())

ADMITS: dict[str, frozenset] = {
    lane: frozenset(row for row, lanes in _ADMITTED_ON.items() if lane in lanes)
    for lane in LANES + CALCULATORS
}


FLOOR_VALUE = "cut_cell_floor"
FLOOR_LANES = frozenset({"run_uniform", "waveguide_s_matrix"})


def admit_conformal_floor(sim, lane, conformal=None, *, smoothing=False, grid=None):
    """Resolve the wall option and keep a uniform pin with its operand declaration."""
    from rfx.model.smoothing_admission import admit_option_word
    conformal = admit_option_word("conformal_pec", conformal)
    admit_option_word("subpixel_smoothing", smoothing)
    floor = conformal == FLOOR_VALUE
    if grid is not None:
        from rfx.model.graded_grid import NonUniformGrid
        graded = isinstance(grid, NonUniformGrid)
    else:
        mesh = sim.__dict__.get("_frozen_mesh") or sim._declared_mesh
        graded = (any(mesh[name] is not None for name in
                      ("_dx_profile", "_dy_profile", "_dz_profile"))
                  if mesh["_dx"] is not None else sim._uses_nonuniform_mesh)
    uniform_pin = not graded and sim._dt_pin is not None
    if floor and (lane not in FLOOR_LANES or graded
                  or sim._solver != "yee" or sim._refinement is not None
                  or smoothing in ("kottke_pec", "full_tensor") or sim._stencil_order != 2):
        raise RfxUnsupported(
            f'conformal_pec="cut_cell_floor" is not implemented on {lane} '
            f'with subpixel_smoothing={smoothing!r}; use uniform single-device Yee, stencil_order=2')
    if uniform_pin and (not floor or lane not in FLOOR_LANES):
        raise RfxUnsupported(
            'a uniform dt= pin requires run(conformal_pec="cut_cell_floor"); '
            f'{lane} does not carry this declaration')
    if floor:
        grid = sim._build_grid() if grid is None else grid
        if sim._dt_pin is None:
            from rfx.grid import Grid
            ordinary = Grid.courant_dt(grid.dx, 2 if grid.is_2d else 3)
            raise RfxUnsupported(
                'conformal_pec="cut_cell_floor" requires an explicit uniform pin: '
                f'dt=0.5 * Grid.courant_dt ({0.5 * ordinary!r} s) or '
                f'dt=0.25 * Grid.courant_dt ({0.25 * ordinary!r} s)')
    return bool(sim._boundary_spec.conformal_faces()) if conformal is None else conformal


def resolve_run_conformal(sim, conformal_pec, devices, smoothing):
    """Admit run geometry options before preflight classifies PEC materials."""
    from rfx.model.smoothing_admission import admit_full_tensor
    admit_full_tensor(sim, smoothing, devices=devices)
    lane = ("run_distributed" if devices is not None and len(devices) > 1 else
            "run_subgridded" if sim._refinement is not None else
            "run_nonuniform" if sim._uses_nonuniform_mesh else "run_uniform")
    return admit_conformal_floor(sim, lane, conformal_pec, smoothing=smoothing)


def _conformal_requested(sim, run_args) -> bool:
    conformal = run_args.get("conformal_pec")
    if conformal is None:
        return bool(sim._boundary_spec.conformal_faces())
    return bool(conformal) and sim._has_pec_to_conform()


def _conformal_s_matrix_requested(sim, run_args) -> bool:
    return bool(_conformal_requested(sim, run_args) and _s_matrix_ports(sim)
                and run_args.get("compute_s_params") is not False)


CALL_GATES: dict[Row, Callable] = {
    ("_boundary_spec", "conformal"): _conformal_requested,
    ("_boundary_spec", "conformal_s_matrix"): _conformal_s_matrix_requested,
}




_LID_ROWS = (("_boundary", "cpml"), ("_pec_faces", "pec_face"),
             ("_cpml_layers", "layers"), ("_cpml_kappa_max", "kappa"))


def _waveguide_profiled(sim, grid) -> bool:
    """Only the graded waveguide builder passes the declared dt controls."""
    return any(getattr(sim, attr) is not None
               for attr in ("_dx_profile", "_dy_profile", "_dz_profile"))




def _subgrid_opted_in(sim) -> bool:
    """Whether the refinement opts in to the subgridded lane (
    validation='research' or 'off')."""
    ref = sim._refinement
    return ref is not None and ref.get("validation", "production") in {"research", "off"}

def _coax_grid_condition(sim, grid, args):
    from rfx.model.coax_line import coax_port_layout
    if grid is None:
        return True
    pads = tuple(getattr(grid, f'pad_{axis}_{side}') for axis in 'xyz' for side in ('lo', 'hi'))
    try:
        coax_port_layout(grid, sim._coaxial_ports[0], absorber_pads=pads, ntff=sim._ntff, freq_max=sim._freq_max)
    except RfxUnsupported as error:
        return str(error)
    return True


def _gate_failure(gate, sim, grid, args):
    """Return the first named condition a row fails, or an empty string."""
    if not isinstance(gate, dict):
        return '' if gate(sim, grid) else 'lane condition'
    for condition, check in gate.items():
        result = check(sim, grid, args or {})
        if isinstance(result, str):
            return result
        if not result:
            return condition
    return ''


LANE_GATES: dict[str, dict[Row, Callable | dict]] = {
    **{lane: {('_coaxial_ports', 'coax_port'): {
        "precision='float32'": lambda sim, grid, args: sim._precision == 'float32',
        'stencil_order=2': lambda sim, grid, args: sim._stencil_order == 2,
        "mode='3d'": lambda sim, grid, args: sim._mode == '3d',
        'no periodic axis': lambda sim, grid, args: not sim._periodic_axes,
        'CPML on all six faces': lambda sim, grid, args: (
            sim._boundary == 'cpml' and sim._cpml_layers > 0 and all(
                getattr(sim._boundary_spec, a).lo == getattr(sim._boundary_spec, a).hi == 'cpml'
                and getattr(sim._boundary_spec, a).resolved_lo_thickness(sim._cpml_layers) > 0
                and getattr(sim._boundary_spec, a).resolved_hi_thickness(sim._cpml_layers) > 0
                for a in 'xyz')),
        'no TF/SF': lambda sim, grid, args: sim._tfsf is None,
        'exactly one coax port': lambda sim, grid, args: len(sim._coaxial_ports) == 1,
        "face='top' or 'bottom'": lambda sim, grid, args: all(p.face in ('top', 'bottom') for p in _declared_drive_groups(sim)["_coaxial_ports"]),
        'no other S-port family': lambda sim, grid, args: not (
            sim._msl_ports or sim._waveguide_ports or sim._floquet_ports or any(p.impedance > 0 for p in _declared_drive_groups(sim)["_ports"])),
        'no conformal_pec': lambda sim, grid, args: not (args.get('conformal_pec') or sim._boundary_spec.conformal_faces()),
        'no subpixel_smoothing': lambda sim, grid, args: not args.get('subpixel_smoothing'),
        'no eps_override': lambda sim, grid, args: args.get('eps_override') is None,
        'no sigma_override': lambda sim, grid, args: args.get('sigma_override') is None,
        'no mu_r_override': lambda sim, grid, args: args.get('mu_r_override') is None,
        'grid layout': _coax_grid_condition,
    }, **({("_precision", ""): lambda sim, grid: sim._precision == "float64"}
          if lane.endswith('_nonuniform') else {})}
       for lane in ('run_uniform', 'fwd_uniform', 'run_nonuniform', 'fwd_nonuniform')},
    "run_subgridded": {
        **{row: _guarded_lid for row in _LID_ROWS},
        ("_refinement", "slab"): lambda sim, grid: (
            sim._refinement.get("validation", "production") in {"research", "off"}),
    },
    "waveguide_s_matrix": {row: _waveguide_profiled for row in (
        ("_dt_pin", ""), ("_dt_min_cell", ""), ("_nominal_profiles", ""))},
}



def active(sim, run_args=None) -> list[Row]:
    """The input rows this declaration switches on, in table order, for a
    call with ``run_args``."""
    run_args = run_args or {}
    return [row for row, on in DETECTORS.items()
            if (CALL_GATES[row](sim, run_args) if row in CALL_GATES else on(sim))]


def refused(sim, lane: str, run_args=None, grid=None) -> list[Row]:
    """The declared inputs ``lane`` does not admit. ``grid`` is the grid the
    lane built, for its ``LANE_GATES``; without it a gate builds its own."""
    admits, gates, decided = ADMITS[lane], LANE_GATES.get(lane, {}), {}
    out = []
    for row in active(sim, run_args):
        if (row == ("_dt_pin", "") and lane in FLOOR_LANES
                and not sim._uses_nonuniform_mesh
                and (run_args or {}).get("conformal_pec") == FLOOR_VALUE):
            continue
        gate = gates.get(row)
        if gate is not None:
            key = id(gate)
            if key not in decided:
                decided[key] = not _gate_failure(gate, sim, grid, run_args)
            if decided[key]:
                continue
        elif row in admits:
            continue
        out.append(row)
    return out


LANE_SELECTORS = frozenset({("_solver", ""), ("_dx_profile", "graded"), ("_dy_profile", "graded"),
                            ("_dz_profile", "graded"), ("_refinement", "slab"), ("_dt_pin", ""),
                            ("_dt_min_cell", "")})


def _coax_lane_refusal(lane):
    label = LANE_WORDS.get(lane, lane)
    return f'The {label} lane ({lane}): {ROW_WORDS[("_coaxial_ports", "coax_port")]} is not carried; add_coaxial_port() runs on single-device run() and forward() with uniform cells throughout the feed'


def message(lane: str, rows, sim, run_args=None, grid=None) -> str:
    """The refusal, derived from the same table: each input the lane does not
    carry, and the lanes that carry every other input of this model."""
    for row in rows:
        gate = LANE_GATES.get(lane, {}).get(row)
        if isinstance(gate, dict):
            return f"{lane}: {ROW_WORDS[row]} requires {_gate_failure(gate, sim, grid, run_args)}"
    if lane not in CALCULATORS and ("_coaxial_ports", "coax_port") in rows:
        return _coax_lane_refusal(lane)
    if lane == "run_subgridded" and ("_refinement", "slab") in rows:
        from rfx.subgridding._notice import SUBGRID_NOTICE
        return SUBGRID_NOTICE
    message_rows = [row for row in rows if row != ("_boundary_spec", "conformal")
                    or ("_boundary_spec", "conformal_s_matrix") not in rows]
    if lane in CALCULATORS:
        lines = ([] if lane == "material_fit" else
                 [f"  - {ROW_WORDS[row]}" for row in message_rows])
        if lane == "mixed_s_matrix" and any(row[1] in {"conformal", "conformal_s_matrix"} for row in rows):
            lines.append("compute_mixed_s_matrix() refuses conformal PEC: no comparator yet.")
        if ("_refinement", "slab") in rows and lane != "material_fit":
            lines.append("  - add_refinement(): this calculator has no subgridded lane.")
            if sim._uses_nonuniform_mesh:
                lines.append("  - subgridding on a non-uniform mesh is not supported.")
        if lane == "material_fit":
            names = {
                ("_ports", "wire_port"): "add_port(..., extent=...) (wire port)",
                ("_ports", "source"): "add_source() (plain source)",
                ("_ports", "passive_port"): "add_port(..., excite=False) (passive port)",
                ("_msl_ports", "msl_port"): "add_msl_port()",
                ("_lumped_rlc", "R"): "add_lumped_rlc()",
                ("_lumped_rlc", "series_RL"): "add_lumped_rlc()",
                ("_tfsf", "plane_wave"): "add_tfsf_source()",
                ("_tfsf", "closed_box"): "add_tfsf_source()",
                ("_waveguide_ports", "waveguide_port"): "add_waveguide_port()",
                ("_coaxial_ports", "coax_port"): "add_coaxial_port()",
                ("_floquet_ports", "floquet_port"): "add_floquet_port()",
                ("_materials", "kerr"): "add_material(..., chi3=...) (Kerr material)",
                ("_precision", ""): f"precision={sim._precision!r}",
            }
            remedies = {
                ("_solver", ""): "Use solver='yee'.",
                ("_precision", ""): "Use precision='float32'.",
                ("_stencil_order", ""): "Use stencil_order=2.",
                ("_interface_eps", "dual_average"): "Use interface_eps='sampled'.",
                ("_refinement", "slab"): "This calculator has no subgridded lane. Remove the refinement.",
            }
            lines.extend(f"  - {ROW_WORDS[row]}"
                         + (f" — {names[row]}" if row in names else "")
                         + ". "
                         + remedies.get(row, "Remove this input from sim_factory.")
                         for row in message_rows)
        if lane == "waveguide_s_matrix" and any(row[0] == "_lumped_rlc" for row in rows):
            lines.append("  - lumped RLC elements are not implemented. Use run() / forward().")
        return (f"{CALCULATOR_WORDS[lane]} does not carry these declared inputs "
                "and refuses them before the first time step:\n"
                + "\n".join(lines)
                + "\nUse run() / forward() on a model those paths support.")
    lines = [f"  - {ROW_WORDS[row]} is not carried by the {LANE_WORDS[lane]} lane."
             for row in message_rows]
    carriers = [LANE_WORDS[other] for other in LANES if other != lane
                and (other != "run_subgridded" or _subgrid_opted_in(sim))
                and not set(refused(sim, other, run_args)) - LANE_SELECTORS]
    where = ("Lanes that carry every input of this model apart from the ones that choose the "
             "lane (solver, mesh profiles, refinement): " + ", ".join(carriers) + "."
             if carriers else
             "No time-stepping lane carries every input of this model apart from the ones that "
             "choose the lane (solver, mesh profiles, refinement).")
    if ("_boundary_spec", "conformal_s_matrix") in rows:
        where += (" Use compute_s_params=False for conformal probe fields, or "
                  "conformal_pec=False for a staircase S-matrix.")
    if ("_waveguide_ports", "n_modes") in rows:
        where += (" run() and forward() drive and record one mode per waveguide port (n_modes=1); "
                  "compute_waveguide_s_matrix() on a uniform mesh measures several modes per port.")
    return (f"The {LANE_WORDS[lane]} lane would solve this Simulation as if "
            f"{'these inputs were' if len(lines) > 1 else 'this input was'} not "
            "declared, so it is refused before the first time step:\n"
            + "\n".join(lines) + "\n" + where
            + "\nRemove the input, or declare the model so that a lane that "
            "carries it runs.")


class _NoWarnings:
    """Drops the unresolved-pulse advisory; admission keeps only its refusal."""

    @staticmethod
    def warn(*_args, **_kwargs):
        return None


def refuse_undriven_drives(sim) -> None:
    """Refuse a drive whose pulse is not resolved by dt (its
    table, sampled at dt over the pulse, holds no value above 1e-6 of its
    amplitude), on entries that run no preflight. The same check preflight
    runs, ``_validate_cfg_unresolved_pulse``; raises ``PreflightConfigError``
    (a ``ValueError``)."""
    from rfx.core.jax_utils import is_tracer
    from rfx.grid import C0
    check = getattr(sim, "_validate_cfg_unresolved_pulse", None)
    if check is None or is_tracer(getattr(sim, "_dx", None)):
        return
    check(_NoWarnings, sim._dx or C0 / sim._freq_max / 20.0)


def refuse_plane_wave_with_port(sim, *, adding=None) -> None:
    """Admit soft sources beside a plane wave, but refuse cell-loading ports."""
    if (sim._tfsf is not None or adding == "plane_wave") and (
        adding == "port" or any(pe.is_port for pe in sim._ports)
    ):
        raise RfxRefusal(
            "A TF/SF plane wave is not supported together with a lumped or wire port "
            "(add_port): the port loads its cells and records a port response; "
            "soft sources (add_source) are admitted"
        )


def refuse_mixed_waveguide_sources(sim) -> None:
    """A waveguide drive cannot share a run with ports, soft sources or TFSF."""
    if sim._waveguide_ports and (sim._ports or sim._tfsf):
        raise RfxUnsupported(
            "Waveguide ports are not supported together with a lumped or wire port, or a soft source (add_source) or TFSF"
        )


def refuse_distributed_sources(sim, lane):
    """Name sources that cannot be stepped on the requested slab lane."""
    from rfx.materials.pole_map import refuse_maps
    refuse_maps([p for m in _placed(sim) for p in (m.lorentz_poles or ())],
                f"distributed_v2 / distributed_nu ({lane})")
    if getattr(sim, "_waveguide_ports", ()):
        raise RfxUnsupported(f"waveguide ports (add_waveguide_port) are not supported on {lane}; use one device")
    entry = getattr(sim, "_tfsf", None)
    if entry is None:
        return
    if getattr(sim, "_uses_nonuniform_mesh", False) or lane.endswith("_nu"):
        raise RfxUnsupported(f"TFSF plane-wave sources (add_tfsf_source) are not supported on the graded multi-device lane ({lane}); use one device")
    refuse_slab_tfsf(entry, lane)


def refuse_slab_tfsf(entry, lane="uniform multi-device"):
    """Accept declarations or realized configs; face replays never enter a slab scan."""
    kind = slab_tfsf_refusal(entry)
    if kind is not None:
        raise RfxUnsupported(f"{kind} is not supported on {lane}; use one device")


SLAB_TFSF_MAX_DEVICES = 4


def refuse_slab_tfsf_devices(entry, n_devices, lane="uniform multi-device"):
    """Refuse a closed-box TF/SF on more devices than its multi-seam validation covers."""
    if entry is not None and getattr(entry, "closed_box", False) and n_devices > SLAB_TFSF_MAX_DEVICES:
        raise RfxUnsupported(
            f"closed-box TFSF (add_tfsf_source(closed_box=True)) on {n_devices} devices is not supported on "
            f"{lane}: it is validated on at most {SLAB_TFSF_MAX_DEVICES} devices (three seams); "
            f"5 or more are refused. Use devices=jax.devices()[:{SLAB_TFSF_MAX_DEVICES}] or one device")


def refuse_forward_reference_planes(sim, args) -> None:
    """Reference planes in forward() need the isolated drives of one device on a uniform mesh."""
    opted = [index for index, port in enumerate(sim._ports) if port.reference_plane_cells is not None]
    if not opted:
        return
    several = args.get("distributed") or len(args.get("devices") or ()) > 1
    lumped = [index for index, port in enumerate(sim._ports) if port.is_port and port.extent is None]
    reason = ("several devices" if several else "a graded mesh" if sim._uses_nonuniform_mesh else
              "ringdown=" if args.get("ringdown") is not None else
              f"the one-cell lumped port {lumped[0]} in the same model" if lumped else None)
    if reason:
        raise RfxRefusal(
            f"forward() does not form reference-plane S-parameters with {reason}: "
            f"add_port(reference_plane_cells=...) is set on port {opted[0]}; use a uniform mesh, one device, "
            "wire ports only and no ringdown=, or remove the option")
    if args.get("port_s11_freqs") is not None:
        from rfx.api._refplane_checks import refuse_partial_wire_reference_planes
        refuse_partial_wire_reference_planes(sim._port_sparameter_entries())


def admit_coax_declaration(sim, entry, args):
    """Refuse declared coax incompatibilities before any mesh inspection."""
    if not sim._coaxial_ports:
        return
    if entry == "forward":
        admit_component_cells(sim, args)
    prefix = 'run' if entry == 'run' else 'fwd'
    mesh = sim.__dict__.get('_frozen_mesh') or sim._declared_mesh
    graded = any(mesh[name] is not None for name in ('_dx_profile', '_dy_profile', '_dz_profile'))
    devices = args.get('devices')
    distributed = args.get('distributed', False) or (devices is not None and len(devices) > 1)
    if distributed:
        suffix = 'distributed_nu' if graded else 'distributed'
    elif sim._refinement is not None:
        suffix = 'subgridded'
    else:
        suffix = 'nonuniform' if graded else 'uniform'
    lane = prefix + '_' + suffix
    row = ('_coaxial_ports', 'coax_port')
    if lane not in ADMITS or row not in ADMITS[lane]:
        raise RfxUnsupported(_coax_lane_refusal(lane))
    if (args.get('port_s11_freqs') is not None if entry == 'forward' else
            args.get('compute_s_params') is not False or args.get('s_param_freqs') is not None):
        from rfx.model.coax_admission import refuse_other_s_drives
        refuse_other_s_drives(sim)
    conditions = LANE_GATES[lane][row]
    assert isinstance(conditions, dict)
    gate = {name: check for name, check in conditions.items() if name != 'grid layout'}
    failure = _gate_failure(gate, sim, None, args)
    if failure:
        raise RfxUnsupported(f'{lane}: {ROW_WORDS[row]} requires {failure}')


def _refuse_ntff_traced_lane(sim, *, distributed=False):
    """Only the single-device graded face-centre solve carries mesh tangents."""
    profiles = (sim._dx_profile, sim._dy_profile, sim._dz_profile)
    if (sim._ntff is not None and (distributed or sim._refinement is not None)
            and any(is_tracer(x) for x in jax.tree_util.tree_leaves(profiles))):
        from rfx._traced_refusal import TracedStructureRefusal
        raise TracedStructureRefusal('ntff:traced-graded-axis: traced NTFF requires one device without subgridding')


def admit_forward_entry(sim, args) -> None:
    """Keep the forward entry checks while admitting the coax model lanes."""
    admit_component_cells(sim, args)
    from rfx.snapshots import validate_snapshot_spec
    from rfx.runners._smoothing_admission import refuse_smoothing_overrides
    refuse_smoothing_overrides(subpixel_smoothing=args.get("subpixel_smoothing"),
                               sigma_override=args.get("sigma_override"))
    snapshot = args.get('snapshot')
    if snapshot is not None:
        validate_snapshot_spec(snapshot, args.get('n_steps'))
        if args.get('gradient') == 'adjoint':
            raise NotImplementedError("SnapshotSpec.start_step recording does not support gradient='adjoint'")
        if args.get('ringdown') is not None and (sim._uses_nonuniform_mesh or snapshot.start_step):
            raise NotImplementedError("forward(ringdown=...) with snapshot= requires a uniform mesh and SnapshotSpec.start_step=0")
    _refuse_ntff_traced_lane(sim, distributed=bool(args.get('distributed'))
                            or len(args.get('devices') or ()) > 1)
    refuse_forward_reference_planes(sim, args)
    admit_conformal_floor(sim, "fwd_uniform")


def admit(sim, lane: str, *, run_args=None, grid=None, diagnostics=None) -> None:
    """Raise ``NotImplementedError``, as the lanes' own refusals do, if
    ``lane`` does not carry every input ``sim`` declares. ``run_args`` are
    the call's static arguments that ``CALL_GATES`` read; ``grid`` is the
    grid the lane built, for its ``LANE_GATES``. A drive whose pulse is not
    resolved by dt is refused after them (``refuse_undriven_drives``); an
    automatic preflight before this call names it earlier."""
    from rfx.runners._wire_admission import refuse_wire_radius
    refuse_wire_radius(sim, lane)
    if lane in {"run_subgridded", "material_fit"}:
        from rfx.materials.pole_map import refuse_maps
        refuse_maps([p for m in _placed(sim) for p in (m.lorentz_poles or ())], lane)
    if sim._precision != "float32":
        from rfx.sources.tfsf import is_oblique
        tfsf = sim._tfsf
        if tfsf is not None and is_oblique(tfsf.angle_deg) and tfsf.method == "bloch":
            raise RfxUnsupported(
                f"precision={sim._precision!r} with oblique Bloch would compute complex64 fields. "
                f"Declare precision='float32' or use normal incidence for {sim._precision}.")
    if lane == "run_subgridded":
        from rfx.materials.relative_strength import RelativeStrength
        if any(isinstance(p.kappa, RelativeStrength)
               for m in _placed(sim) for p in (m.lorentz_poles or ())):
            raise RfxUnsupported("run_subgridded does not implement RelativeStrength Lorentz poles; use a uniform or graded run")
    admit_conformal_floor(sim, lane, (run_args or {}).get("conformal_pec"),
                          smoothing=(run_args or {}).get("subpixel_smoothing", False), grid=grid)
    from rfx.model.smoothing_admission import admit_full_tensor
    admit_full_tensor(
        sim, (run_args or {}).get("subpixel_smoothing", False),
        distributed=lane in {"run_distributed", "fwd_distributed", "run_distributed_nu", "fwd_distributed_nu"},
    )
    if lane in {"run_distributed", "fwd_distributed", "run_distributed_nu", "fwd_distributed_nu"}:
        refuse_distributed_sources(sim, lane)
    if lane == "s_matrix_scan":
        _refuse_traced_conformal_shapes(sim, (run_args or {}).get("conformal_pec"))
    from rfx.sources.wire_radius import require_radius_support
    require_radius_support(sim, lane)
    if (any(_thin(c) == "surface_impedance" for c in sim._thin_conductors)
            and any(m.debye_poles or m.lorentz_poles for m in _placed(sim))):
        from rfx.materials.thin_conductor import refuse_sheet_dispersion
        refuse_sheet_dispersion(True, True, True)
    rows = refused(sim, lane, run_args, grid)
    if rows:
        if diagnostics is not None:
            from rfx._diagnostic_transport import diagnostic_refusal
            raise diagnostic_refusal(RfxUnsupported(message(lane, rows, sim, run_args, grid)), diagnostics)
        raise NotImplementedError(message(lane, rows, sim, run_args, grid))
    refuse_undriven_drives(sim)
    from rfx.boundaries.model import refresh_boundary_model
    refresh_boundary_model(sim)
    from rfx.boundaries.features import admit_ntff, admit_waveguide
    from rfx.boundaries.tfsf import admit_simulation
    if lane not in NTFF_UNFORMED_LANES:
        admit_ntff(sim, lane=lane)
    admit_waveguide(sim, lane=lane)
    from rfx.measurement import admit_waveguide_entries
    admit_waveguide_entries(sim)
    admit_simulation(sim, materials=(run_args or {}).get("tfsf_materials"))


def _warn_implicit_s(message):
    """Attribute implicit S warnings to the first caller outside rfx."""
    import warnings
    from rfx._warning_origin import user_stacklevel
    warnings.warn(message, ConfigurationWarning, stacklevel=user_stacklevel())


def default_run_forms_s(sim, *, devices=None):
    """Whether the default lumped/wire request forms S on this declaration."""
    if sim._coaxial_ports:
        return sim._refinement is None and (devices is None or len(devices) == 1)
    ports = [p for p in sim._ports if p.is_port]
    if (not ports or sim._refinement is not None
            or any(p.is_soft_source for p in _declared_drive_groups(sim)["_ports"])):
        return False
    return len(ports) > 1 or ports[0].excite or ports[0].extent is None


def s_drive_inventory(sim):
    """Declared record injections as (kind, label); plain sources have their own rule."""
    drives = [("wire" if p.extent is not None else "lumped",
               f"port {index} at {p.position}")
              for index, p in enumerate(sim._ports) if p.impedance > 0 and p.excite]
    drives.extend(("microstrip", p.name) for p in sim._msl_ports if p.excite)
    for kind, entries in (("waveguide", sim._waveguide_ports), ("Floquet", sim._floquet_ports)):
        drives.extend((kind, p.name) for p in entries if _differs(p.amplitude, 0.0))
    if sim._tfsf is not None:
        drives.append(("TFSF", "source"))
    drives.extend(("coaxial", f"port {index} at {p.position}")
                  for index, p in enumerate(sim._coaxial_ports))
    return drives


def refuse_foreign_s_drives(sim):
    """A non-impedance drive fires in every column of a lumped/wire scan."""
    if not any(p.is_port for p in _declared_drive_groups(sim)["_ports"]):
        return
    foreign = [(kind, label) for kind, label in s_drive_inventory(sim)
               if kind not in {"lumped", "wire"}]
    if foreign:
        detail = "; ".join(f"{kind} {label}" for kind, label in foreign)
        remedy = " Use compute_mixed_s_matrix() for lumped/wire + microstrip S." if any(
            kind == "microstrip" for kind, _ in foreign) else ""
        raise RfxUnsupported(
            f"Lumped/wire S scans require isolated port drives; foreign drives: {detail}."
            + remedy + " Use run(compute_s_params=False) for fields only.")


def require_isolated_s_drive(sim, *, implicit=False, fields_only=False):
    """Admit S from one record, or omit implicit S when drives are mixed."""
    from rfx.measurement.waveguide_power import driven_waveguide_indices

    driven = driven_waveguide_indices(sim._waveguide_ports)
    if len(driven) > 1:
        names = ", ".join(sim._waveguide_ports[i].name for i in driven)
        raise ValueError(
            "One run() or forward() record supports at most one driven waveguide port; "
            f"driven ports: {names}. Set amplitude 0.0 on all but one, or use "
            "compute_waveguide_s_matrix() for the full matrix, with every port's amplitude nonzero."
        )
    if not sim._waveguide_ports and not any(p.is_port for p in _declared_drive_groups(sim)["_ports"]):
        return True
    excited = s_drive_inventory(sim)
    family = {"waveguide"} if sim._waveguide_ports else {"lumped", "wire"}
    foreign = any(kind not in family for kind, _ in excited)
    if not foreign and len(excited) < 2:
        return True
    ports = "; ".join(f"{kind} {label}" for kind, label in excited)
    message = (
        f"S-parameters from one record require an isolated drive; excited ports: {ports}. "
        "set excite=False on every port but the driven one and run once per driven port, "
        "or use run(compute_s_params=True) on one device, which drives one port per run"
    )
    if any(kind == "microstrip" for kind, _ in excited):
        message += "; use compute_mixed_s_matrix() for lumped/wire + microstrip S"
    if fields_only or foreign:
        message += "; use run(compute_s_params=False) for fields only"
    if implicit and not sim._waveguide_ports:
        _warn_implicit_s(message + "; returning no S-parameters.")
        return False
    raise ValueError(message)


def graded_lumped_default_s(sim, *, devices=None):
    """Graded run() with no S argument forms the S of an all-lumped port set.

    A plain source leaves S out. A set with a wire port keeps the wire default.
    """
    ports = [p for p in sim._ports if p.is_port]
    if (not ports or any(p.extent is not None for p in ports)
            or any(p.is_soft_source for p in _declared_drive_groups(sim)["_ports"])):
        return False
    return default_run_forms_s(sim, devices=devices)


def refuse_plain_sources_s_matrix(sim, *, main_record=False, implicit=False):
    """A port drive must be the only excitation of a lumped/wire S solve.

    Routes that build S drive by drive (the scan driver, run()'s scan S, the
    multi-device S, subgridding) drive EVERY impedance port, passive ones too,
    so any plain source fires in every drive: refused whenever an impedance port
    exists. Routes that read S from the main run's own record (``main_record``:
    forward(port_s11_freqs=), the single-wire fast path on either mesh) require a
    driven impedance port, regardless of other excitations. Passive records stay
    available as termination diagnostics, without S.
    """
    ports = [p for p in sim._ports if p.is_port]
    if main_record and ports:
        from rfx.measurement.port_s_contract import record_ports, require_driven_record_s
        if not require_driven_record_s((p.excite for p in record_ports(sim, default=implicit)), implicit=implicit):
            return False
    from rfx.boundaries.wall_ports import drive_beside_a_port_wall
    if beside := drive_beside_a_port_wall(sim, strips=False, driven_only=main_record):
        if implicit:
            _warn_implicit_s(beside + " Pass compute_s_params=False for fields only; returning no S-parameters.")
            return False
        raise RfxUnsupported("Lumped/wire S-parameters: " + beside)
    if not ports or not any(p.is_soft_source for p in _declared_drive_groups(sim)["_ports"]):
        return True
    reason = (
        "Lumped/wire S-matrix requests do not support plain sources / "
        "0-ohm ports (add_source, add_polarized_source or "
        "add_port(impedance=0)): they fire in every port drive. ")
    if implicit:
        _warn_implicit_s(
            reason + "Remove the plain source, or pass compute_s_params=False "
            "to silence this warning; returning no S-parameters.")
        return False
    raise RfxUnsupported(
        reason + "Remove the plain source, or drop the S request to run with the "
        "source included: run(compute_s_params=False) returns the raw port waves, "
        "forward() without port_s11_freqs the fields and probe records.")


def resolve_plain_source_s_request(sim, compute_s_params, *, requested, devices=None):
    """run()'s S request after the plain-source rule: an explicit request with a
    plain source or 0-ohm port is refused; the default request warns and
    resolves to False (fields, S=None), as graded run() does."""
    default_requested = (
        compute_s_params is None
        and sim._refinement is None
        and any(pe.is_port for pe in sim._ports)
    )
    if compute_s_params is False or not (requested or default_requested):
        return compute_s_params
    _one_device = devices is None or len(devices) <= 1
    _main_record = (
        _one_device and sim._refinement is None
        and not _s_matrix_ports(sim))
    if (not _one_device and sim._uses_nonuniform_mesh and not graded_run_scan(sim)
            and any(p.is_port and not p.excite for p in sim._ports)):
        reason = ("A passive port's S column needs a drive of its own. A single wire port "
                  "uses the main record, which has no drive when excite=False. ")
        if compute_s_params is None and not requested:
            _warn_implicit_s(reason + "Set excite=True for S11; returning no S-parameters.")
            return False
        raise NotImplementedError(reason + "Set excite=True or pass compute_s_params=False.")
    if not refuse_plain_sources_s_matrix(
            sim, main_record=_main_record,
            implicit=compute_s_params is None and not requested):
        return False
    return compute_s_params


_S_REQUEST_FAMILIES = (
    ("_coaxial_ports", ("add_coaxial_port(...): S11 on single-device run() and forward() with uniform feed cells; "
     "the coaxial line calculators remain available")),
    ("_msl_ports", ("add_msl_port(...): MSL ports use compute_msl_s_matrix(); "
     "run(compute_s_params=True) does not include MSL ports in Result.s_params")),
    ("_waveguide_ports", ("add_waveguide_port(...) uses compute_waveguide_s_matrix() "
     "for the full S-matrix; run() may return per-port result.waveguide_sparams "
     "but not Result.s_params")),
    ("_floquet_ports", ("add_floquet_port(...): Floquet ports are experimental and "
     "have no forward S11 path or claims-bearing run(compute_s_params=True) S-matrix path")),
    ("_tfsf", "add_tfsf_source(...): TFSF is a plane-wave source, not a port"),
)


def _s_request_family_messages(sim):
    return [message for attribute, message in _S_REQUEST_FAMILIES
            if (getattr(sim, attribute) is not None if attribute == "_tfsf"
                else bool(getattr(sim, attribute)))]


def admit_s_request(sim, caller, *, details=()):
    """Refuse missing impedance ports and incompatible S-result families."""
    if sim._coaxial_ports:
        from rfx.model.coax_admission import refuse_other_s_drives
        refuse_other_s_drives(sim)
        return sim._coaxial_ports
    port_entries = sim._port_sparameter_entries()
    messages = [*_s_request_family_messages(sim), *details]
    if not port_entries:
        if any(pe.is_soft_source for pe in sim._ports):
            messages.append(
                "add_source(...) / add_polarized_source(...) are source-only observables, "
                "not impedance ports, and cannot populate Result.s_params")
        detail = "; ".join(messages) if messages else "register at least one add_port(...) impedance port"
        raise ValueError(
            f"{caller} requires add_port(...) lumped or wire ports: run(compute_s_params=True) "
            "computes Result.s_params only for these ports; forward(port_s11_freqs=...) "
            f"computes S11 only for these ports on the uniform single-device path; {detail}.")
    if messages:
        raise NotImplementedError(
            f"{caller} has a single result schema for add_port(...) lumped/wire ports and "
            "cannot be combined with specialized or non-port excitation families. "
            "Mixed or specialized port families must use their documented calculators: "
            + "; ".join(messages) + ".")
    return port_entries


def port_matrix(sim):
    """An S scan can isolate every impedance port, even a passive load."""
    return sum(p.is_port for p in sim._ports) > 1


def graded_port_matrix(sim):
    return sim._uses_nonuniform_mesh and port_matrix(sim)


def graded_run_scan(sim):
    """A single passive lumped port also needs an isolated run for S11."""
    return graded_port_matrix(sim) or any(
        p.is_port and p.extent is None and not p.excite for p in sim._ports)


def refuse_nonlinear_s(sim):
    """``run()`` has no S for a Kerr medium (``_CALCULATOR_ROWS``); neither has ``forward()``."""
    from rfx.core.jax_utils import traced_or_nonzero
    if any(p.is_port for p in sim._ports) and any(traced_or_nonzero(m.chi3) for m in _placed(sim)):
        raise RfxUnsupported(
            "forward(port_s11_freqs=...) cannot form S with a Kerr material (chi3 != 0): S is the response of a "
            "linear model, and here it would change with the drive amplitude. Omit port_s11_freqs and read the "
            "fields with add_probe(), or set chi3=0.")


def admit_forward_s_matrix(sim, *, isolated=True):
    """Check explicit forward S requests before dispatch or stepping."""
    from rfx.preflight._msl_probe_rules import admit_msl_auto_probes
    admit_msl_auto_probes(sim)
    from rfx.measurement import admit_waveguide_entries
    admit_waveguide_entries(sim)
    refuse_nonlinear_s(sim)
    if isolated and port_matrix(sim) and not _s_request_family_messages(sim):
        refuse_plain_sources_s_matrix(sim)
        refuse_foreign_s_drives(sim)
        return
    refuse_plain_sources_s_matrix(sim, main_record=True)
    if not _s_request_family_messages(sim):
        require_isolated_s_drive(sim)


def require_uniform_scan_family(sim):
    if _ports(sim, extent=True) and _ports(sim, extent=False):
        raise NotImplementedError(
            "compute_lumped_wire_s_matrix_via_scan: mixed lumped + wire port "
            "sets are not supported in Stage 1 (the off-diagonal wave-"
            "decomposition conventions differ).  Use a homogeneous all-lumped "
            "or all-wire port set."
        )


def admit_run_s_matrix(sim, *, compute_s_params=None, conformal_pec=None,
                       distributed=False, subpixel_smoothing=False):
    """Check the requested scan extraction before run() starts its field solve."""
    uses_scan = (graded_run_scan(sim) if distributed and sim._uses_nonuniform_mesh else
                 any(p.is_port for p in _declared_drive_groups(sim)["_ports"]) if distributed else _s_matrix_ports(sim))
    if compute_s_params is not False:
        refuse_plain_sources_s_matrix(sim, main_record=not uses_scan)
        if uses_scan:
            refuse_foreign_s_drives(sim)
        elif any(p.is_port for p in _declared_drive_groups(sim)["_ports"]):
            require_isolated_s_drive(sim)
    if compute_s_params is False or not uses_scan or (distributed and sim._uses_nonuniform_mesh):
        return
    require_uniform_scan_family(sim)
    try:
        admit(sim, "s_matrix_scan", run_args={"conformal_pec": conformal_pec,
                                               "subpixel_smoothing": subpixel_smoothing})
    except NotImplementedError as error:
        rows = refused(sim, "s_matrix_scan", {"conformal_pec": conformal_pec})
        inputs = ", ".join(ROW_WORDS[row] for row in rows) or str(error)
        raise NotImplementedError(
            "run() cannot compute its lumped/wire S-matrix with these inputs: "
            + inputs + ". Use compute_s_params=False for fields only, or remove "
            "the unsupported input.") from error


def _eager_trace_state(get_opaque_trace_state):
    """The trace state of a thread no transformation has entered (state is per thread)."""
    state = []
    thread = threading.Thread(target=lambda: state.append(get_opaque_trace_state()))
    thread.start()
    thread.join()
    return state[0]


def _under_external_jax_transform() -> bool:
    """Compare the caller's trace state with an untransformed thread's (jax 0.10 and 0.11)."""
    try:
        from jax.extend.core import get_opaque_trace_state
    except ImportError:
        try:
            from jax.core import get_opaque_trace_state
        except ImportError:
            from jax.core import trace_state_clean
            return not trace_state_clean()
    return get_opaque_trace_state() != _eager_trace_state(get_opaque_trace_state)


def _refuse_transformed_extended_tfsf(entry, until_decay=None, decay_max_steps=None) -> None:
    """Keep run()'s source fence before setup can hide caller tracing."""
    from rfx.sources.tfsf_discrete_plane_wave import validate_run
    validate_run(entry, until_decay, decay_max_steps, _under_external_jax_transform)


@jax.custom_jvp
def _no_shape_tangent(value):
    """Preserve jit/vmap values while refusing differentiation of a shape."""
    return value


@_no_shape_tangent.defjvp
def _no_shape_tangent_jvp(primals, tangents):
    raise RfxUnsupported(
        "A gradient with respect to a declared shape dimension (a size or position "
        "of a shape added with Simulation.add) is not supported: run() and "
        "forward() draw shapes onto grid cells, so the result is a step function "
        "of that dimension and its gradient would be zero almost everywhere. "
        "Differentiate a material value through eps_override, or use a design "
        "region (design_box / design_eps_override) for shape optimisation. "
        "jax.jit and jax.vmap over a dielectric Sphere or Cylinder dimension are supported "
        "(with subpixel_smoothing only in a closed PEC domain).")


@jax.custom_jvp
def _no_mask_tangent(mask):
    """Preserve jit/vmap values while refusing differentiation of a metal mask."""
    return mask


@_no_mask_tangent.defjvp
def _no_mask_tangent_jvp(primals, tangents):
    if not is_tracer(tangents[0]) and not np.asarray(tangents[0]).any():
        return primals[0], tangents[0]
    raise RfxUnsupported(
        "A gradient with respect to forward(pec_mask_override=...) is not supported: the mask "
        "says for each cell whether it is metal, so the result is a step function of its entries "
        "and the gradient would be zero. Differentiate a conductor density through "
        "pec_occupancy_override or design_occupancy_override. jax.jit and jax.vmap over the "
        "mask are supported. Inside jax.jit or jax.vmap a zero tangent for the mask cannot be told from another: "
        "leave the mask out of the arguments of jax.jvp.")


def guard_mask_tangent(mask):
    """Read a metal mask as yes or no per cell; refuse a derivative that its numbers carry."""
    if mask is None:
        return None
    if is_tracer(mask) and jnp.issubdtype(mask.dtype, jnp.inexact):
        mask = _no_mask_tangent(mask)
    return mask if mask.dtype == bool else mask.astype(bool)


def refuse_conformal_occupancy_overrides(sim, pec_occupancy, design_occupancy):
    """Forward cannot combine occupancy overrides with conformal shape operands."""
    if not (_conformal_requested(sim, {}) and sim._has_pec_to_conform()):
        return
    for name, override in (("pec_occupancy_override", pec_occupancy),
                           ("design_occupancy_override", design_occupancy)):
        if override is not None:
            raise RfxUnsupported(
                f"forward({name}=...) is not supported together with conformal PEC; "
                "turn Boundary(conformal=True) off, or add the cells as PEC shapes.")


def merge_forward_pec_mask(sim, pec_mask, override):
    """Refuse cell-mask overrides that conformal shape operands would discard."""
    if override is None:
        return pec_mask
    if _conformal_requested(sim, {}) and sim._has_pec_to_conform():
        raise NotImplementedError(
            "pec_mask_override is not supported together with conformal PEC "
            "(conformal_pec=True); use conformal_pec=False, or add the cells as PEC shapes.")
    return override if pec_mask is None else (pec_mask | override)


def _refuse_traced_conformal_shapes(sim, conformal=None):
    if not (sim._boundary_spec.conformal_faces() if conformal is None else conformal):
        return
    from rfx.geometry.rasterize_grid import refuse_traced_conformal_shape
    from rfx.model.materials import assembled_as_pec
    for entry in sim._geometry:
        if assembled_as_pec(sim, entry):
            refuse_traced_conformal_shape(entry.shape)


def guard_shape_tangents(sim, conformal=None):
    """Attach the tangent refusal before any lane realizes declared shapes.

    Concrete leaves and entries retain their identity. Dataclass fields and
    tuples (centres, corners) are walked; other shape classes are left as they are.
    """
    def guard(value):
        if is_tracer(value):
            return _no_shape_tangent(value)
        if is_dataclass(value) and not isinstance(value, type):
            changes = {}
            for field in fields(value):
                leaf = getattr(value, field.name)
                guarded = guard(leaf)
                if guarded is not leaf:
                    changes[field.name] = guarded
            return replace(value, **changes) if changes else value
        if isinstance(value, tuple):
            guarded = tuple(guard(leaf) for leaf in value)
            return guarded if any(a is not b for a, b in zip(value, guarded)) else value
        return value

    _refuse_traced_conformal_shapes(sim, conformal)
    for index, entry in enumerate(sim._geometry):
        if is_dataclass(entry.shape):
            shape = guard(entry.shape)
            if shape is not entry.shape:
                sim._geometry[index] = replace(entry, shape=shape)


def admit_traced_run(sim, until_decay=None, decay_max_steps=None, radiated_flux_box=None, conformal=None):
    """Refuse an unused flux stop and preserve source/shape fences before dispatch."""
    _refuse_ntff_traced_lane(sim)
    from rfx.measurement.decay import refuse_radiated_flux_stop
    if sim._waveguide_ports and any(
            is_tracer(p) for p in (sim._dx_profile, sim._dy_profile, sim._dz_profile)):
        from rfx._traced_refusal import TracedStructureRefusal
        from rfx.boundaries.features import refuse_traced_guide_mesh
        refuse_traced_guide_mesh(sim, "Simulation.run")
        names = ", ".join(repr(port.name) for port in sim._waveguide_ports)
        raise TracedStructureRefusal(
            f"run() requires concrete mesh widths for the energy check of waveguide port(s) {names}. "
            "Use forward(n_steps=...) without until_decay for transverse translation.")
    refuse_radiated_flux_stop(radiated_flux_box, until_decay, sim._boundary)
    _refuse_transformed_extended_tfsf(sim._tfsf, until_decay, decay_max_steps)
    _refuse_traced_conformal_shapes(sim, conformal)


def _refuse_conformal_boundary(self, path_name: str, *, entry: str,
                               instead: str) -> None:
    """Refuse ``Boundary(conformal=True)`` on a path with no Dey-Mittra update.

        ``run()`` on the uniform lane and the uniform waveguide S-matrix
        lane turn a conformal axis into Dey-Mittra weights on every PEC
        shape; a path without that update solves staircased PEC instead.
        A conformal axis always has PEC shapes to act on: both of its faces
        are PEC, and the hi face's half-space wall is always one of the
        uniform assembler's ``pec_shapes`` (``rfx/api/_compile.py``).
        """
    self._refuse_unsupported_run_kwargs(
        path_name,
        {"conformal_pec": bool(self._boundary_spec.conformal_faces())},
        instead=instead,
        entry=entry,
        reason_overrides={"conformal_pec":
            "Boundary(conformal=True) asks for Dey-Mittra conformal "
            "PEC, and this path has no conformal update, so the walls "
            "and PEC shapes would be staircased"},
        remedy_overrides={"conformal_pec":
            "drop Boundary(conformal=True) (staircase PEC)"},
    )


_refuse_conformal_boundary.__qualname__ = "_ExecuteMixin._refuse_conformal_boundary"


def admit_sheet_layout_lane(sim, *, distributed):
    """Refuse before static assembly can mistake a switch for fixed metal."""
    if distributed:
        from rfx.runners._distributed_entry import refuse_sheet_layout
        refuse_sheet_layout()
    if not sim._uses_nonuniform_mesh or sim._refinement is not None:
        from rfx.runners.uniform_forward import refuse_sheet_layout
        refuse_sheet_layout()


def refuse_forward_floor():
    """Name the run-only value before forward's generic unknown-keyword check."""
    raise RfxUnsupported('forward() refuses conformal_pec="cut_cell_floor"; use uniform run()')


def refuse_tfsf_decay_without_source_off(sim, until_decay):
    """Require a known TFSF source-off time for decay stopping."""
    if until_decay is not None and sim._tfsf is not None:
        from rfx.sources.sources import CustomWaveform
        if isinstance(sim._tfsf.waveform, CustomWaveform):
            raise RfxUnsupported(
                "TFSF CustomWaveform has no source-off time for until_decay; use n_steps")
