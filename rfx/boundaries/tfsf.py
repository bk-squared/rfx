"""Admission of TF/SF transverse boundary replacements (Addendum 5).

Only the realized update arrays can establish invariance. Declared geometry
and read-only monitors are not used as proxies for those arrays.
"""

from rfx.errors import AccuracyWarning, RfxRefusal, RfxUnsupported
from rfx._warning_origin import user_stacklevel
from dataclasses import fields, is_dataclass
import warnings

import numpy as np

from rfx.boundaries.depths import Kind, grid_face_depths
from rfx.model import operands
from rfx.model.operands import (
    OPERAND_RULES, OperandKind,
    node_tensor_operands, operands_at, realized_operands,
)


_INJECTION_COMPONENTS = operands.COMPONENTS
INJECTION_OPERANDS = operands.OPERANDS
injection_material_rule = operands.material_rule


OPERAND_RULES["tfsf_injection_planes"] = {
    OperandKind.EPS: "refuse",
    OperandKind.SIGMA: "refuse",
    OperandKind.MU: "refuse",
    OperandKind.DEBYE: "refuse",
    OperandKind.LORENTZ: "refuse",
    OperandKind.DRUDE: "refuse",
    OperandKind.CHI3: "refuse",
    OperandKind.PEC_VOLUME: "refuse",
    OperandKind.PEC_SHEET: "refuse",
    OperandKind.PEC_WIRE: "refuse",
    OperandKind.IMPEDANCE_SHEET: "refuse",
    OperandKind.THIN_FILM: "refuse",
    OperandKind.RLC: "refuse",
    OperandKind.PORT_STAMP: "refuse",
    OperandKind.SOURCE_STAMP: "accept",
}


def validate_realized_vacuum_boundary(
    sim, grid, materials, cfg, *, pec_edge_masks=None, aniso_eps=None,
    aniso_inv_eps=None, conformal_weights=None, debye_spec=None,
    lorentz_spec=None, kerr_chi3=None, sheet_ctx=None, rlc_indices=(),
    extra_masks=(), design_regions=(),
):
    """Check the whole-grid operators each lane actually hands to its step.

    Forward also supplies PEC occupancy and design regions; run supplies
    conformal weights and both anisotropic arrays. Keep those lane-specific
    operands explicit rather than replacing one lane's list with another's.
    """
    import jax.numpy as jnp

    nonvacuum = list(pec_edge_masks or ())
    for arrays in (aniso_eps, aniso_inv_eps, conformal_weights):
        if arrays is not None:
            nonvacuum.extend(value != 1.0 for value in arrays)
    from rfx.model.volume_medium import smoothed_volume
    medium = smoothed_volume(materials)
    if medium is None:
        for spec in (debye_spec, lorentz_spec):
            if spec is not None:
                nonvacuum.extend(spec[1])
    else:
        for support in medium.support():
            nonvacuum.extend(support)
    if kerr_chi3 is not None:
        nonvacuum.append(kerr_chi3)
    if sheet_ctx is not None:
        nonvacuum.extend((sheet_ctx.mask_ex, sheet_ctx.mask_ey, sheet_ctx.mask_ez))
    indices = tuple(rlc_indices)
    if indices:
        mask = jnp.zeros(grid.shape, dtype=bool)
        for index in indices:
            mask = mask.at[index].set(True)
        nonvacuum.append(mask)
    nonvacuum.extend(mask for mask in extra_masks if mask is not None)
    for spec in design_regions:
        if spec is not None:
            b = spec.bounds
            window = tuple(slice(b[2 * d], min(b[2 * d + 1] + 1, grid.shape[d]))
                           for d in range(3))
            nonvacuum.append(jnp.zeros(grid.shape, dtype=bool).at[window].set(True))
    sim._validate_tfsf_vacuum_boundary(without_attached_tensor(materials), cfg,
                                       nonvacuum_masks=tuple(nonvacuum))


def without_attached_tensor(materials):
    """The materials view the vacuum-boundary check walks: no attached tensor.

    The tensor reaches that check as the caller's aniso_eps, aniso_inv_eps
    and conformal_weights masks, as before it was attached to the model.
    """
    components = getattr(materials, "components", None)
    if components is None:
        return materials
    if getattr(components, "tensor", None) is None:
        return materials
    from dataclasses import replace
    return materials._replace(components=replace(components, tensor=None))


def validate_source_boundary(sim, *, closed_box):
    """A closed-box plane wave needs the absorber on the model's faces."""
    if closed_box and sim._boundary != "cpml":
        raise ValueError("Closed-box TFSF requires boundary='cpml'")


def _leaves(value, name, *, periodic=(False, False, False)):
    from rfx.geometry.node_tensor import NodeTensor

    if isinstance(value, NodeTensor):
        value = node_tensor_operands(value, periodic=periodic)
    if value is None:
        return
    if hasattr(value, "shape"):
        yield name, value
    elif np.isscalar(value) and not isinstance(value, (str, bytes)):
        yield name, np.asarray(value)
    elif is_dataclass(value):
        for field in fields(value):
            yield from _leaves(getattr(value, field.name), f"{name}.{field.name}", periodic=periodic)
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from _leaves(child, f"{name}.{key}", periodic=periodic)
    elif isinstance(value, (tuple, list)):
        names = getattr(value, "_fields", range(len(value)))
        for key, child in zip(names, value):
            yield from _leaves(child, f"{name}.{key}", periodic=periodic)


class UnjudgedTFSFInvarianceWarning(AccuracyWarning):
    """The legacy operator is retained for a material unavailable at tracing."""


def _without_duplicated_end_edge(name, host, axis, index):
    """Ignore only main's empty final edge in that mask component's direction.

    Addendum 5c(3): the arrays sent to the kernel remain untouched. This is
    not an exemption for slots, other components, materials, or pad rows.
    """
    mask = any(name.endswith(f"{family}.{axis}") for family in
               ("pec_edge_masks", "conductor_edges"))
    if mask and host.dtype == np.bool_ and not np.any(np.take(host, -1, axis=index)):
        return np.take(host, np.arange(host.shape[index] - 1), axis=index)
    return host


def _graded_volume_slices(grid, axes, records):
    """Discard only outside volume centres at resolved transverse walls."""
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    kinds = {face.name: face.kind for face in records}
    return tuple(
        slice(None, grid.shape[i] - 1) if wall and axis in axes and grid.shape[i] > 1
        and kinds[f"{axis}_hi"] in (Kind.PEC, Kind.PMC) else slice(None)
        for i, (axis, wall) in enumerate(zip("xyz", unpadded_high_walls(grid)))
    )


def _graded_pec_pairs(grid, records):
    """Axes whose two unpadded electric walls hold the edges on them at zero."""
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    kinds = {face.name: face.kind for face in records}
    return tuple(i for i, (axis, wall) in enumerate(zip("xyz", unpadded_high_walls(grid)))
                 if wall and grid.shape[i] > 1
                 and kinds[f"{axis}_lo"] == kinds[f"{axis}_hi"] == Kind.PEC)


def _volume_operand(name, dtype):
    """Cell views before wall replication, including (poles, masks) at assembly.

    Setup instead supplies (coefficients, state) with named ADE fields.
    """
    parent, _, index = name.rpartition(".")
    if parent in ("update.debye.1", "update.lorentz.1"):
        return index.isdecimal() and dtype == np.bool_
    if not name.startswith("update.materials."):
        return False
    raw = name.removeprefix("update.materials.").removeprefix("components.cells_view.")
    return raw in ("eps_r", "sigma", "mu_r")


def _diagonal_edge(name, components):
    """Electric component of a diagonal edge law, excluding shared ADE terms.

    At a PEC pair only the interior tangential edges survive the wall clamp.
    The normal field starts at the first cell and ends before the high ghost.
    Each diagonal polarization couples only to its own edge.
    """
    parent, _, component = name.rpartition(".")
    if component not in ("0", "1", "2"):
        return None
    tensor = getattr(components, "tensor", None)
    if tensor is not None and (tensor.node_smoothing is not None or tensor.inv_eps is not None):
        return None
    poles = getattr(components, "smoothed_poles", False)
    if tensor is None and not poles:
        return None
    operand = name.removeprefix("update.")
    family, axis = operands.COMPONENTS.get(operand, (None, None))
    if family == "E" and axis is not None:
        if parent == "update.aniso_eps":
            return "xyz".index(axis)
        if operand.startswith("materials.components."):
            _, _, kinds = operands.material_rule(operand)
            if kinds & {OperandKind.EPS, OperandKind.SIGMA}:
                return "xyz".index(axis)
    if poles:
        family, _, term = parent.rpartition(".")
        if family in ("update.materials.components.debye.coefficients",
                      "update.materials.components.lorentz.coefficients") and term.isdecimal():
            return int(component)
        if family in ("update.debye.0", "update.lorentz.0") and term.isidentifier():
            return int(component)
    return None


def invariant(value, axis, shape, *, periodic=(False, False, False), volume=None,
              pec_components=None, pec_axes=()):
    """Exact equality on the active span of each spatial array, pads included.

    Unknown traced inputs return None; Addendum 5c(5) preserves their legacy
    operator and reports that invariance was not judged.

    ADE inputs must place the pole dimension before their spatial dimensions.
    """
    unjudged = ""
    for name, array in _leaves(value, "update", periodic=periodic):
        dims = tuple(array.shape)
        spatial = (len(dims) - 3 if len(dims) >= 3
                   and all(n in (1, size) for n, size in zip(dims[-3:], shape)) else None)
        if spatial is None:
            continue
        index = spatial + axis
        if dims[index] == 1:
            continue
        while hasattr(array, "primal"):
            array = array.primal
        from rfx.core.jax_utils import is_tracer
        if is_tracer(array):
            unjudged = name
            continue
        try:
            host = np.asarray(array)
        except TimeoutError:
            raise
        except Exception as exc:  # noqa: BLE001
            return False, f"{name} ({type(exc).__name__}: invariance unavailable)"
        if volume is not None and _volume_operand(name, host.dtype):
            host = host[(Ellipsis,) + volume]
        elif pec_components is not None:
            component = _diagonal_edge(name, pec_components)
            if component is not None:
                span = [slice(None)] * host.ndim
                for wall in pec_axes:
                    if dims[spatial + wall] > 1:
                        span[spatial + wall] = slice(0 if component == wall else 1, -1)
                host = host[tuple(span)]
                if host.shape[index] < 2:
                    continue
        host = _without_duplicated_end_edge(name, host, axis, index)
        first = np.take(host, [0], axis=index)
        if not np.array_equal(host, np.broadcast_to(first, host.shape)):
            return False, name
    return (None, unjudged) if unjudged else (True, "")


def _open_oblique_method_b(cfg):
    """Accept both registration entries and initialized Method B configs."""
    from rfx.sources.tfsf import is_oblique, is_tfsf_methodB
    return not getattr(cfg, "closed_box", False) and (
        is_tfsf_methodB(cfg) or (getattr(cfg, "method", None) == "methodB"
                                and is_oblique(getattr(cfg, "angle_deg", 0.))))


def _finite_scatterer_remedy(cfg, *, mode="3d"):
    """Name an admissible finite-scatterer declaration for this source."""
    from rfx.sources.tfsf import is_oblique
    if is_oblique(getattr(cfg, "angle_deg", 0)) and not _open_oblique_method_b(cfg):
        if mode in ("2d_tmz", "2d_tez"):
            return ""
        return ("use add_tfsf_source(closed_box=True, theta_deg=…, phi_deg=…, "
                "polarization='s' or 'p') for a finite scatterer "
                "(3-D, CPML on all six faces)")
    return "use closed_box=True for a finite scatterer"


def _refuse(axis, feature, *, cfg=None, grid=None, nonuniform=False):
    if nonuniform:
        raise RfxRefusal(
            f"TF/SF {axis}_lo, {axis}_hi: {feature} prevents an invariant periodic "
            "replacement; declare boundary with y='periodic' and z='periodic' to "
            "solve an array, or use closed_box=True on the uniform mesh for a "
            "finite scatterer.")
    remedy = _finite_scatterer_remedy(cfg, mode=getattr(grid, "mode", "3d"))
    raise RfxRefusal(
        f"TF/SF {axis}_lo, {axis}_hi: {feature} prevents an invariant periodic "
        f"replacement; declare boundary with {axis}='periodic' to solve an array"
        + (f", or {remedy}." if remedy else "."))


def replacement_axes(cfg, grid, *, requirements=(), records=None, nonuniform=False):
    """Validate admissible face pairs and return absorber axes to check."""
    from rfx.sources.tfsf import is_oblique
    if getattr(cfg, "closed_box", False):
        return ()
    from rfx.sources.tfsf import slab_electric_component
    electric = slab_electric_component(getattr(cfg, "electric_component", getattr(cfg, "polarization", "ez")))[-1]
    magnetic = "y" if electric == "z" else "z"
    records = {face.name: face for face in (grid_face_depths(grid) if records is None else records)}
    result = []
    for axis, wall in ((magnetic, Kind.PMC), (electric, Kind.PEC)):
        if axis == magnetic and (_open_oblique_method_b(cfg) or
                                 (nonuniform and is_oblique(getattr(cfg, "angle_deg", 0)))):
            continue
        if grid.shape["xyz".index(axis)] == 1:
            continue
        pair = tuple(records[f"{axis}_{side}"].kind for side in ("lo", "hi"))
        allowed = (Kind.PERIODIC, wall)
        if pair in ((Kind.ABSORBER,) * 2, (wall,) * 2):
            for requirement in requirements:
                if any(face.startswith(axis + "_") for face in requirement.faces):
                    if Kind.PERIODIC not in requirement.admissible:
                        _refuse(axis, requirement.feature, cfg=cfg, grid=grid, nonuniform=nonuniform)
            result.append(axis)
        elif pair != (Kind.PERIODIC,) * 2:
            raise ValueError(
                f"TF/SF {axis}_lo, {axis}_hi must be a pair in "
                f"{{{', '.join(kind.value for kind in allowed)}}}; got "
                f"{pair[0].value}, {pair[1].value}.")
    return tuple(result)


def check_arrays(cfg, grid, values, *, localized=(), requirements=(), records=None,
                 active_axes=None, nonuniform=False):
    from rfx.sources.tfsf import is_oblique
    if records is None:
        records = grid_face_depths(grid)
    axes = replacement_axes(cfg, grid, requirements=requirements, records=records,
                            nonuniform=nonuniform)
    if active_axes is not None:
        axes = tuple(axis for axis in axes if axis in active_axes)
    volume = _graded_volume_slices(grid, axes, records) if nonuniform and axes else None
    materials = values.get("materials") if isinstance(values, dict) else None
    components = getattr(materials, "components", None)
    pec_axes = _graded_pec_pairs(grid, records) if volume is not None else ()
    for axis in axes:
        index = "xyz".index(axis)
        if isinstance(values, dict):
            for name in ("design_box", "design_occupancy"):
                box = values.get(name)
                if box is not None:
                    if tuple(box.bounds[2*index:2*index+2]) != (0, grid.shape[index]):
                        _refuse(axis, name, cfg=cfg, grid=grid, nonuniform=nonuniform)
                    shape = tuple(box.bounds[2*i+1] - box.bounds[2*i] for i in range(3))
                    okay, feature = invariant(box, index, shape)
                    if okay is False:
                        _refuse(axis, feature, cfg=cfg, grid=grid, nonuniform=nonuniform)
        for name, updates in localized:
            if updates is not None and len(updates):
                _refuse(axis, name, cfg=cfg, grid=grid, nonuniform=nonuniform)
        okay, feature = invariant(values, index, grid.shape, volume=volume,
                                  pec_components=components if pec_axes else None, pec_axes=pec_axes,
                                  periodic=tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz"))
        if okay is None:
            operator = "existing graded" if nonuniform else "legacy periodic"
            warnings.warn(
                f"TF/SF {axis}_lo, {axis}_hi: invariance was not judged for traced "
                f"{feature}; the {operator} operator is retained (Addendum 5c).",
                UnjudgedTFSFInvarianceWarning, stacklevel=user_stacklevel())
        elif not okay:
            tensor = getattr(components, 'tensor', None)
            if (getattr(tensor, 'node_smoothing', None) is not None
                    and ('tensor.eps.' in feature or 'aniso_eps.' in feature)
                    and is_oblique(getattr(cfg, 'angle_deg', 0))
                    and any(getattr(grid, f'pad_{axis}_{side}') for side in ('lo', 'hi'))):
                raise ValueError(
                    "full_tensor's diagonal is not invariant along a padded periodic axis "
                    f"({axis}); use closed_box=True for a finite scatterer")
            _refuse(axis, feature, cfg=cfg, grid=grid, nonuniform=nonuniform)
    return axes


class _PeriodicCut(RfxRefusal):
    """A partial NTFF aperture omits material at a periodic seam."""


def _require_periods(grid, box, periodic, materials, updates, cfg=None):
    """Each seam outside the measured aperture must be vacuum on both sides."""
    from rfx._traced_check import traced_check
    from rfx.measurement.farfield import _StripAperture
    from rfx.sources.tfsf import is_tfsf_methodB

    strip = (isinstance(box, _StripAperture) and is_tfsf_methodB(cfg)
             and (box.k_lo, box.k_hi) == _StripAperture.bounds(grid.shape[2]))
    implicit = _wrapped_axes(cfg) if cfg is not None else ""
    axes = [d for d, wraps in enumerate(periodic)
            if (wraps or "xyz"[d] in getattr(grid, "periodic_axes", "") or "xyz"[d] in implicit)
            and grid.shape[d] > 1 and not box.spans_period(d, grid.shape[d])
            and not (d == 2 and strip)]
    if not axes:
        return
    operands = realized_operands(grid, materials, updates, ())
    cuts, metadata = [], []
    for d in axes:
        for face in (slice(0, 1), slice(-1, None)):
            region = [slice(None)] * 3
            region[d] = face
            for record, cut in operands_at(operands, lambda _: region):
                cuts.append(cut)
                metadata.append(("xyz"[d], record.label, record.name, record.vacuum))

    def check(*values):
        for value, (axis, label, name, vacuum) in zip(values, metadata):
            expected = np.eye(3) if vacuum == "identity" else vacuum
            if not np.all(np.asarray(value) == expected):
                raise _PeriodicCut(
                    f"NTFF box: {label} ({name}) reaches the periodic seam along {axis}. "
                    f"Span the whole period along {axis} from 0 to the end of the cell, "
                    "or move the material inside the box. On a hand-built Grid, name the periodic "
                    "axes with Grid(periodic_axes=...).")

    traced_check("NTFF box", "periodic seam", check, *cuts, ordered=True)


def admit_simulation(sim, *, root=None, materials=None, material_overrides=()):
    """Dispatch and preflight use the production rasterization, never shapes."""
    from rfx.sources.drive_modes import admit_declared_drives
    admit_declared_drives(sim)
    periodic_box = sim._ntff is not None and bool(sim._periodic_axes)
    if not periodic_box and (sim._tfsf is None or sim._tfsf.closed_box):
        return ()
    import jax
    from rfx.boundaries.model import collect_requirements
    from rfx.model.conductors import realized_conductors
    with jax.ensure_compile_time_eval():
        if root is None:
            root = realized_conductors(sim, sim._build_realized_grid(),
                                      nonuniform=sim._uses_nonuniform_mesh)
        names = ("materials", "debye", "lorentz", "pec_mask", "pec_shapes",
                 "boundary_pec_shapes", "kerr_chi3")
        values = {names[i] if i < len(names) else f"assembly[{i}]": value
                  for i, value in enumerate(root.assembly)}
        if materials is not None:
            values["materials"] = materials
        replacements = {name: value for name, value in
                        zip(("eps_r", "sigma", "mu_r"), material_overrides)
                        if value is not None}
        if "eps_r" in replacements:
            replacements["eps_r_lumped"] = None
        if "sigma" in replacements:
            replacements["sigma_lumped"] = None
        if replacements:
            values["materials"] = values["materials"]._replace(**replacements)
        values.update(pec_edge_masks=root.pec_edges, sheet_impedance=root.sheet_impedance)
        axes = ()
        if sim._tfsf is not None and not sim._tfsf.closed_box:
            axes = check_arrays(sim._tfsf, root.grid, values,
                                nonuniform=sim._uses_nonuniform_mesh,
                                localized=tuple((name, getattr(sim, name, ())) for name in
                                                ("_ports", "_lumped_rlc", "_waveguide_ports",
                                                 "_msl_ports", "_coaxial_ports", "_floquet_ports")),
                                requirements=collect_requirements(sim),
                                records=grid_face_depths(root.grid, spec=sim._boundary_spec))
            _refuse_far_field_of_a_slab(sim, axes)
        if periodic_box:
            from rfx.measurement.farfield import make_ntff_box
            from rfx.sources.tfsf import is_oblique
            if sim._tfsf is None or not is_oblique(sim._tfsf.angle_deg) or _open_oblique_method_b(sim._tfsf):
                box = make_ntff_box(root.grid, *sim._ntff)
                _require_periods(root.grid, box, sim._periodic_flags(), values["materials"], dict(
                    debye_spec=values["debye"], lorentz_spec=values["lorentz"],
                    pec_mask=values["pec_mask"], pec_edge_masks=root.pec_edges,
                    kerr_chi3=values.get("kerr_chi3"), sheet_impedance=root.sheet_context(root.pec_edges)))
    return axes


def _refuse_far_field_of_a_slab(sim, axes):
    """What passed ``check_arrays`` is uniform along ``axes``: an endless body, which has no pattern of its own."""
    from rfx.sources.tfsf import is_oblique
    bloch = is_oblique(sim._tfsf.angle_deg) and not _open_oblique_method_b(sim._tfsf)
    if not axes or sim._ntff is None or bloch:
        return
    faces = ", ".join(f"{axis}_{side}" for axis in axes for side in ("lo", "hi"))
    declared = " and ".join(f"{axis}='periodic'" for axis in axes)
    raise RfxRefusal(
        f"add_ntff_box with an open plane wave: the scene is uniform between {faces}, so the wave meets a body that "
        f"is endless along {' and '.join(axes)}. Its far field is not that of one finite body, and a directivity or "
        "RCS read from it would change with the size of the domain or the number of angles. Read transmission and "
        "reflection with add_flux_monitor or add_dft_plane_probe; declare the "
        f"boundary with {declared} for an array of cells, whose lobes the far field then holds; or use "
        "closed_box=True on a uniform mesh for one finite body.")


def report(sim, issues, *, root=None, material_overrides=()):
    from rfx.sources.tfsf import is_oblique
    from rfx.sources.launch_amplitude import check_declared_carrier
    from rfx.preflight._common import PreflightIssue
    check_declared_carrier(sim, root)
    try:
        axes = admit_simulation(sim, root=root, material_overrides=material_overrides)
    except _PeriodicCut as exc:
        issues.append(PreflightIssue(str(exc), severity="error"))
        return
    if (not sim._uses_nonuniform_mesh and sim._tfsf is not None
            and not sim._tfsf.closed_box and is_oblique(sim._tfsf.angle_deg)):
        grid = root.grid if root is not None else sim._build_realized_grid()
        wrapped = run_periodic_flags(sim)
        axes = tuple(axis for axis, wraps, size in
                     zip("xyz", wrapped, grid.shape) if wraps and size > 1)
    if axes and any(run_periodic_flags(sim)["xyz".index(axis)] for axis in axes) and not sim._periodic_axes:
        faces = ", ".join(f"{axis}_{side}" for axis in axes for side in ("lo", "hi"))
        issues.append(PreflightIssue(
            f"TF/SF faces {faces} are solved periodic, including their pads.",
            severity="warning", code="tfsf_transverse_periodic"))


def _wrapped_axes(cfg):
    """One axis choice for registration entries and initialized configs."""
    if getattr(cfg, "closed_box", False):
        return ""
    return "z" if _open_oblique_method_b(cfg) else "yz"


def boundary_flags(cfg, grid=None):
    axes = _wrapped_axes(cfg)
    return tuple(a in axes for a in "xyz"), "".join(a for a in "xyz" if a not in axes)


def run_periodic_flags(sim) -> tuple[bool, bool, bool]:
    """The per-axis periodic flags the time step uses."""
    if sim._tfsf is not None and (not sim._uses_nonuniform_mesh or graded_wrapped_axes(sim)):
        return boundary_flags(sim._tfsf)[0]
    return sim._periodic_flags()


def graded_wrapped_axes(sim) -> str:
    """The axes a graded mesh closes over their pads: the sides of an open plane wave that declares none.

    A declared side face is solved as declared there.
    """
    from rfx.boundaries.serialization import scalar_spec
    from rfx.sources.tfsf import is_oblique
    if (sim._tfsf is None or sim._tfsf.closed_box or is_oblique(sim._tfsf.angle_deg)
            or sim._boundary_spec is not scalar_spec(sim)):
        return ""
    return _wrapped_axes(sim._tfsf)


def require_tfsf_side_faces(sim):
    """Refuse explicit side faces the uniform TF/SF lane would replace."""
    from rfx.sources.tfsf import is_oblique
    if sim._tfsf is None or sim._tfsf.closed_box or sim._uses_nonuniform_mesh:
        return
    from rfx.boundaries.model import declared_nonperiodic_faces
    axes = _wrapped_axes(sim._tfsf)
    if sim._mode in ("2d_tmz", "2d_tez"):
        axes = axes.replace("z", "")
    conflicts = declared_nonperiodic_faces(sim, axes)
    if conflicts:
        remedy = _finite_scatterer_remedy(sim._tfsf, mode=sim._mode)
        oblique_bloch = is_oblique(sim._tfsf.angle_deg) and not _open_oblique_method_b(sim._tfsf)
        suffix = (f"; {remedy}" if remedy else "")
        suffix += "." if oblique_bloch else ", or a graded mesh, which keeps declared side faces."
        raise ValueError(
            f"TF/SF on the uniform mesh solves axes {axes!r} periodic; "
            f"declared {', '.join(conflicts)}. Declare periodic on "
            f"{' and '.join(axes)}, or omit the boundary (default or boundary=\"cpml\" "
            "keeps periodic side faces with a preflight warning)" + suffix)


def refuse_injection_plane_operands(cfg, grid, materials, updates, localized):
    """Refuse any non-vacuum update on a corrected TF/SF plane, also in AD."""
    from rfx._traced_check import traced_check
    from rfx.sources.tfsf import is_tfsf_methodB, tfsf_injection_planes
    from types import SimpleNamespace
    if grid is None:
        grid = SimpleNamespace(shape=materials.eps_r.shape)
    bounds = tfsf_injection_planes(cfg)
    closed = getattr(cfg, "closed_box", False)
    method_b = is_tfsf_methodB(cfg)
    if closed:
        feature, check_name = "closed_box TFSF", "vacuum faces"
        prefix = "closed_box TFSF requires vacuum on and adjacent to all six faces; non-vacuum material found at "
    elif method_b:
        feature, check_name = "Method-B oblique TFSF", "vacuum boundaries"
        prefix = ("Method-B oblique TFSF requires vacuum on and adjacent to all four transverse "
                  "TFSF boundary planes; non-vacuum material found at ")
    else:
        feature, check_name = "TFSF slab", "vacuum boundaries"
        prefix = ("TFSF plane-wave source requires vacuum on and adjacent to the TFSF x boundaries; "
                  "non-vacuum material found at ")
    operands = realized_operands(grid, materials, updates, localized)
    rule = OPERAND_RULES["tfsf_injection_planes"]
    arrays, metadata = [], []
    for axis, (lo, hi) in bounds.items():
        for index, suffix in zip((lo - 1, lo, hi, hi + 1), ("lo-1", "lo", "hi", "hi+1")):
            if getattr(cfg, "far_wall", "") == f"{axis}_{suffix[:2]}":
                continue
            plane = f"{axis}={index}" if closed else f"{axis}_{suffix}"
            spatial_slice = [slice(a - 1, b + 2) for a, b in bounds.values()] if closed else [slice(None)] * 3
            spatial_slice["xyz".index(axis)] = slice(index, index + 1)

            def select(record):
                if record.kinds and all(rule[kind] == "accept" for kind in record.kinds):
                    return None
                field, component = record.family, record.component
                if suffix in ("lo", "hi") and (
                        component == axis or (field, suffix) in (("E", "hi"), ("H", "lo"))):
                    return None
                return tuple(spatial_slice)

            for record, cut in operands_at(operands, select):
                arrays.append(cut)
                metadata.append((prefix, plane, record.name, record.vacuum, record.label))
    region_name = "the total-field box" if closed or method_b else "the total-field slab"
    outside = (f"{feature} requires vacuum outside {region_name}, in the scattered-field "
               "margin and the CPML, where an object sees no incident wave; non-vacuum material found at ")
    for axis, (lo, hi) in bounds.items():
        d = "xyz".index(axis)
        for start, stop, plane in ((0, lo - 1, f"{axis}<{lo - 1}"), (hi + 2, grid.shape[d], f"{axis}>{hi + 1}")):
            if start >= stop or getattr(cfg, "far_wall", "") == f"{axis}_{'lo' if start == 0 else 'hi'}":
                continue
            region = [slice(None)] * 3
            region[d] = slice(start, stop)

            def select_outside(record, region=tuple(region)):
                if record.kinds and all(rule[kind] == "accept" for kind in record.kinds):
                    return None
                return region

            for record, cut in operands_at(operands, select_outside):
                arrays.append(cut)
                metadata.append((outside, plane, record.name, record.vacuum, record.label))

    def check(*values):
        for value, (head, plane, name, vacuum, label) in zip(values, metadata):
            expected = np.eye(3) if vacuum == "identity" else vacuum
            if not np.all(np.asarray(value) == expected):
                raise RfxRefusal(f"{head}{plane}: {label} ({name})")

    traced_check(feature, check_name, check, *arrays, ordered=True)


def admit_setup(*, grid, tfsf, materials, waveguide_ports, ntff, updates,
                localized, periodic, pec_faces=None, pmc_faces=None,
                feature_owned=False, nonuniform=False):
    """Last check on actual low-level inputs, including AD material overrides."""
    from rfx.boundaries.features import admit_grid_waveguide, resolve_waveguide_section_medium
    admit_grid_waveguide(grid, waveguide_ports)
    waveguide_ports = resolve_waveguide_section_medium(waveguide_ports, grid, materials, updates, localized,
                                   design_box=updates.get("design_box"))
    from rfx.sources.drive_modes import admit_surface_drives
    admit_surface_drives(grid, tfsf, waveguide_ports)
    if ntff is not None:
        _require_periods(grid, ntff, periodic, materials, updates, tfsf[0] if tfsf is not None else None)
    if tfsf is None:
        return waveguide_ports
    cfg = tfsf[0]
    refuse_injection_plane_operands(cfg, grid, materials, updates, localized)
    if ntff is not None:
        from rfx.farfield import require_box_encloses_injected_region
        from rfx.sources.tfsf import tfsf_injection_planes
        require_box_encloses_injected_region(
            ntff, tfsf_injection_planes(cfg), shape=grid.shape)
    if getattr(cfg, "closed_box", False) or not feature_owned:
        return waveguide_ports
    check_arrays(cfg, grid, dict(materials=materials, **updates),
                 active_axes=None if nonuniform else tuple(
                     axis for axis, wraps in zip("xyz", periodic) if wraps),
                 records=grid_face_depths(grid, pec_faces=pec_faces, pmc_faces=pmc_faces),
                 localized=localized, nonuniform=nonuniform)

    return waveguide_ports


def admit_tfsf_angle_override(sim, lane, override):
    """Admit an angle operand after the existing forward dispatch refusals."""
    if override is None:
        return
    from rfx.sources.tfsf import is_oblique
    entry = sim._tfsf
    if entry is None:
        kind = "missing incident source"
    elif entry.closed_box:
        kind = "closed box"
    elif entry.method != "bloch":
        kind = entry.method
    elif not is_oblique(entry.angle_deg):
        kind = "normal incidence"
    else:
        kind = None
    if kind is not None:
        raise RfxUnsupported(f"tfsf_angle_override is not supported for {kind}")
    if lane == "fwd_nonuniform":
        raise RfxUnsupported("tfsf_angle_override is not supported on fwd_nonuniform")

    def check_angle(theta):
        if not abs(float(theta)) < 90:
            raise RfxRefusal("tfsf_angle_override requires |angle| < 90 degrees")

    from rfx._traced_check import traced_check
    from rfx.core.jax_utils import is_tracer
    traced_check("tfsf_angle_override", "angle range", check_angle, override)
    if not is_tracer(override):
        from rfx.sources.tfsf_discrete_plane_wave import warn_bloch_cutoff
        warn_bloch_cutoff(float(override), entry.bandwidth,
                         entry.f0 if entry.f0 is not None else sim._freq_max / 2)
