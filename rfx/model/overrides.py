"""Cell-value overrides, before component realization and drive construction.

Whole-grid inputs replace drawn cells before ports/RLC/wire-radius stages.
Design windows replace volume values in already-stamped cells, retaining the
edge-owned records for the material realization to remove and re-add. The
window's held edges and explicitly per-edge conductivity are resolved by
``materials._design_box_edge_coeffs`` after this cell stage.
"""
import jax.numpy as jnp

from rfx.core.yee import CellComponents, MaterialArrays, map_lumped
from rfx.errors import RfxUnsupported


def admit_component_step(materials, *, tensor, design_box, tfsf, waveguide_ports,
                         current_moments, sheet_impedance, measurement,
                         kerr_chi3=None, subpixel_smoothing=False, design_occupancy=None,
                         gradient="autodiff"):
    if design_box is not None:
        for name in ("eps_r", "sigma"):
            if isinstance(getattr(design_box, name), CellComponents):
                raise RfxUnsupported(f"DesignBoxSpec.{name} cannot take CellComponents. "
                                     "Supply a box-shaped cell array.")
    if materials.eps_r_cells_xyz is None and materials.sigma_cells_xyz is None:
        return
    owners = {o.kind for o in measurement.owners} if measurement is not None else set()
    conflicts = (
        (gradient == "adjoint", "gradient='adjoint'"),
        (design_box is not None, "design_box"),
        (design_occupancy is not None, "design_occupancy"),
        (kerr_chi3 is not None, "Kerr (kerr_chi3)"),
        (subpixel_smoothing or (tensor and tensor.node_smoothing is not None), "subpixel_smoothing"),
        (tensor and tensor.eps is not None, "aniso_eps"),
        (tensor and tensor.inv_eps is not None, "aniso_inv_eps"),
        (tensor and tensor.conformal_weights is not None, "conformal PEC (conformal_weights)"),
        (sheet_impedance is not None, "sheet_impedance (surface-impedance sheet or wall loss)"),
        (tfsf is not None, "TF/SF (tfsf)"),
        (waveguide_ports or "waveguide" in owners, "waveguide_ports"),
        ("coax" in owners, "coaxial port"),
        ("msl" in owners, "microstrip port"),
        (current_moments is not None or "current_moment" in owners, "current_moments"),
    )
    for active, feature in conflicts:
        if active:
            raise RfxUnsupported(f"CellComponents cannot be used with {feature}. "
                                 "Omit this feature or remove the component overrides.")


def apply_material_overrides(materials, *, eps_override=None,
                             sigma_override=None, mu_r_override=None,
                             design_box=None, window=None, box_local=None,
                             keep_lumped=False, judge=None, in_program=True):
    """Apply cell inputs without realizing or gathering any component arrays.

    ``window`` selects a design box's computation window, and ``box_local``
    its cell slice within it. A sigma tuple is already per-edge and leaves
    the cell conductivity alone. Without a window, ``design_box`` only
    promotes the fixed background to the design precision; the window is
    installed later after its admission checks and the ordinary stamps.

    Whole-grid callers own no stamps yet. Their replaced cell total loses
    its matching lumped record; ``keep_lumped`` preserves the waveguide
    extractor's existing record policy. Integer and boolean electric inputs
    use the model's floating dtype. Floating arrays retain their original
    buffers and JAX weak typing, including individual CellComponents leaves.

    ``judge=(lorentz_spec, grid[, debye_spec])`` judges pole stability on the
    overridden cells: assembly judged the declared cells, and an override can
    lower eps_inf below what the poles need at this time step. A path that
    realizes components once judges there (``realize_components``); a path
    that stages cells without realizing them passes ``judge``.
    Multi-device callers pass ``in_program=False``: concrete values are judged,
    but outer-transformed values cannot stage a raising host callback there.
    """
    if window is not None:
        eps_box = jnp.asarray(eps_override)
        eps = jnp.asarray(materials.eps_r)[window]
        eps = eps.astype(jnp.promote_types(eps.dtype, eps_box.dtype))
        eps = eps.at[box_local].set(eps_box)
        sig = jnp.asarray(materials.sigma)[window]
        if not isinstance(sigma_override, (tuple, list)) and sigma_override is not None:
            sig_box = jnp.asarray(sigma_override)
            sig = sig.astype(jnp.promote_types(sig.dtype, sig_box.dtype))
            sig = sig.at[box_local].set(sig_box)
        return MaterialArrays(
            eps_r=eps, sigma=sig, mu_r=None,
            sigma_film=map_lumped(materials.sigma_film, lambda a: jnp.asarray(a)[window]),
            eps_r_lumped=map_lumped(
                getattr(materials, "eps_r_lumped", None),
                lambda a: jnp.asarray(a)[window].astype(eps.dtype)),
            sigma_lumped=map_lumped(
                getattr(materials, "sigma_lumped", None),
                lambda a: jnp.asarray(a)[window].astype(sig.dtype)))

    if design_box is not None:
        dtype = jnp.promote_types(
            materials.eps_r.dtype, jnp.result_type(design_box.eps_r))
        return (materials if dtype == materials.eps_r.dtype else
                materials._replace(eps_r=materials.eps_r.astype(dtype)))

    if eps_override is None and sigma_override is None and mu_r_override is None:
        return materials

    def replacement(name, value):
        if value is None:
            return {}
        drawn = getattr(materials, name)

        def floating(leaf):
            if jnp.issubdtype(leaf.dtype, jnp.integer) or jnp.issubdtype(leaf.dtype, jnp.bool_):
                return jnp.asarray(leaf, dtype=drawn.dtype)
            return leaf

        if isinstance(value, CellComponents):
            cells = CellComponents(*(floating(v) for v in value))
            return {name + "_cells_xyz": cells, name: drawn.astype(jnp.result_type(*cells))}
        return {name: floating(value), name + "_cells_xyz": None}

    out = materials._replace(
        **replacement("eps_r", eps_override),
        **replacement("sigma", sigma_override),
        mu_r=mu_r_override if mu_r_override is not None else materials.mu_r,
        eps_r_lumped=(None if eps_override is not None and not keep_lumped
                      else materials.eps_r_lumped),
        sigma_lumped=(None if sigma_override is not None and not keep_lumped
                      else materials.sigma_lumped))

    if judge is not None:
        from rfx.model.pole_stability import courant_budget, refuse_unstable_cells
        lorentz_spec, grid, *debye = judge
        nx = grid.shape[0]
        judged = out._replace(eps_r=out.eps_r[:nx], sigma=out.sigma[:nx],
                             mu_r=None if out.mu_r is None else out.mu_r[:nx])
        refuse_unstable_cells(judged, lorentz_spec, grid.dt, courant_budget(grid),
                              grid_kind=type(grid).__name__, debye_spec=debye[0] if debye else None,
                              in_program=in_program)
    return out


def with_region_values(materials, bounds, **values):
    """The cells of the whole grid with these values, by field name, written into ``bounds``. ``None`` writes nothing."""
    window = tuple(slice(*bounds[2 * d:2 * d + 2]) for d in range(3))
    cells = {name: jnp.asarray(getattr(materials, name)) for name, value in values.items() if value is not None}
    return materials._replace(**{
        name: whole.at[window].set(jnp.asarray(values[name], dtype=whole.dtype)) for name, whole in cells.items()})


def with_design_region(materials, design_box):
    """The cells of the whole grid with the permittivity of a design region written in."""
    if design_box is None:
        return materials
    return with_region_values(materials, design_box.bounds, eps_r=design_box.eps_r)._replace(components=None)


def design_edge_permittivity(materials, grid, spec, background):
    """Patch the step's write window with its directional permittivity, held edges included."""
    from rfx.model.materials import _design_box_diagonal_coeffs

    bounds, eps, _ = _design_box_diagonal_coeffs(
        spec.bounds, spec.eps_r, None, materials, grid.dt, grid.shape, spec.held_edges,
        grid=grid, builder=None)
    window = tuple(slice(lo, hi) for lo, hi in zip(bounds[::2], bounds[1::2]))
    return tuple(bg.at[window].set(e) for bg, e in zip(background, eps))
