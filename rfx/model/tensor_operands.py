"""Form geometry permittivity and permeability operands in array order."""

from rfx._internal._precision import resolve_coefficient_dtype

from rfx.errors import RfxUnsupported
from rfx._internal._precision import resolve_field_dtype

from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp

from rfx.core.yee import add_lumped_eps, lumped_components
from rfx.geometry import conformal as conformal_module


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TensorOperands:
    """Finished tensor operands carried by one realized material model."""

    eps: tuple | None = None
    inv_eps: tuple | None = None
    conformal_weights: tuple | None = None
    inv_eps_smooth: bool = field(default=False, metadata={"static": True})

    node_smoothing: object = field(default=None, kw_only=True)

    @classmethod
    def of(cls, eps=None, inv_eps=None, conformal_weights=None, inv_eps_smooth=False,
           *, node_smoothing=None):
        """Represent an absent tensor by None, never an empty operand set."""
        from rfx.geometry.node_tensor import SmoothedEps
        if isinstance(eps, SmoothedEps):
            node_smoothing, eps = eps.nodes, eps.diagonal
        if eps is None and inv_eps is None and conformal_weights is None and node_smoothing is None:
            return None
        return cls(eps, inv_eps, conformal_weights, inv_eps_smooth, node_smoothing=node_smoothing)


def attach_tensor(materials, operands):
    """Attach a single operand set without changing the realization's identity."""
    components = materials.components
    if components is None:
        raise ValueError("tensor operands require realized material components")
    if components.tensor is not None and components.tensor is not operands:
        raise ValueError("two tensor operand sets for one model")
    return materials._replace(components=replace(components, tensor=operands))


def _same_operand(a, b):
    """Identity of one operand field; a tuple field compares its arrays by identity.

    Operands may be traced, so they are never compared by value.
    """
    if a is b:
        return True
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return all(x is y for x, y in zip(a, b))
    return False


def step_tensor(materials, operands):
    """The operand set a step setup uses: the attached one, else the arguments.

    A runner attaches its finished operands to the realization before it
    builds any drive, so the drives and the step read one object. A direct
    low-level caller passes them as arguments instead. When both are present
    they must be the same arrays (each array field the same object, the
    smooth flag equal); anything else is two operand sets for one model.
    """
    components = getattr(materials, "components", None)
    attached = None if components is None else components.tensor
    if attached is None or operands is None:
        return operands if attached is None else attached
    same = (_same_operand(attached.eps, operands.eps)
            and _same_operand(attached.inv_eps, operands.inv_eps)
            and _same_operand(attached.conformal_weights, operands.conformal_weights)
            and _same_operand(attached.node_smoothing, operands.node_smoothing)
            and bool(attached.inv_eps_smooth) == bool(operands.inv_eps_smooth))
    if not same:
        raise ValueError("two tensor operand sets for one model")
    return attached


def attach_run_tensor(materials, aniso_eps=None, aniso_inv_eps=None, conformal_weights=None,
                      inv_eps_smooth=False):
    """Attach a runner's finished operands once, before any drive is built.

    Returns ``materials`` unchanged when there is no operand. The attach
    goes through the realization entry (``with_components``), which checks
    that the realization is current and attaches by :func:`attach_tensor`.
    """
    operands = TensorOperands.of(aniso_eps, aniso_inv_eps, conformal_weights, inv_eps_smooth)
    if operands is None:
        return materials
    from rfx.model import materials as model
    return model.with_components(materials, None, periodic=materials.components.periodic,
                                 tensor=operands)


def smoothing_nominal_h_max(sim, grid):
    """Maximum physical width, substituting declared profiles on traced axes.

    Return None if any traced axis lacks its nominal declaration. The
    grouping rule then refuses only joins that need a distance decision.
    Concrete axes retain their realized, axis-specific padded widths.
    A NominalProfile entry contributes its cells.
    """
    import numpy as np
    from rfx.core.jax_utils import is_tracer
    nominal = getattr(sim, '_nominal_profiles', None) or {}
    maxima = []
    for axis, name in enumerate('xyz'):
        widths = grid.cells(axis)
        if is_tracer(widths):
            if name not in nominal:
                return None
            entry = nominal[name]
            widths = getattr(entry, "cells", entry)
        maxima.append(float(np.max(widths)))
    return max(maxima)


def full_tensor_eps(sim, grid, materials, shape_eps_pairs):
    """Build node tensors at the realized permittivity precision on either mesh."""
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    return compute_node_tensor_eps(
        grid, shape_eps_pairs, background_eps=1.0,
        nominal_h_max=smoothing_nominal_h_max(sim, grid),
        field_dtype=resolve_coefficient_dtype(sim._precision))


def form_tensor_operands(sim, grid, materials, *, subpixel_smoothing,
                         conformal, conformal_min_weight, pec_shapes,
                         zero_inverse_on=None, mu_r_override=None):
    """Form geometry operands; finish eps after final source/material setup.

    The caller retains its warning policy and PEC-mask handling. Only the
    waveguide device supplies ``zero_inverse_on`` for interior PEC cells.
    """
    from rfx.model.realization_integrals import begin
    begin(sim, grid, conformal_shapes=pec_shapes or (), smoothing=subpixel_smoothing,
          conformal=conformal)
    conformal_module.validate_conformal_min_weight(conformal_min_weight)
    _unextendable = []
    aniso_eps = None
    aniso_inv_eps = None
    use_kottke_pec = (subpixel_smoothing == "kottke_pec")
    if use_kottke_pec:
        from rfx.geometry._smoothing_refusal import refuse_unsmoothable_dielectrics
        from rfx.geometry.smoothing import (
            compute_inv_eps_tensor_diag, smoothed_shape_pairs, warn_curved_high_contrast,
        )
        shape_eps_pairs, _unextendable = smoothed_shape_pairs(sim, grid)
        refuse_unsmoothable_dielectrics(shape_eps_pairs, sim, grid, mu_r_override=mu_r_override)
        begin(sim, grid, shapes=shape_eps_pairs)
        warn_curved_high_contrast(shape_eps_pairs, sim=sim)
        aniso_inv_eps = compute_inv_eps_tensor_diag(
            grid,
            dielectric_shapes=shape_eps_pairs,
            pec_shapes=pec_shapes or [],
            background_eps=1.0,
            nominal_h_max=smoothing_nominal_h_max(sim, grid),
        dtype=resolve_coefficient_dtype(sim._precision))
        if zero_inverse_on is not None:
            inv_xx, inv_yy, inv_zz = aniso_inv_eps
            inv_xx = jnp.where(zero_inverse_on, 0.0, inv_xx)
            inv_yy = jnp.where(zero_inverse_on, 0.0, inv_yy)
            inv_zz = jnp.where(zero_inverse_on, 0.0, inv_zz)
            aniso_inv_eps = (inv_xx, inv_yy, inv_zz)
    elif subpixel_smoothing:
        from rfx.geometry._smoothing_refusal import refuse_unsmoothable_dielectrics
        from rfx.geometry.smoothing import (
            smoothed_shape_pairs, warn_curved_high_contrast,
        )
        shape_eps_pairs, _unextendable = smoothed_shape_pairs(sim, grid)
        refuse_unsmoothable_dielectrics(shape_eps_pairs, sim, grid, mu_r_override=mu_r_override)
        begin(sim, grid, shapes=shape_eps_pairs)
        if subpixel_smoothing != "full_tensor":
            warn_curved_high_contrast(shape_eps_pairs, sim=sim)
        if shape_eps_pairs:
            if subpixel_smoothing == "full_tensor":
                aniso_eps = full_tensor_eps(sim, grid, materials, shape_eps_pairs)
            else:
                from rfx.geometry.smoothing import compute_smoothed_eps
                aniso_eps = compute_smoothed_eps(
                    grid, shape_eps_pairs, background_eps=1.0,
                    nominal_h_max=smoothing_nominal_h_max(sim, grid), dtype=resolve_coefficient_dtype(sim._precision))

    conformal_weights = None
    conformal_areas = None
    if conformal and pec_shapes and not use_kottke_pec:
        from rfx.geometry.cell_table import build_cell_table
        from rfx.geometry.conformal import warn_conformal_model
        from rfx.model.conformal_rules import conformal_fractions_from_table
        warn_conformal_model(conformal)
        from rfx.geometry.rasterize_grid import refuse_traced_conformal_shape
        for shape in pec_shapes:
            refuse_traced_conformal_shape(shape)
        table = build_cell_table(grid, pec_shapes, include_trailing_node=conformal == "cut_cell_floor")
        conformal_weights, conformal_areas = conformal_fractions_from_table(
            table, grid, conformal, pec_shapes=pec_shapes,
            field_dtype=resolve_field_dtype(sim._precision) or jnp.float32)


    aniso_inv_eps = add_lumped_eps(
        aniso_inv_eps, materials.eps_r_lumped, inverse=True)

    return aniso_eps, aniso_inv_eps, conformal_weights, _unextendable, conformal_areas


def finish_tensor_operands(materials, aniso_eps, conformal_weights):
    """Merge conformal volume eps, then add edge-owned lumped capacitors."""
    from rfx.geometry.node_tensor import SmoothedEps
    nodes = aniso_eps.nodes if isinstance(aniso_eps, SmoothedEps) else None
    if nodes is not None:
        aniso_eps = aniso_eps.diagonal
    if conformal_weights is not None:
        w_ex, w_ey, w_ez = conformal_weights
        eps_mean = materials.components.eps
        eps_ex_c, eps_ey_c, eps_ez_c = conformal_module.conformal_eps_correction(
            eps_mean, w_ex, w_ey, w_ez)
        if aniso_eps is not None:
            s_ex, s_ey, s_ez = aniso_eps
            eps_ex_c = jnp.where(w_ex < 1.0, eps_ex_c, s_ex)
            eps_ey_c = jnp.where(w_ey < 1.0, eps_ey_c, s_ey)
            eps_ez_c = jnp.where(w_ez < 1.0, eps_ez_c, s_ez)
        aniso_eps = (eps_ex_c, eps_ey_c, eps_ez_c)

    if materials.mu_r_wire is not None and aniso_eps is not None:
        from rfx.sources.wire_radius import require_radius_tensor
        unloaded = TensorOperands.of(aniso_eps, conformal_weights=conformal_weights,
                                     node_smoothing=nodes)
        require_radius_tensor(materials, materials.mu_r_wire, unloaded=unloaded)
    if nodes is not None:
        from rfx.core.node_tensor import load_couplings
        nodes = load_couplings(nodes, aniso_eps, lumped_components(materials.eps_r_lumped))
    aniso_eps = add_lumped_eps(aniso_eps, materials.eps_r_lumped)

    return SmoothedEps(aniso_eps, nodes) if nodes is not None else aniso_eps


def thin_metal_in_tensor(edge_masks, aniso_inv_eps, sheets=(), wires=(),
                         periodic=(False, False, False)):
    """``(edge masks, inverse permittivity)``, both holding the sheet and wire edges at zero.

    For a caller that hands the kernel edge masks without the sheets and wires
    behind them: :func:`rfx.boundaries.pec.kottke_fenced_edge_masks` then keeps an edge only where
    the tensor is zero, and a filament has no volume the tensor could hold.
    Without thin metal the masks are ``None`` and the tensor is returned as it is.
    """
    if edge_masks is None or not (sheets or wires):
        return None, aniso_inv_eps
    from rfx.boundaries.pec import realized_pec_edge_masks
    owned = realized_pec_edge_masks(None, sheets=sheets, wires=wires, periodic=periodic)
    thin = tuple(jnp.asarray(m, dtype=bool) & o for m, o in zip(edge_masks, owned))
    return thin, tuple(jnp.where(m, jnp.zeros((), v.dtype), v) for v, m in zip(aniso_inv_eps, thin))


def form_reference_operands(grid, materials, *, dtype, subpixel_smoothing,
                            conformal_weights, boundary_pec_shapes, reference_eps=1.0, conformal_pec=None):
    """Form waveguide reference operands using the resolved reference medium."""
    ref_aniso_inv_eps = None
    ref_aniso_eps = None
    if subpixel_smoothing == "kottke_pec":
        from rfx.geometry.smoothing import compute_inv_eps_tensor_diag
        ref_aniso_inv_eps = compute_inv_eps_tensor_diag(
            grid,
            dielectric_shapes=[],
            pec_shapes=boundary_pec_shapes,
            background_eps=reference_eps,
            dtype=dtype)
    reference = None
    if conformal_weights is not None:
        from rfx.geometry.cell_table import build_cell_table
        from rfx.model.conformal_rules import conformal_fractions_from_table
        table = build_cell_table(grid, boundary_pec_shapes, include_trailing_node=conformal_pec == "cut_cell_floor")
        weights, areas = conformal_fractions_from_table(
            table, grid, conformal_pec, pec_shapes=boundary_pec_shapes,
            field_dtype=dtype)
        ref_aniso_eps = conformal_module.conformal_eps_correction(
            jnp.full_like(materials.eps_r, reference_eps), *weights)
        reference = (weights, areas)

    return ref_aniso_eps, ref_aniso_inv_eps, reference


def finish_conformal_mu(materials, areas):
    """Apply PFC face areas to the realized H coefficients once, before stepping."""
    if areas is None:
        return materials
    components = materials.components
    mu = tuple(jnp.where((s > 0) & (s < 1), m * s, m)
               for m, s in zip(components.mu_update, areas))
    return materials._replace(components=replace(components, mu_update=mu))


def reference_conformal_materials(grid, materials, reference, periodic):
    """Realize reference H operands using only its boundary-wall geometry."""
    if reference is None:
        return materials
    from rfx.model.materials import with_components
    from rfx._internal._uniform_specs import resolve_periodic
    materials = with_components(materials, grid, periodic=resolve_periodic(grid, periodic))
    return finish_conformal_mu(materials, reference[1])


def refuse_full_tensor_conformal(smoothing, conformal, pec_shapes):
    """Refuse tensor modes that cannot carry the requested conformal weights."""
    if smoothing == 'kottke_pec' and conformal and pec_shapes:
        raise RfxUnsupported(
            "subpixel_smoothing='kottke_pec' cannot combine with "
            "conformal_pec=True (including Boundary(conformal=True)): "
            "the smoothed inverse-permittivity tensor already treats the "
            "metal edges, so the conformal weights would not be formed. "
            "Choose subpixel_smoothing='kottke_pec' alone, or "
            "conformal_pec=True with subpixel_smoothing=False or True.")
    if smoothing == 'full_tensor' and conformal and pec_shapes:
        from rfx.model.smoothing_admission import FULL_TENSOR_MESSAGE
        raise RfxUnsupported(FULL_TENSOR_MESSAGE + '; conformal PEC is not supported')


def refuse_tensor_conflicts(sim, grid, *, subpixel_smoothing, conformal_pec,
                            debye_spec, lorentz_spec, pec_shapes, kerr_chi3=None):
    """Refuse updates that cannot read geometry tensors, in run entry order."""
    refuse_full_tensor_conformal(subpixel_smoothing, conformal_pec, pec_shapes)
    if subpixel_smoothing:
        from rfx.geometry.smoothing import refuse_pmc_smoothing
        refuse_pmc_smoothing(sim, grid)

    if debye_spec is not None or lorentz_spec is not None:
        sim._refuse_unsupported_run_kwargs(
            "uniform mesh with Debye/Lorentz materials", {
                "subpixel_smoothing": subpixel_smoothing,
                "conformal_pec": conformal_pec if pec_shapes else False,
            },
            instead="remove the Debye/Lorentz poles",
            reason_overrides={
                "subpixel_smoothing":
                    "the dispersive E update does not read the smoothed "
                    "per-component permittivity tensor, so interfaces "
                    "would get scalar eps",
                "conformal_pec":
                    "the dispersive E update does not read the Dey-Mittra "
                    "eps correction, so PEC would be staircased",
            })

    if sim._boundary == "upml" and grid.cpml_layers > 0:
        sim._refuse_unsupported_run_kwargs(
            "uniform mesh with boundary='upml'", {
                "subpixel_smoothing": (subpixel_smoothing
                                       if subpixel_smoothing == "kottke_pec"
                                       else False),
            },
            instead="use boundary='cpml'",
            reason_overrides={"subpixel_smoothing":
                "the UPML E update never reads the Stage-2 inverse-"
                "permittivity tensor, so dielectric interfaces would get "
                "unsmoothed eps and PEC the staircase mask"},
            remedy_overrides={"subpixel_smoothing":
                "use subpixel_smoothing=True (Stage 1, which UPML reads)"})

    use_kottke_pec = (subpixel_smoothing == "kottke_pec")
    if use_kottke_pec:
        from rfx.current_moments import refuse_h_side_conductor
        refuse_h_side_conductor(sim, 'subpixel_smoothing="kottke_pec"')
    if subpixel_smoothing and kerr_chi3 is not None:
        raise RfxUnsupported(
            "subpixel_smoothing cannot combine with kerr_chi3: "
            "the Kerr E update does not read the permittivity tensor.")
