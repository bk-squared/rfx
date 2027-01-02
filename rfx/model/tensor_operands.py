"""Form geometry permittivity and permeability operands in array order."""

from rfx._internal._precision import resolve_coefficient_dtype

from rfx.errors import RfxUnsupported
from rfx._internal._precision import resolve_field_dtype

from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp

from rfx.core.yee import add_lumped_eps, lumped_components
from rfx.geometry import conformal as conformal_module
from rfx.model.thin_wire import magnetic_increments, scale_electric


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TensorOperands:
    """Finished tensor operands carried by one realized material model."""

    eps: tuple | None = None
    inv_eps: tuple | None = None
    conformal_weights: tuple | None = None
    inv_eps_smooth: bool = field(default=False, metadata={"static": True})

    node_smoothing: object = field(default=None, kw_only=True)
    volume_sigma: tuple | None = field(default=None, kw_only=True)
    volume_eps: tuple | None = field(default=None, kw_only=True)
    volume_mu: tuple | None = field(default=None, kw_only=True)

    @classmethod
    def of(cls, eps=None, inv_eps=None, conformal_weights=None, inv_eps_smooth=False,
           *, node_smoothing=None):
        """Represent an absent tensor by None, never an empty operand set."""
        from rfx.geometry.node_tensor import SmoothedEps
        volume_eps = volume_sigma = volume_mu = None
        if isinstance(eps, SmoothedEps):
            volume_eps, volume_sigma, volume_mu = eps.volume_eps, eps.sigma, eps.mu
            node_smoothing, eps = eps.nodes, eps.diagonal
        if eps is None and inv_eps is None and conformal_weights is None and node_smoothing is None:
            return None
        return cls(eps, inv_eps, conformal_weights, inv_eps_smooth,
                   node_smoothing=node_smoothing, volume_eps=volume_eps, volume_sigma=volume_sigma, volume_mu=volume_mu)


def _edge_conductivity(components, operands, materials):
    """Give the smoothed edges their own conductivity, before stamps and films.

    An edge shortened by conformal PEC keeps the cell conductivity, as it
    keeps the cell permittivity.
    """
    from rfx.model.materials import finish_sigma

    volume = operands.volume_sigma
    update = scale_electric(finish_sigma(volume, components.sigma_lumped, materials), materials.wire_factors)

    def keep(new, old):
        if operands.conformal_weights is None:
            return new
        return tuple(jnp.where(w < 1, o, n) for n, o, w in zip(new, old, operands.conformal_weights))

    return replace(components, sigma=keep(volume, components.sigma),
                   sigma_update=keep(update, components.sigma_update))


def finish_mu(volume, wire):
    """Each pin increment belongs only to its own H component."""
    return tuple(m if p is None else m + p for m, p in zip(volume, wire))


def attach_tensor(materials, operands):
    """Attach a single operand set without changing the realization's identity."""
    components = materials.components
    if components is None:
        raise ValueError("tensor operands require realized material components")
    if components.tensor is not None and components.tensor is not operands:
        raise ValueError("two tensor operand sets for one model")
    if operands is not None and operands.volume_mu is not None:
        mu = operands.volume_mu
        if materials.mu_r_wire is not None:
            from rfx.sources.wire_radius import require_radius_permeability
            require_radius_permeability(materials, mu)
        increments = magnetic_increments(mu, lumped_components(materials.mu_r_wire), materials.wire_factors)
        components = replace(components, mu=mu, mu_wire=increments, mu_update=finish_mu(mu, increments),
                             smoothed_mu=True)
        operands = replace(operands, volume_mu=None)
    if operands is not None and operands.volume_sigma is not None:
        components = _edge_conductivity(components, operands, materials)
        operands = replace(operands, volume_sigma=None)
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
            and (operands.volume_mu is None or _same_operand(materials.components.mu, operands.volume_mu))
            and (operands.volume_sigma is None or operands.conformal_weights is not None or
                 _same_operand(materials.components.sigma, operands.volume_sigma))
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
    materials = model.with_components(materials, None, periodic=materials.components.periodic, tensor=operands)
    if getattr(aniso_eps, "poles", None) is not None:
        from rfx.model.smoothed_poles import attach_poles
        return attach_poles(materials, aniso_eps)
    return materials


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


def _constant_conductivity(grid, pairs, sigmas):
    """Keep the original edge arithmetic for zero loss or a single medium filling the domain."""
    import numpy as np
    from rfx.geometry.box_content import is_exact_box
    from rfx.geometry.csg import Box
    from rfx.geometry.smoothing import _host_path, medium_key
    from rfx.model.realization_integrals import _drawn_union_volume

    if _host_path(*sigmas):
        if not any(sigmas):
            return True
        if any(s != sigmas[0] for s in sigmas):
            return False
    elif any(s is not sigmas[0] for s in sigmas):
        return False
    if len({medium_key(e) for _, e in pairs}) != 1:
        return False
    boxes = [s for s, _ in pairs if is_exact_box(s)]
    if not boxes or not _host_path(*(x for b in boxes for x in (*b.corner_lo, *b.corner_hi))):
        return False
    if not _host_path(*grid.domain):
        return False
    domain = np.array(grid.domain, dtype=float)
    if getattr(grid, "is_2d", False):
        domain[2] = grid.dx
    clipped = [Box(tuple(np.clip(b.corner_lo, 0., domain)), tuple(np.clip(b.corner_hi, 0., domain)))
               for b in boxes]
    return bool(np.isclose(_drawn_union_volume(clipped), np.prod(domain), rtol=1e-14, atol=0.))


def smoothed_eps(sim, grid, materials, shape_eps_pairs, smoothing, *, sigma_given=False,
                 mu_r_override=None, conformal=False):
    """A diagonal H operand is present only when a magnetic interface cuts cells."""
    from rfx.geometry._smoothing_refusal import (
        admitted_magnetic_cut, one_with_held_cells, refuse_smoothed_body_that_moves)
    from rfx.geometry.magnetic_smoothing import smoothed_mu
    from rfx.geometry.node_tensor import SmoothedEps

    held = refuse_smoothed_body_that_moves(sim, grid) if smoothing else {}
    cut = admitted_magnetic_cut(sim, grid, shape_eps_pairs, smoothing, conformal, mu_r_override)
    mu = None
    if cut is not None:
        from rfx.model.materials import with_components
        periodic = tuple(a in grid.periodic_axes or (a == "z" and getattr(grid, "is_2d", False)) for a in "xyz")
        realized = materials.components or with_components(materials, grid, periodic=periodic).components
        mu = smoothed_mu(cut, realized.mu, resolve_coefficient_dtype(sim._precision))
    electric = _electric_edges(sim, grid, materials, shape_eps_pairs, smoothing, sigma_given=sigma_given)
    if held:
        one = one_with_held_cells(grid, held)
        diagonal = tuple(eps * one.astype(eps.dtype) for eps in electric)
        electric = replace(electric, diagonal=diagonal) if isinstance(electric, SmoothedEps) else diagonal
    if mu is None:
        return electric
    if getattr(sim, "_current_moments", None) is not None:
        from rfx.model.volume_medium import require_nonmagnetic_volume
        require_nonmagnetic_volume(mu)
    if isinstance(electric, SmoothedEps):
        return replace(electric, mu=mu)
    return SmoothedEps(electric, None, mu=mu)


def _electric_edges(sim, grid, materials, shape_eps_pairs, smoothing, *, sigma_given):
    """Build the smoothed permittivity of every E edge and the conductivity that goes with it.

    ``smoothing`` is True (Yee-edge diagonal) or "full_tensor" (node tensors),
    on a uniform or a graded grid. With poles the diagonal carries the full
    susceptibility into the ADE factors. Otherwise a lossy face gets its
    complex permittivity at half of ``freq_max``, less and less of it above a
    loss tangent of 6.4 (:mod:`rfx.model.loss_fade`). No conductivity is returned
    where the cell values stay: no loss, one medium in the whole domain, or a
    conductivity the caller supplied per cell (``sigma_given``).
    """
    from rfx.geometry.cross_section import section_entries
    from rfx.model.materials import assembled_as_pec

    entries = [entry for entry in section_entries(sim, grid) if not assembled_as_pec(sim, entry)]
    sigmas = tuple(sim._resolve_material(entry.material_name).sigma for entry in entries)
    return dielectric_edges(sim, grid, materials, shape_eps_pairs, sigmas, smoothing,
                            sigma_given=sigma_given, entries=entries)


def dielectric_edges(sim, grid, materials, shape_eps_pairs, sigmas, smoothing, *, sigma_given=False, entries=None):
    """Build edges for already classified dielectric bodies with their conductivities."""
    from rfx.geometry._lossy_edges import lossy_edges, scale_couplings
    from rfx.geometry.node_tensor import SmoothedEps, compute_node_tensor_eps
    from rfx.geometry.smoothing import compute_smoothed_eps, compute_smoothed_eps_nonuniform
    from rfx.core.jax_utils import is_tracer
    from rfx.model.graded_grid import NonUniformGrid
    from rfx.model.loss_fade import cell_conductivity, faded, law_share, strong_media
    from rfx.model.smoothing_admission import TRACED_SIGMA_GEOMETRY

    full = smoothing == "full_tensor"
    dtype = resolve_coefficient_dtype(sim._precision)
    nominal_h_max = smoothing_nominal_h_max(sim, grid)

    def build(pairs=shape_eps_pairs, samples=None, keys=None):
        if full:
            return compute_node_tensor_eps(grid, pairs, background_eps=1.0, samples=samples, keys=keys,
                                           nominal_h_max=nominal_h_max, field_dtype=dtype, matrices=False)
        smooth = compute_smoothed_eps_nonuniform if isinstance(grid, NonUniformGrid) else compute_smoothed_eps
        result = smooth(grid, pairs, background_eps=1.0, samples=samples, keys=keys,
                        nominal_h_max=nominal_h_max, dtype=dtype)
        return SmoothedEps(result, None) if samples is None else [SmoothedEps(e, None, s) for e, s in result]

    def ordinary():
        if sigma_given or _constant_conductivity(grid, shape_eps_pairs, sigmas):
            return build(shape_eps_pairs)
        if full and any(map(is_tracer, sigmas)) and any(is_tracer(grid.cells(a)) for a in range(3)):
            raise RfxUnsupported(TRACED_SIGMA_GEOMETRY)
        strong = strong_media(shape_eps_pairs, sigmas, sim._freq_max / 2)
        edges, eps, sigma = lossy_edges(build, shape_eps_pairs, sigmas, sim._freq_max / 2, dtype,
                                        apart=tuple(strong), traced_build=not full)
        if eps is edges.diagonal:
            return replace(edges, sigma=sigma)
        periodic = tuple(a in grid.periodic_axes or (a == "z" and getattr(grid, "is_2d", False))
                         for a in "xyz")
        share = law_share(strong, edges, grid, materials, sim._freq_max / 2, periodic)
        if share is not None:
            eps, sigma = faded(share, (eps, sigma), (edges.diagonal, cell_conductivity(grid, materials, periodic)),
                               sim._freq_max / 2)
        nodes = edges.nodes
        if full:
            cross, reverse = scale_couplings(nodes, edges.diagonal, eps, periodic)
            nodes = replace(nodes, cross=cross, cross_reverse=reverse)
        return replace(edges, diagonal=eps, sigma=sigma, nodes=nodes)

    if smoothing is True:
        from rfx.geometry.cross_section import section_entries
        from rfx.model.smoothed_poles import concrete_media, smooth_poles
        mats = concrete_media(sim)
        if mats:
            entries = section_entries(sim, grid) if entries is None else entries
            with jax.ensure_compile_time_eval():
                return smooth_poles(sim, grid, mats, entries, build, ordinary, materials, sigma_given)
    result = ordinary()
    return result.diagonal if not full and result.sigma is None else result


def form_tensor_operands(sim, grid, materials, *, subpixel_smoothing,
                         conformal, conformal_min_weight, pec_shapes,
                         zero_inverse_on=None, mu_r_override=None, sigma_given=False):
    """Form geometry operands; finish eps after final source/material setup.

    The caller retains its warning policy and PEC-mask handling. Only the
    waveguide device supplies ``zero_inverse_on`` for interior PEC cells.
    ``sigma_given`` keeps a caller's cell conductivity on every edge.
    """
    from rfx.model.realization_integrals import begin
    begin(sim, grid, conformal_shapes=pec_shapes or (), smoothing=subpixel_smoothing,
          conformal=conformal)
    if conformal and materials.wire_factors is not None:
        raise RfxUnsupported("PEC PolylineWire radius cannot share the conformal PEC face update")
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
        refuse_unsmoothable_dielectrics(shape_eps_pairs, sim, grid)
        from rfx.geometry._smoothing_refusal import admitted_magnetic_cut
        admitted_magnetic_cut(sim, grid, shape_eps_pairs, subpixel_smoothing, conformal, mu_r_override)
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
        refuse_unsmoothable_dielectrics(shape_eps_pairs, sim, grid)
        begin(sim, grid, shapes=shape_eps_pairs)
        if subpixel_smoothing != "full_tensor":
            warn_curved_high_contrast(shape_eps_pairs, sim=sim)
        if shape_eps_pairs:
            aniso_eps = smoothed_eps(sim, grid, materials, shape_eps_pairs, subpixel_smoothing,
                                     sigma_given=sigma_given, mu_r_override=mu_r_override,
                                     conformal=conformal)

    conformal_weights = None
    conformal_areas = None
    if conformal and pec_shapes and not use_kottke_pec:
        from rfx.geometry.cell_table import build_cell_table
        from rfx.geometry.conformal import warn_conformal_model
        from rfx.model.conformal_rules import conformal_fractions_from_table
        from rfx.model.materials import conformal_wall_limits
        walls = []
        for axis in getattr(grid, "conformal_wall_ends", {}):
            span = grid.interior["xyz".index(axis)]
            lo, hi = conformal_wall_limits(sim, grid, axis)
            walls.append((axis, lo, hi, span.stop - span.start - 1, grid.dx))
        warn_conformal_model(conformal, walls=walls)
        from rfx.geometry.rasterize_grid import refuse_traced_conformal_shape
        for shape in pec_shapes:
            refuse_traced_conformal_shape(shape)
        table = build_cell_table(grid, pec_shapes, include_trailing_node=conformal == "cut_cell_floor")
        conformal_weights, conformal_areas = conformal_fractions_from_table(
            table, grid, conformal, pec_shapes=pec_shapes,
            field_dtype=resolve_field_dtype(sim._precision) or jnp.float32)


    aniso_inv_eps = add_lumped_eps(
        aniso_inv_eps, materials.eps_r_lumped, inverse=True)

    aniso_inv_eps = scale_electric(aniso_inv_eps, materials.wire_factors, inverse=True)
    return aniso_eps, aniso_inv_eps, conformal_weights, _unextendable, conformal_areas


def finish_tensor_operands(materials, aniso_eps, conformal_weights):
    """Merge conformal volume eps, then add edge-owned lumped capacitors."""
    from rfx.geometry.node_tensor import SmoothedEps
    preserve = conformal_weights is not None or materials.wire_factors is not None or materials.eps_r_lumped is not None
    smoothed = aniso_eps if isinstance(aniso_eps, SmoothedEps) else None
    if smoothed is not None:
        aniso_eps = smoothed.diagonal
    elif aniso_eps is not None and preserve:
        smoothed = SmoothedEps(aniso_eps, None)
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
                                     node_smoothing=None if smoothed is None else smoothed.nodes)
        require_radius_tensor(materials, materials.mu_r_wire, unloaded=unloaded)
    if smoothed is not None and smoothed.nodes is not None:
        if materials.wire_factors is not None:
            from rfx.model.thin_wire import check_couplings
            check_couplings(materials.wire_factors, smoothed.nodes, materials.components.periodic)
        from rfx.core.node_tensor import load_couplings
        smoothed = replace(smoothed, nodes=load_couplings(
            smoothed.nodes, aniso_eps, lumped_components(materials.eps_r_lumped)))
    if smoothed is not None and preserve:
        smoothed = replace(smoothed, volume_eps=aniso_eps)
    aniso_eps = scale_electric(add_lumped_eps(aniso_eps, materials.eps_r_lumped), materials.wire_factors)

    return replace(smoothed, diagonal=aniso_eps) if smoothed is not None else aniso_eps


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


def finish_conformal_materials(materials, areas, weights):
    """Put the open length of a cut edge into its bulk conductivity, as it is in its permittivity.

    The E update stores the voltage of an edge per full cell. The edge's own lumped load and film
    already relate that voltage to a current and are added undivided.
    """
    if areas is None and weights is None:
        return materials
    if areas is None or weights is None:
        raise ValueError("conformal materials require both edge and face metrics")
    from rfx.model.materials import finish_sigma
    materials = finish_conformal_mu(materials, areas)
    components = materials.components
    bulk = conformal_module.conformal_eps_correction(components.sigma, *weights)
    return materials._replace(components=replace(
        components, sigma=bulk, sigma_update=finish_sigma(bulk, components.sigma_lumped, materials)))


def reference_conformal_materials(grid, materials, reference, periodic):
    """Realize the reference conductivity and H operands using only its boundary-wall geometry."""
    if reference is None:
        return materials
    from rfx.model.materials import with_components
    from rfx._internal._uniform_specs import resolve_periodic
    materials = with_components(materials, grid, periodic=resolve_periodic(grid, periodic))
    return finish_conformal_materials(materials, reference[1], reference[0])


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
                "subpixel_smoothing": False if subpixel_smoothing is True else subpixel_smoothing,
                "conformal_pec": conformal_pec if pec_shapes else False,
            },
            instead="remove the Debye/Lorentz poles",
            reason_overrides={
                "subpixel_smoothing":
                    "only subpixel_smoothing=True builds diagonal edge poles",
                "conformal_pec":
                    "the dispersive E update does not read the Dey-Mittra "
                    "eps correction, so PEC would be staircased",
            })

    use_kottke_pec = (subpixel_smoothing == "kottke_pec")
    if use_kottke_pec:
        from rfx.current_moments import refuse_h_side_conductor
        refuse_h_side_conductor(sim, 'subpixel_smoothing="kottke_pec"')
    if subpixel_smoothing and kerr_chi3 is not None:
        raise RfxUnsupported(
            "subpixel_smoothing cannot combine with kerr_chi3: "
            "the Kerr E update does not read the permittivity tensor.")
