"""Thread the E update's coefficient operands into its absorber correction."""
from rfx.boundaries.cpml import apply_cpml_e, apply_cpml_h
from rfx.boundaries.electric_coefficient import (
    material_loss_operands, in_loop_loss, dispersive_curl,
)


def cpml_context(ctx):
    """Retain operands before the kernel view drops assembly-only arrays."""
    from rfx.model.materials import kernel_context
    loss = None
    if ctx.use_cpml and not ctx.use_debye:
        tensor = ctx.materials.components.tensor
        plain = not ctx.use_lorentz and tensor is not None
        loss = material_loss_operands(ctx.materials,
                             eps=tensor.eps if plain else None,
                             inv=tensor.inv_eps if plain else None)
    return kernel_context(ctx), loss


def scan_absorber(ctx, invariants, carry, grid, *, frame=None):
    """Lorentz already carries Ca and Cb. Keep the independent plain CPML
    correction on its faces so reverse scan needs no second set of grid operands.
    """
    if not ctx.use_cpml or ctx.use_debye or not ctx.use_lorentz:
        return {}
    from rfx.boundaries.cpml import face_curl
    curl = face_curl(grid, carry["fdtd"].ex, invariants["cpml_inv_eps_r"],
                     invariants["e_loss"], ctx.curl_boundary, frame)
    return dict(cpml_face_curl=curl, cpml_inv_eps_r=None, e_loss=None)


def apply_cpml_e_step(*args, debye=None, lorentz=None, **kwargs):
    """Take mixed coefficients inside the same step as the mixed E update."""
    grid = args[3]
    kwargs["e_loss"] = in_loop_loss(kwargs.get("e_loss"), grid.dt)
    if kwargs.get("e_curl_coeff") is None:
        kwargs["e_curl_coeff"] = dispersive_curl(debye, lorentz, grid.dt)
    from rfx.boundaries import cpml
    return cpml.apply_cpml_e(*args, **kwargs)


def graded_cpml_operands(materials, aniso_eps, *, use_cpml, use_debye, use_lorentz):
    """Select the graded update's pad permittivity and loss operands together."""
    from rfx.model.materials import edge_inverse_permittivity
    inv_eps_r = edge_inverse_permittivity(materials, dispersive=use_debye or use_lorentz) if use_cpml else None
    loss = (material_loss_operands(materials, eps=aniso_eps if not use_lorentz else None)
            if use_cpml and not use_debye else None)
    return inv_eps_r, loss
