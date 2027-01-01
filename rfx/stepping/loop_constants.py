"""Operands formed once for plain calls and eligible default GPU gradients."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal import _realized
from rfx.core.jax_utils import holds_everywhere, is_plain_call, may_be_forward_mode


def _default_platform():
    device = jax.config.jax_default_device
    if device is None:
        return jax.default_backend()
    return device if isinstance(device, str) else device.platform


@dataclass(frozen=True)
class _TransformedGPUDefault:
    """A pending forward default, truthy like the original True until the step is prepared."""

    segmented: bool
    gradient: str
    snapshot: bool
    distributed: bool
    design_box: bool
    ringdown: bool


def forward_checkpoint(options):
    """Keep explicit booleans and capture the caller's defaults before setup can change the device.

    With ``jax_enable_x64`` the uniform E update computes in float64 between its float32 fields. A stored step would
    keep those values and need up to twice the memory, so the step is recomputed there.
    """
    if options["checkpoint"] is not None:
        return options["checkpoint"]
    if (_default_platform() not in ("gpu", "cuda", "rocm") or jax.config.jax_enable_x64
            or is_plain_call() or may_be_forward_mode()):
        return True
    return _TransformedGPUDefault(
        segmented=options["checkpoint_segments"] is not None or options["checkpoint_every"] is not None,
        gradient=options["gradient"], snapshot=options["snapshot"] is not None,
        distributed=options["distributed"], design_box=options["design_box"] is not None,
        ringdown=options["ringdown"] is not None)


def _lossless_components(c):
    return (c is not None and c.tensor is None and len(c.eps_update) == len(c.sigma_update) == 3
            and all(jnp.result_type(eps) == jnp.float32 for eps in c.eps_update)
            and all(holds_everywhere(sigma, 0.0) for sigma in c.sigma_update))


def default_gpu_gradient(checkpoint, ctx, materials, dtype):
    """Select the unsegmented forward checkpoint default under reverse-mode autodiff or a compiled call
    on one GPU for float32 fields, without snapshots, design boxes, ringdown, Bloch, dispersion,
    Kerr, spectra on planes or extra step physics. Require isotropic components without a tensor, concrete zero edge
    conductivity, unit permeability and unit E/H stretch wherever CPML is present. Permittivity may be traced.
    """
    from rfx.boundaries.cpml import unit_kappa

    if (not isinstance(checkpoint, _TransformedGPUDefault) or checkpoint.segmented
            or checkpoint.gradient != "autodiff" or checkpoint.snapshot or checkpoint.distributed
            or checkpoint.design_box or checkpoint.ringdown or dtype != jnp.float32):
        return False
    if (_realized.ACTIVE is not None or ctx.use_debye or ctx.use_lorentz or getattr(ctx, "use_kerr", False)
            or ctx.use_lumped_rlc or ctx.use_sheet_impedance or ctx.use_waveguide_ports or ctx.use_tfsf
            or getattr(ctx, "bloch", None) is not None or ctx.use_pec_edges or ctx.use_pec_occupancy
            or ctx.use_dft_planes or ctx.use_flux_monitors or ctx.use_ntff or ctx.use_current_moments
            or ctx.use_design_box or getattr(ctx, "use_design_occupancy", False)
            or materials.eps_r_cells_xyz is not None or materials.sigma_cells_xyz is not None):
        return False
    c = materials.components
    if not _lossless_components(c) or len(c.mu_update) != 3 or not all(holds_everywhere(mu, 1.0) for mu in c.mu_update):
        return False
    return not ctx.use_cpml or unit_kappa(ctx.cpml_params)


def _coefficients(c, dt):
    from rfx.core.small_loss import _component_loss_coeffs
    return _component_loss_coeffs((c.eps_update, c.sigma_update), dt)


def gradient_operands(ctx, kernel, invariants):
    """Install the complete set of operands on the kernel grid, after any padding.

    The loss factor is one zero, not an array per component: these media are lossless. As an array it would follow a
    traced permittivity, so the loop would read it and the derivative would store E at every step for it.
    The permeability of one stays an array: without it XLA joins the H and E updates into one kernel at some sizes,
    which cannot write in place and copies all six fields at every step.
    """
    from rfx.boundaries.cpml import omit_kappa
    if ctx.use_cpml:
        p = ctx.cpml_params
        magnetic = None if p.magnetic is None else omit_kappa(p.magnetic)
        ctx = replace(ctx, cpml_params=omit_kappa(p)._replace(magnetic=magnetic))
    _, cb = _coefficients(kernel.components, ctx.dt)
    invariants["loop_coefficients"] = (np.float32(0.0),) * 3, cb
    return ctx, kernel


def loop_coefficients(materials, dt):
    """The E update's (a, cb) before a plain lossless float32 loop, or None for in-step formation."""
    if _realized.ACTIVE is not None or not is_plain_call() or not _lossless_components(materials.components):
        return None
    return _coefficients(materials.components, dt)
