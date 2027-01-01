"""Discrete-section contracts for MSL network extraction."""

from rfx.errors import RfxUnsupported
from rfx._traced_check import section_callback


def require_section_stencil(sim, *, launch=False):
    """MSL mode overlap requires the second-order Yee section operator."""
    if sim._stencil_order == 4 and launch:
        _section_refusal("msl_section_stencil_order", "use stencil_order=2", launch=True)
    if sim._stencil_order == 4:
        raise RfxUnsupported(
            "msl_section_stencil_order: MSL mode overlap requires "
            "stencil_order=2; use stencil_order=2, or raw run()/forward() "
            "without the S extraction.")


def require_section_boundaries(sim, *, launch=False):
    """Refuse boundary operators excluded from the section contract."""
    require_section_stencil(sim, launch=launch)
    if sim._boundary_spec.conformal_faces():
        _section_refusal("msl_section_conformal", "use Boundary(conformal=False)", launch=launch)
    from rfx.sources.msl_port import msl_axis_roles
    for port in sim._msl_ports:
        propagation, width, normal, _ = msl_axis_roles(port.direction)
        transverse = {width, normal}
        walls = [face for face in sim._boundary_spec.pmc_faces() if face[0] in transverse]
        if len(walls) > 1 or any(face[0] == normal for face in walls):
            _section_refusal("msl_section_transverse_pmc",
                             "keep one magnetic wall, across the strip's width and through its centre, "
                             "or model the full section", launch=launch)
        if transverse.intersection(sim._periodic_axes):
            _section_refusal("msl_section_transverse_periodic",
                             "model the full section without a transverse periodic closure", launch=launch)


class SectionRefusal(RfxUnsupported):
    """An operator without a section reference; ``remedy`` names it and what to change, for any port."""
    remedy = ""


def _section_refusal(name, remedy, *, launch=False):
    if launch:
        raise RfxUnsupported(f"{name}: mode='eigenmode' cannot solve the line's mode here; {remedy}, or use mode='laplace'.")
    refusal = SectionRefusal(
        f"{name}: MSL mode overlap has no reference for this operator; "
        f"{remedy}, or use raw run()/forward() without the S extraction.")
    refusal.remedy = f"{name}: {remedy}"
    raise refusal


def section_reference(section, frequencies, *, eps=None, sigma=None, mu=None, ratios=None, dtype=None, failures=None):
    """Zc, q and the transverse mode per volt with their implicit JVP and transpose.

    The tangent is a ``custom_linear_solve`` because JAX batches, transposes and pushes that one forward.
    With ``failures`` a bin without a mode is NaN and has no derivative.
    """
    from dataclasses import replace
    import jax
    import jax.numpy as jnp
    import numpy as np
    from rfx.core.jax_utils import is_tracer
    from rfx.measurement._msl_section_solve import host_reference
    e = section.eps if eps is None else eps
    s = section.sigma if sigma is None else sigma
    m = section.mu if mu is None else mu
    static = dict(frequencies=frequencies, widths=section.widths, differences=section.differences,
                  ds=section.ds, dt=section.dt, parameters=section.parameters, pec=section.pec,
                  conductor_edges=section.conductor_edges, offset=section.offset,
                  trace=section.trace, span=section.span)
    for name, operand in static.items():
        if any(map(is_tracer, jax.tree_util.tree_leaves(operand))):
            _section_refusal('msl_section_derivative', f'keep {name} fixed')
    values = jnp.stack((e, s, m, *(section.ratios if ratios is None else ratios)))
    section = replace(section, eps=None, sigma=None, mu=None, ratios=None, port=None, moved=None)
    result_dtype = np.dtype(dtype or (np.complex128 if jax.config.x64_enabled else np.complex64))
    bins = len(frequencies)
    size = 2 + 4 * int(np.prod(e.shape[1:]))
    result_shape = jax.ShapeDtypeStruct((size, bins), result_dtype)
    factors: dict | None = {} if is_tracer(values) else None
    def evaluate(value):
        return host_reference(section, frequencies, np.asarray(value), factors=factors, failures=failures)[0].astype(result_dtype)
    def push(value, tangent):
        def host(v, t):
            _, delta, _ = host_reference(section, frequencies, np.asarray(v), direction=np.asarray(t, dtype=float), factors=factors, failures=failures)
            return delta.astype(result_dtype)
        return section_callback(host, result_shape, value, tangent, vmap_method='sequential')
    def pull(value, cotangent):
        def host(v, c):
            _, gradient, _ = host_reference(section, frequencies, np.asarray(v), cotangent=np.asarray(c, dtype=complex), factors=factors, failures=failures)
            return gradient.astype(np.asarray(v).dtype)
        return section_callback(host, jax.ShapeDtypeStruct(value.shape, value.dtype),
                                value, cotangent, vmap_method='sequential')
    @jax.custom_jvp
    def first_order(value):
        return value
    @first_order.defjvp
    def second_order(primals, tangents):
        _section_refusal('msl_section_second_derivative', 'take first derivatives only')
    def transposable(value, tangent):
        """``push`` as the solve of a unit triangular system: (t, 0) gives (t, push t), its transpose adds ``pull``."""
        inputs, parts = value.size, (2, *result_shape.shape)
        real = np.zeros((), result_dtype).real.dtype
        def solve(_, padded):
            delta = push(value, padded[:inputs].reshape(value.shape).astype(value.dtype))
            return padded.at[inputs:].add(jnp.stack((delta.real, delta.imag)).ravel())
        def solve_transpose(_, padded):
            c = padded[inputs:].reshape(parts)
            return padded.at[:inputs].add(pull(value, jax.lax.complex(c[0], -c[1])).ravel().astype(real))
        t = tangent.ravel().astype(real)
        padded = jnp.concatenate((t, jnp.zeros(2 * size * bins, real)))
        delta = jax.lax.custom_linear_solve(lambda x: x, padded, solve, solve_transpose)[inputs:].reshape(parts)
        return jax.lax.complex(delta[0], delta[1])
    @jax.custom_jvp
    def reference(value):
        return section_callback(evaluate, result_shape, value, vmap_method='sequential')
    @reference.defjvp
    def differential(primals, tangents):
        value, = primals
        tangent, = tangents
        return reference(value), transposable(first_order(value), tangent)
    result = reference(values) if is_tracer(values) else jnp.asarray(evaluate(values))
    return result[0], result[1], result[2:].T.reshape(bins, 4, *e.shape[1:])
