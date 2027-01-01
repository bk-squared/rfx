"""Device echo bounds from the volume material model used by a runner."""
from rfx.model.host_assembly import assembly_device, commit_to_device, single_committed_device
import jax
import jax.numpy as jnp
import numpy as np


def _live(value):
    return any(isinstance(v, jax.core.Tracer) for v in jax.tree.leaves(value))


def _up(value, steps=1):
    value = jax.lax.stop_gradient(jnp.asarray(value, dtype=jnp.float32))
    for _ in range(steps):
        value = jnp.nextafter(value, jnp.float32(jnp.inf))
    return value


def _outward_leaf(value, *, lower=False):
    if _live(value):
        return jax.lax.stop_gradient(jnp.asarray(value, jnp.float32))
    exact = np.asarray(value, np.float64)
    rounded = np.asarray(exact, np.float32)
    inward = rounded > exact if lower else rounded < exact
    direction = np.float32(-np.inf if lower else np.inf)
    rounded = np.where(inward, np.nextafter(rounded, direction), rounded)
    return jax.lax.stop_gradient(jnp.asarray(rounded, jnp.float32))


def _poles(spec):
    if spec is None:
        return ()
    poles, masks = spec
    masks = masks if isinstance(masks, (tuple, list)) else [masks] * len(poles)
    return tuple(zip(poles, masks))


def _strength(pole):
    return getattr(pole.kappa, 'si', pole.kappa)


def _response(pole, frequency, lorentz):
    values = (pole.omega_0, pole.delta, _strength(pole)) if lorentz else tuple(pole)
    xp = jnp if _live((values, frequency)) else np
    dtype = np.float64 if xp is np else jnp.float32
    omega = 2 * xp.pi * xp.asarray(frequency, dtype=dtype)
    if not lorentz:
        return xp.asarray(pole.delta_eps, dtype=dtype) / (1 + 1j * omega * xp.asarray(pole.tau, dtype=dtype))
    w0, delta, strength = values
    w0, delta, strength = (xp.asarray(v, dtype=dtype) for v in (w0, delta, strength))
    active = w0 != 0
    denominator = w0**2 - omega**2 + 2j * delta * omega
    return xp.where(active, strength / xp.where(active, denominator, 1.), 0.)


def _edge_bound(grid, medium, mu, freqs, configs):
    """Invert the stored ADE rows and bound each edge before taking the spatial maximum.

    In x = 4 sin(omega dt / 2)^2 the squared oscillator denominator is
    (r - (1-d/2)x)^2 + d^2 x (1 - x/4). Its minimum, with the last factor at the band's end, is the vertex
    clipped to the read band, or DC. Include the rounding of the stored
    restoring term when testing a band endpoint. A Debye row and Ohmic current
    fall with the frequency and are read at the lowest bin: conductivity
    averaged across a face is a Debye row of long relaxation, and its value at
    DC would grow without limit as the face nears a mesh plane.
    A band extending to DC has no finite delay for a conductor, just as
    for Drude. The energy guard still uses the finite background index.
    """
    from rfx.core.yee import EPS_0
    from rfx.model.pole_stability import live_maximum
    if freqs is None or not len(freqs):
        raise ValueError('the dispersive material read band is unavailable')
    traced = _live((medium, freqs))
    xp, dtype = (jnp, jnp.float32) if traced else (np, np.float64)
    bins = xp.asarray(freqs, dtype)
    lo, hi = 2 * xp.pi * bins.min(), 2 * xp.pi * bins.max()
    unit = xp.finfo(dtype).eps
    left = (lo * grid.dt)**2
    responses = []
    unbounded = resonance = False
    for axis in range(3):
        def read(values):
            return xp.asarray(values[axis], dtype)

        sigma = xp.abs(read(medium.sigma))
        unbounded |= (lo <= 0) & xp.any(sigma != 0)
        response = xp.abs(read(medium.eps)) + sigma / xp.where(lo > 0, lo * EPS_0, xp.inf)
        if medium.debye:
            rate, beta = map(read, medium.debye)
            unbounded |= (lo <= 0) & xp.any((beta != 0) & (rate == 0))
            below = xp.hypot(rate, (1 - rate / 2) * xp.sqrt(left))
            response += xp.sum(2 * xp.abs(beta) / EPS_0 / xp.where((beta != 0) & (below > 0), below, xp.inf), axis=0)
        if medium.lorentz:
            d, r, b = map(read, medium.lorentz)
            active = b != 0
            unbounded |= xp.any(active & (r == 0))
            guard = (np.finfo(np.float32).eps + 8 * unit) * r
            low, high = (4 * xp.sin(w * grid.dt / 2)**2 for w in (lo, hi))
            resonance |= xp.any(active & (r > 0) & (d == 0) & (r + guard >= low) & (r - guard <= high))
            a = 1 - d / 2
            x = xp.clip((r - .5 * d**2 / a) / a, low, high)
            residual = xp.maximum(0., xp.abs(r - a*x) - 8 * unit * (r + a*x))
            minimum = xp.minimum(r, xp.hypot(residual, d * xp.sqrt(x * (1 - high / 4))))
            size = xp.abs(b) / EPS_0 / xp.where(active & (r > 0), minimum, 1.)
            response += xp.sum(xp.where(active & (r > 0), size, 0.), axis=0)
        responses.append(response)
    largest = xp.max(live_maximum(xp, responses, grid))
    if medium.lorentz:
        from rfx._traced_check import traced_check

        def check(inside):
            if inside:
                raise ValueError('an undamped Lorentz resonance lies inside the read band')

        traced_check("smoothed Lorentz poles", "read band", check, resonance)
    count = sum(rows[-1][0].shape[0] for rows in (medium.debye, medium.lorentz) if rows)
    index = jnp.sqrt(jnp.asarray(largest * (1 + (16 + count) * unit), jnp.float32) * jnp.max(jnp.abs(mu)))
    bound = bound_on_grid(grid, _up(jnp.maximum(1., index), 2), configs)
    return dict(bound, tau_max=jnp.where(unbounded, jnp.float32(jnp.inf), bound['tau_max']))


def realized_echo_bound(grid, materials, *, freqs=(), debye=None, lorentz=None,
                        smoothing_eps=(), waveguide_ports=(), valid=None, design_box=None):
    """Bound the volume index over {0} union [f_lo, f_hi] for any pole count.

    Per cell read sqrt(abs(mu)*(abs(eps_inf) + sum(mask_p*M_p))), where
    M_p is each pole's largest absolute susceptibility over that set.
    The band spans the supplied read bins. Debye M_p is abs(delta_eps);
    Lorentz M_p reads zero, both band ends and its own in-band peak.
    A nonzero Drude term leaves the background index unchanged. Its
    group speed can approach zero near cutoff, so the round-trip delay
    has no established finite upper bound, even with damping.

    Capacitor records and wire contour corrections do not describe echo paths.
    The magnetic wall behind a coaxial feed resistor is not entered either.
    The matching layer in front of that resistor is entered, so the bound of a
    PTFE line is 11 % longer than its fill alone gives.
    Smoothed poles use the realized ADE laws in _edge_bound. Ordinary
    smoothing also retains the dielectric shape envelope.
    Concrete pole maxima are evaluated in host float64; traced poles use
    float32 with relative margin eps32*(1+w0/(2*delta))
    per Lorentz pole. Traced read bins use device float32 samples and band
    tests, with eps32 for the Debye/background response plus
    eps32*(1+w0/delta) per Lorentz pole. Multiplication by this margin and
    the final upward ULP each add at most eps32 relative error.
    Without dispersion traced bins do not enter n_max.
    Each map cell contributes its own pole maximum.
    An undamped in-band resonance raises concretely. Traced zero Lorentz
    damping becomes infinity even outside the band, where its error margin
    is unbounded, so the device window judgement cannot pass.

    n_max is stop_gradient and rounded upward by one float32 ULP using
    nextafter(n, +inf). The device window is rounded downward by one float32
    ULP using nextafter(window, -inf). Concrete D and g retain host float64
    inside the delay calculation. All four returned leaves are stopped
    float32 JAX arrays: D is cast toward +inf and g toward -inf, retaining
    exactly representable values. For traced D,
    compensated width sums have relative error 2u+(m+2)u**2, u=eps32/2.
    Five u plus that second-order term covers sums and the 3D norm;
    D/(1-gamma) is rounded
    upward once. With D and g concrete the host forms 2D/(c*g) in float64 and
    rounds it upward to float32, so an eager and a compiled program multiply
    the same two float32 values once and give one tau_max; with D or g traced
    the delay is formed on the device. tau_max is stopped and rounded upward
    by four ULP to cover conversion, two products and division. The host requirement therefore
    cannot exceed the returned requirement; its margin is these stated
    errors plus the one-ULP n_max increment.
    """
    from rfx.core.yee import CellComponents
    from rfx.model.pole_stability import live_maximum
    from rfx.model.volume_medium import largest_permeability, smoothed_volume, wave_permittivity
    mu = jax.lax.stop_gradient(jnp.asarray(largest_permeability(materials), jnp.float32))
    configs = tuple(waveguide_ports.values() if hasattr(waveguide_ports, 'values')
                    else waveguide_ports or ())
    medium = smoothed_volume(materials)
    if medium is not None and (medium.debye or medium.lorentz):
        return _edge_bound(grid, medium, mu, freqs, configs)
    cells = wave_permittivity(materials)
    eps = jax.lax.stop_gradient(jnp.asarray(cells, jnp.float32))
    if isinstance(cells, CellComponents):
        if medium is not None and freqs is not None and len(freqs):
            from rfx.core.yee import EPS_0
            omega = 2 * jnp.pi * jnp.min(jnp.asarray(freqs, jnp.float32))
            loss = jnp.abs(jnp.asarray(medium.sigma, jnp.float32)) / jnp.where(omega > 0, omega * EPS_0, jnp.inf)
            eps = jnp.abs(eps) + loss
        eps = jnp.max(jnp.abs(eps), axis=0) if medium is None else live_maximum(jnp, jnp.abs(eps), grid)
    if design_box is not None:
        b = design_box.bounds
        window = tuple(slice(b[2*d], b[2*d+1]) for d in range(3))
        eps = eps.at[window].set(jnp.asarray(jax.lax.stop_gradient(design_box.eps_r), eps.dtype))
    dp, lp = _poles(debye), _poles(lorentz)
    traced_bins = bool(dp or lp) and _live(freqs)
    xp = jnp if traced_bins else np
    bins = xp.asarray(() if freqs is None or not (dp or lp) else freqs,
                      dtype=jnp.float32 if traced_bins else np.float64).reshape(-1)
    if not bins.size and configs:
        bins = np.unique(np.concatenate([np.asarray(cfg.freqs, np.float64) for cfg in configs]))
    if (dp or lp) and not bins.size:
        raise ValueError('the dispersive material read band is unavailable')
    response = jnp.abs(eps)
    for pole, mask in dp:
        xp = jnp if _live(tuple(pole)) else np
        maximum = jnp.asarray(xp.abs(pole.delta_eps), jnp.float32)
        response = response + (maximum if mask is None else jnp.where(mask, maximum, 0.))
    invalid = jnp.asarray(False)
    drude = False
    margin = jnp.float32(np.finfo(np.float32).eps if traced_bins else 0.)
    for pole, mask in lp:
        xp = jnp if traced_bins or _live((pole.omega_0, pole.delta, _strength(pole))) else np
        w0, delta = (xp.asarray(v, dtype=np.float64 if xp is np else jnp.float32) for v in (pole.omega_0, pole.delta))
        if _live(w0) or w0 == 0:
            strength = getattr(pole.kappa, 'value', pole.kappa)
            active = (w0 == 0) & (jnp.asarray(strength) != 0)
            if mask is not None:
                active = active & jnp.asarray(mask, dtype=bool)
            if valid is not None:
                active = active & valid
            drude = drude | jnp.any(active)
        peak = xp.sqrt(xp.maximum(w0**2 - 2 * delta**2, 0.)) / (2 * xp.pi)
        in_band = (peak >= bins.min()) & (peak <= bins.max())
        maximum = xp.abs(_response(pole, 0., True))
        for frequency in (bins.min(), bins.max(), xp.where(in_band, peak, 0.)):
            maximum = xp.maximum(maximum, xp.abs(_response(pole, frequency, True)))
        maximum = jnp.asarray(maximum, jnp.float32)
        response = response + (maximum if mask is None else jnp.where(mask, maximum, 0.))
        resonance = w0 / (2 * xp.pi)
        bad = (w0 > 0) & (delta == 0) & (resonance >= bins.min()) & (resonance <= bins.max())
        if xp is jnp:
            bad = bad | ((w0 > 0) & (delta == 0))
        if mask is not None:
            bad = bad & mask
        if not _live(bad) and np.any(bad):
            raise ValueError('an undamped Lorentz resonance lies inside the read band')
        invalid = invalid | jnp.any(bad)
        if xp is jnp:
            margin = margin + np.finfo(np.float32).eps * jnp.max(
                jnp.where(w0 > 0, 1 + w0 / jnp.where(
                    delta > 0, delta if traced_bins else 2 * delta, jnp.inf), 0.))
    values = jnp.sqrt(response * jnp.abs(mu))
    if valid is not None:
        values = jnp.where(valid, values, 0.)
    n = jnp.maximum(jnp.float32(1.), jnp.max(values))
    for shape_eps in smoothing_eps:
        n = jnp.maximum(n, jnp.sqrt(jnp.max(jnp.asarray(shape_eps, jnp.float32)) * jnp.max(mu)))
    n = _up(jnp.where(invalid, jnp.inf, n * (1 + margin)))
    bound = bound_on_grid(grid, n, configs)
    if lp:
        bound['tau_max'] = jnp.where(drude, jnp.float32(jnp.inf), bound['tau_max'])
    return bound


def bound_on_grid(grid, n, configs=(), *, group=None):
    """Geometry and time margin shared with the batched material reduction."""
    from rfx.measurement.record_end import echo_group_factor
    lengths, count = [], 0
    for axis in 'xyz':
        if axis == 'z' and getattr(grid, 'is_2d', False):
            lengths.append(0.)
            continue
        cells = grid.cells(axis)
        if axis not in getattr(grid, 'periodic_axes', ()):
            cells = cells[:-1]
        lo, hi = getattr(grid, f'pad_{axis}_lo'), getattr(grid, f'pad_{axis}_hi')
        cells = cells[lo:len(cells) - hi]
        count += len(cells)
        lengths.append(_compensated_sum(cells) if _live(cells) else np.sum(cells, dtype=np.float64))
    if _live(lengths):
        unit = np.finfo(np.float32).eps / 2
        gamma = 5 * unit + (count + 2) * unit**2
        distance = _up(jnp.linalg.norm(jnp.asarray(lengths)) / (1 - gamma))
    else:
        distance = np.asarray(np.linalg.norm(lengths), dtype=np.float64)
    if group is None:
        group = np.asarray(echo_group_factor(configs), dtype=np.float64)
    if _live(distance) or _live(group):
        tau = _up(2 * distance * n / (299792458.0 * group), 4)
    else:
        delay = 2 * np.asarray(distance, np.float64) / (299792458.0 * np.asarray(group, np.float64))
        tau = _up(_outward_leaf(delay) * n, 4)
    target = single_committed_device(n, configs)
    if target is None and (host := assembly_device()) is not None and single_committed_device(n) == host:
        target = single_committed_device(configs)
    bound = dict(D=_outward_leaf(distance), g=_outward_leaf(group, lower=True),
                 n_max=jax.lax.stop_gradient(jnp.asarray(n, jnp.float32)), tau_max=tau)
    return commit_to_device(bound, target)


def echo_delay_bound_on_grid(grid, bound):
    """Compatibility regridding of a supplied realized bound, without transport."""
    if bound.get('reason'):
        return bound
    result = bound_on_grid(grid, bound['n_max'], group=bound['g'])
    return dict(result, tau_max=_finite_only_if(bound['tau_max'], result['tau_max']))


def _finite_only_if(before, tau):
    """A medium without a finite delay keeps none, whatever length or group speed ``tau`` was formed with."""
    return jnp.where(jnp.isfinite(before), tau, jnp.asarray(before, jnp.float32))


def with_resolved_ports(bound, built, resolved):
    """``bound``, formed with the ports as ``built``, for the same ports as the step setup ``resolved`` them.

    The medium of a port's section and a wall that cuts its cells move its cutoff, and with it the group speed.
    """
    if not bound or bound.get('tau_max') is None or not resolved:
        return bound
    if [float(c.f_cutoff) for c in built] == [float(c.f_cutoff) for c in resolved]:
        return bound
    from rfx.measurement.record_end import echo_group_factor
    group = _outward_leaf(echo_group_factor(resolved), lower=True)
    tau = _up(2 * bound['D'] * bound['n_max'] / (299792458.0 * group), 4)
    return dict(bound, g=group, tau_max=_finite_only_if(bound['tau_max'], tau))


def runner_echo_bound(sim, grid, materials, *, freqs=None, debye=None, lorentz=None,
                      smoothing=False, waveguide_ports=(), valid=None, design_box=None,
                      declaration=False):
    """Use the attached edge law where available and cell specs on staircase runs.

    None for a design of another shape than its box, which the step setup refuses by name.
    """
    if design_box is not None and tuple(jnp.shape(design_box.eps_r)) != tuple(
            hi - lo for lo, hi in zip(design_box.bounds[::2], design_box.bounds[1::2])):
        return None
    shapes: tuple = ()
    if smoothing and not getattr(getattr(materials, "components", None), "smoothed_poles", False):
        from rfx.geometry.smoothing import smoothed_shape_pairs
        pairs = smoothed_shape_pairs(sim, grid)[0]
        shapes = tuple(eps for _, eps in pairs)
        if declaration and pairs and freqs is not None and len(freqs) and np.min(freqs) > 0:
            from rfx.model.materials import assembled_as_pec, with_components
            from rfx.model.tensor_operands import TensorOperands, _electric_edges
            if any(sim._resolve_material(e.material_name).sigma for e in sim._geometry if not assembled_as_pec(sim, e)):
                edges = _electric_edges(sim, grid, materials, pairs, True, sigma_given=False)
                materials = with_components(materials, grid, periodic=sim._periodic_flags(),
                                            tensor=TensorOperands.of(edges))
        if declaration or getattr(getattr(materials, "components", None), "smoothed_mu", False):
            shapes = (1., *shapes)
    if (freqs is None or not len(freqs)) and not waveguide_ports:
        freqs = (0., sim._freq_max)
    return realized_echo_bound(grid, materials, freqs=freqs, debye=debye, lorentz=lorentz,
                              smoothing_eps=shapes, waveguide_ports=waveguide_ports, valid=valid, design_box=design_box)


def runner_echo_and_decay_bounds(sim, grid, materials, *, freqs, energy_stop, **inputs):
    """Return the spectral bound and the guard for the active stop rule.

    A Drude medium has no finite echo delay, so a spectrum read there is never passed. The stored-energy stop
    needs no such delay: a wave still inside, however slow, keeps its energy in the fields and in the poles, and
    both are counted. It waits for the transit of the background. The radiated-power stop does not see that energy
    and keeps the spectral bound. Never attach the guard to the spectral result.
    """
    bound = runner_echo_bound(sim, grid, materials, freqs=freqs, **inputs)
    poles = getattr(getattr(materials, "components", None), "smoothed_poles", False)
    if energy_stop and (poles or inputs.get('lorentz') is not None) and not bound.get('reason'):
        return bound, bound_on_grid(grid, bound['n_max'], group=bound['g'])
    return bound, bound


def sharded_echo_bound(sim, grid, materials, sharded_grid, mesh, *, freqs=None,
                       debye=None, lorentz=None):
    """Reduce the staged volume arrays collectively, excluding alignment rows."""
    from dataclasses import replace
    from rfx.stepping.slab import cut
    from rfx.stepping.slab_view import uniform_slab_rows, stack_and_place
    wrapped = sharded_grid.step_kind == 'wrapped'
    layout = sharded_grid.layout

    def stage(value, kind):
        if wrapped:
            return stack_and_place(value, uniform_slab_rows(layout), mesh, outside=0.)
        return cut(value, layout, kind, mesh=mesh)

    def spec(source):
        rows = []
        masks = []
        for pole, mask in _poles(source):
            fields = {}
            for name in ('delta', 'kappa'):
                value = getattr(pole, name, None)
                if getattr(value, 'ndim', 0) == 3:
                    fields[name] = stage(value, 'lumped')
            if fields:
                pole = pole._replace(**fields) if hasattr(pole, '_replace') else replace(pole, **fields)
            rows.append(pole)
            masks.append(None if mask is None else stage(mask, 'pole_mask'))
        return (rows, masks) if rows else None

    valid = stage(np.ones(grid.shape, dtype=bool), 'pole_mask').astype(bool)
    return runner_echo_bound(sim, grid, materials, freqs=freqs,
        debye=spec(debye), lorentz=spec(lorentz), valid=valid)


def refuse_echo_bound_under_trace():
    """Refuse the sim= helper inside jax.jit, whatever JAX's constant-folding setting."""
    from contextlib import nullcontext
    from rfx.core.jax_utils import compile_time_switch, is_tracer
    switch = compile_time_switch()
    with switch(False) if switch is not None else nullcontext():
        staged = is_tracer(jnp.zeros(()))
    if staged:
        raise NotImplementedError(
            "echo_delay_bound(sim=) reads a concrete declaration on the host and is refused inside "
            "jax.jit; call it outside the trace, or read the Result.settling_echo_bound that run() "
            "or forward() attaches")


def declared_echo_inputs(sim, grid):
    """Bound unsmoothed and smoothed runs by including the largest declared magnetic contrast."""
    sheets: list = []
    wires: list = []
    assemble = sim._assemble_materials_nu if hasattr(grid, "dx_arr") else sim._assemble_materials
    materials, debye, lorentz, *_ = assemble(grid, pec_sheets=sheets, pec_wires=wires)
    conductors = bool(sheets or wires)
    scene = "a scene with a PEC sheet or wire and " if conductors else "a scene with "
    route = ("size the record from the Result.settling_echo_bound that run() or forward() attaches, "
             "which a run of a few steps already holds")
    inputs = [name for name, present in (
        ("impedance ports", conductors and sim._port_sparameter_entries()),
        ("waveguide ports", sim._waveguide_ports),
        ("coaxial ports", sim._coaxial_ports),
        ("microstrip ports", sim._msl_ports),
        ("Floquet ports", sim._floquet_ports),
        ("lumped RLC elements", sim._lumped_rlc),
        ("dispersive media", debye is not None or lorentz is not None)) if present]
    if inputs:
        raise ValueError(f"{scene}{', '.join(inputs)}: the run builds inputs to its bound that the "
                         f"declaration does not hold; {route}")
    from rfx.geometry.smoothing import smoothed_shape_pairs
    shapes = smoothed_shape_pairs(sim, grid)[0]
    if any(not np.all(np.asarray(eps) > 0) for _, eps in shapes):
        raise ValueError(f"{scene}a smoothing shape whose eps_r is not a positive number: a smoothed "
                         f"run's permittivity has no bound from the declaration; {route}")
    from rfx.geometry._smoothing_refusal import admitted_magnetic_cut
    from rfx.errors import RfxUnsupported
    try:
        cut = admitted_magnetic_cut(sim, grid, shapes, True, False, None)
    except RfxUnsupported:
        cut = None
    if cut is not None:
        peak = max(float(mean.max()) for _, mean in cut.means)
        materials = materials._replace(mu_r=jnp.maximum(materials.mu_r, peak))
    return materials, debye, lorentz


def sweep_echo_bounds(grid, materials):
    """One volume reduction over all cells for every actual sweep member."""
    from rfx.model.volume_medium import largest_permeability, wave_permittivity
    eps = wave_permittivity(materials)
    n = _up(jnp.maximum(1., jnp.max(jnp.sqrt(jnp.abs(eps * largest_permeability(materials))),
                                  axis=tuple(range(1, eps.ndim)))))
    bound = bound_on_grid(grid, n)
    return tuple(dict(D=bound['D'], g=bound['g'], n_max=bound['n_max'][i],
                      tau_max=bound['tau_max'][i]) for i in range(len(n)))


def _compensated_sum(values):
    """Sum positive widths with the Kahan error bound used by bound_on_grid."""
    def add(carry, value):
        total, correction = carry
        adjusted = value - correction
        updated = total + adjusted
        return (updated, (updated - total) - adjusted), None
    return jax.lax.scan(add, (jnp.float32(0.), jnp.float32(0.)),
                        jnp.asarray(values, jnp.float32))[0][0]
