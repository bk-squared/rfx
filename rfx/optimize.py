"""Gradient-based inverse design using JAX autodiff.

Leverages jax.grad / jax.value_and_grad on the differentiable FDTD
pipeline (with jax.checkpoint) to optimize material layouts for
target electromagnetic responses.

Typical workflow:
    1. Define a parameterized material layout (design region).
    2. Define an objective function over SimResult (e.g., S11 < -10 dB).
    3. Call ``optimize()`` to run gradient descent.

Example
-------
>>> from rfx.optimize import optimize, DesignRegion
>>> region = DesignRegion(corner_lo=(0.01, 0.01, 0), corner_hi=(0.04, 0.04, 0.001),
...                       eps_range=(1.0, 4.4))
>>> result = optimize(sim, region, objective_fn, n_iters=50, lr=0.01)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfx.api import Simulation

from rfx._design_route import choose_design_route
from rfx.errors import AccuracyWarning, ConfigurationWarning
from rfx.stepping.step_count import steps_for_periods, uniform_steps_for_periods
from rfx._internal._precision import resolve_field_dtype
from rfx._traced_refusal import TracedStructureRefusal
from rfx._traced_inputs import NotJudgedTraced, host_loop
from rfx.optimizers import _Adam, _Request

import copy
import math
import operator
import warnings
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class DesignRegion:
    """Rectangular region where material parameters are optimizable.

    Parameters
    ----------
    corner_lo, corner_hi : (x, y, z) in metres
        Bounding box of the design region.
    eps_range : (eps_min, eps_max)
        Permittivity bounds.  The optimizer works in a continuous
        latent space and projects to this range via sigmoid.
    """
    corner_lo: tuple[float, float, float]
    corner_hi: tuple[float, float, float]
    eps_range: tuple[float, float] = (1.0, 12.0)


@dataclass
class OptimizeResult:
    """Result of an optimization run.

    Attributes
    ----------
    eps_design : (nx_d, ny_d, nz_d) float array
        Optimized permittivity in the design region.
    loss_history : list of float
        Objective value at each iteration.
    latent : jnp.ndarray
        Final latent parameters (pre-sigmoid).
    design_method : str
        "box" or "full": how the design was written into the runs.
    design_reason : str
        Why the whole grid was used.
    """
    eps_design: jnp.ndarray
    loss_history: list[float]
    latent: jnp.ndarray
    design_method: str = "full"
    design_reason: str = "requested"


def _latent_to_eps(latent: jnp.ndarray, eps_min: float, eps_max: float) -> jnp.ndarray:
    """Map unbounded latent parameters to bounded permittivity via sigmoid."""
    return eps_min + (eps_max - eps_min) * jax.nn.sigmoid(latent)


@dataclass(frozen=True)
class _PreparedScalarObjective:
    """Share one compiled evaluator and fallback decision across starts."""
    fun: Callable
    evaluate: Callable

    def __call__(self, x):
        return self.fun(x)


def _value_and_grad_with_fallback(fn: Callable, jit: bool, caller: str):
    """Compile once, falling back only for a first-call trace-time host read."""
    if isinstance(fn, _PreparedScalarObjective):
        return fn.evaluate
    return _jit_with_fallback(jax.value_and_grad(fn), jit, caller)


@dataclass
class _TraceFallback:
    """One host-read decision for gradient and endpoint evaluations."""
    use_eager: bool = False


def _jit_with_fallback(eager: Callable, jit: bool, caller: str, *, fallback=None):
    """Use the same first-call host-read fallback for either AD transform."""
    if not jit:
        return eager
    if fallback is None:
        fallback = _TraceFallback()
    compiled = jax.jit(eager)
    first_call = True

    def evaluate(*args, **kwargs):
        nonlocal first_call
        if fallback.use_eager:
            return eager(*args, **kwargs)
        if not first_call:
            return compiled(*args, **kwargs)
        first_call = False
        try:
            return compiled(*args, **kwargs)
        except (TracedStructureRefusal,
                NotJudgedTraced,
                jax.errors.ConcretizationTypeError,
                jax.errors.TracerArrayConversionError,
                jax.errors.TracerBoolConversionError,
                jax.errors.TracerIntegerConversionError) as exc:
            fallback.use_eager = True
            warnings.warn(
                f"{caller}: {type(exc).__name__}: {str(exc).splitlines()[0]}; "
                "the objective reads a traced value on the host; "
                "every iteration now recompiles the whole simulation (on a board-sized "
                "model most of the iteration's wall time); pass jit=False to choose "
                "this path without a warning, or make the objective traceable",
                ConfigurationWarning, stacklevel=2,
            )
            return eager(*args, **kwargs)

    return evaluate


def _adam_update(
    m, v, grad, it, lr, beta1=0.9, beta2=0.999, eps=1e-8, step_clamp=None,
):
    """Return the Adam step and updated moments; ``it`` is zero-based.

    When requested, cap the step's L2 norm before the caller subtracts it.
    """
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad ** 2
    m_hat = m / (1 - beta1 ** (it + 1))
    v_hat = v / (1 - beta2 ** (it + 1))
    step = lr * m_hat / (jnp.sqrt(v_hat) + eps)
    if step_clamp is not None:
        snorm = jnp.linalg.norm(step)
        step = jnp.where(snorm > step_clamp,
                         step * (step_clamp / snorm), step)
    return step, m, v


def _nonfinite_causes(values):
    """The likely causes of a non-finite loss or gradient. Finite values with a non-finite gradient have one more."""
    causes = ("dt above CFL, conformal=True at fine dx (a known NaN), PEC inside the CPML region, or a sub-cell PEC "
              "feature")
    if not bool(jnp.all(jnp.isfinite(values))):
        return f"the FDTD forward almost certainly diverged. Common causes: {causes}"
    return ("the objective itself is finite. Either it divides, or takes the root of, a very small number: in single "
            "precision the slope of a / b overflows when b is below about 1e-19, and a flux power is often below "
            "1e-25. Use rfx.power_ratio(a, b) for a ratio of two powers. Or the FDTD forward began to diverge. "
            f"Common causes: {causes}")


def _first_step(opt, state, value, grad):
    """The step ``opt`` takes from ``state``, and whether it is only a trial, from a copy that keeps no record."""
    request = _Request(state.x, need_grad=True, iterate=True)
    moved = copy.deepcopy(opt).tell(state, request, value, grad, None, None)
    trial = getattr(moved, "trial", None)
    step = np.asarray(moved.x if trial is None else trial, dtype=np.float64) - np.asarray(state.x, dtype=np.float64)
    return float(np.linalg.norm(step)), trial is not None


def _warn_held_by_floor(name, opt, state, loss, grad):
    """Say when a small objective meets a fixed floor of the optimizer and shortens its first step.

    The reference is the step for the same objective divided by its own size. The limit is half of it. The first
    point of GCMMA is a trial that it may shorten itself, by about ten for one variable, so its limit is a
    twentieth. An objective that is flat at the start, where the slopes of all variables together are below 1e-2
    of its size, is not judged: the start may be its minimum. Nor is one whose typical slope exceeds 1e-4, ten
    times the largest floor.
    Return whether the warning was given.
    """
    from rfx._warning_origin import user_stacklevel
    size, slopes = abs(float(loss)), jnp.abs(grad)
    if not 0 < size < 1 or float(jnp.sum(slopes)) < 1e-2 * size or float(jnp.median(slopes)) > 1e-4:
        return False
    step, _ = _first_step(opt, state, loss, grad)
    free, trial = _first_step(opt, state, loss / size, grad / size)
    if not step < (0.05 if trial else 0.5) * free:
        return False
    share = f"about {step / free:.2g}" if step >= 1e-3 * free else "less than 0.001"
    warnings.warn(
        f"{name}: the objective is a small number ({float(loss):.3g} at the start), and fixed floors in the optimizer "
        f"shorten its steps: the first {'trial ' if trial else ''}step is {share} of the step for the same objective "
        f"divided by {size:.3g}. If the design stays near its start, divide the objective by a fixed reference in its "
        "own units, such as the incident power or the value of a first design.", ConfigurationWarning,
        stacklevel=user_stacklevel())
    return True


def _run_optimizer(
    opt, fun, x0, bounds, *, n_iters, m=0, jacobian="rev", jit,
    verbose=False, it_count=None, keep_iterates=False, name="optimize", point_map=None,
    held=None,
):
    """Run one start, returning x, f0 history, optional iterates and solve counts.

    With point_map, record the physical input alongside each objective value.
    Several starts share the list ``held``, so that one of them warns of a small objective.
    The optimizer and its gradients stay in the original coordinates.
    Solve counts measure mathematical solves including non-finite evaluations, excluding tracing and retries.
    """
    n_iters = operator.index(n_iters)
    if bounds is not None and not opt.native_box:
        raise ValueError('Bounds require an optimizer with native_box=True')
    if m < 0:
        raise ValueError("m must be nonnegative")

    def mapped_objective(x):
        point = point_map(x)
        return fun(point), point

    objective = fun if point_map is None else mapped_objective
    if m == 0:
        if point_map is None:
            evaluate = _value_and_grad_with_fallback(fun, jit, name)
        else:
            evaluate = _jit_with_fallback(jax.value_and_grad(objective, has_aux=True), jit, name)
    else:
        if jacobian not in ("rev", "fwd"):
            raise ValueError("jacobian must be 'rev' or 'fwd'")

        def with_values(x):
            result = objective(x)
            values = result if point_map is None else result[0]
            return values, result

        transform = jax.jacrev if jacobian == "rev" else jax.jacfwd
        evaluate = _jit_with_fallback(transform(with_values, has_aux=True), jit, name)

    state = opt.init(x0, bounds)
    latent = state.x
    last_good = latent
    loss_history: list[float] = []
    iterates: list | None = [] if keep_iterates else None
    solves = {"forward": 0, "reverse": 0, "forward_mode": 0}
    value_only = None
    it = 0
    while it < n_iters:
        req = opt.ask(state)
        if req.iterate != req.need_grad:
            raise NotImplementedError('The optimizer loop requires iterate=True and need_grad=True')
        latent = req.x
        if not req.need_grad:
            if value_only is None:
                value_only = _jit_with_fallback(objective, jit, name)
            result = value_only(req.x)
            grad = cons_grads = None
            solves["forward"] += 1
        elif m == 0:
            result, grad = evaluate(req.x)
            cons_grads = None
            solves["forward"] += 1
            solves["reverse"] += 1
        else:
            jac, result = evaluate(req.x)
            grad, cons_grads = jac[0], jac[1:]
            if jacobian == "rev":
                solves["forward"] += 1
                solves["reverse"] += m + 1
            else:
                solves["forward_mode"] += req.x.size

        values, point = (result, latent) if point_map is None else result
        loss, cons_values = (values, None) if m == 0 else (values[0], values[1:])
        finite = bool(jnp.isfinite(loss))
        if point_map is not None:
            finite = finite and bool(jnp.all(jnp.isfinite(point)))
        if req.need_grad:
            finite = finite and bool(jnp.all(jnp.isfinite(grad)))
        if m > 0:
            finite = finite and bool(jnp.all(jnp.isfinite(cons_values)))
            if req.need_grad:
                finite = finite and bool(jnp.all(jnp.isfinite(cons_grads)))
        if not finite:
            warnings.warn(
                f"{name}: non-finite loss/gradient (NaN or Inf) at iteration "
                f"{it} — {_nonfinite_causes(values)}. Stopping early and "
                f"returning the last finite design (from before iteration "
                f"{it}).", AccuracyWarning,
                stacklevel=2,
            )
            latent = last_good
            break

        if not req.iterate:
            state = opt.tell(state, req, loss, grad, cons_values, cons_grads)
            latent = state.x
            continue

        last_good = latent
        if it_count is not None:
            it_count[0] = it + 1
        loss_val = float(loss)
        loss_history.append(loss_val)
        if iterates is not None:
            iterates.append(point)
        if it == 0 and m == 0 and not (held and any(held)):
            warned = _warn_held_by_floor(name, opt, state, loss, grad)
            if held is not None:
                held.append(warned)

        state = opt.tell(state, req, loss, grad, cons_values, cons_grads)
        latent = state.x

        if verbose and (it % 10 == 0 or it == n_iters - 1):
            print(f"  iter {it:4d}  loss = {loss_val:.6e}")
        it += 1

    return latent, loss_history, iterates, solves


def _adam_multistart(
    cost_fn: Callable,
    latent_inits,
    *,
    n_iters: int,
    lr: float,
    best_iterate: bool = False,
    step_clamp: float | None = None,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps_adam: float = 1e-8,
    verbose: bool = False,
    it_count: list | None = None,
    jit: bool = True,
):
    """Best-of multi-start Adam with optional best-iterate + step-clamp.

    Generic promotion of the MSL open-stub example's ``_multistart_adam``.  The three knobs are all OPT-IN and, with a
    single
    start (``len(latent_inits) == 1``), ``best_iterate=False`` and
    ``step_clamp=None``, this runs the hand-rolled Adam loop with the exact
    same arithmetic as the legacy inline ``optimize()`` loop. With
    ``jit=False`` the path is byte-identical to before this helper existed
    (see ``tests/unit/autodiff/test_optimize_multistart.py`` bit-identity gate).

    Unlike the example, the step-clamp here is GENERIC: it bounds the L2
    norm of the DoF (latent) update vector, rescaling the whole step by
    ``step_clamp / ||step||`` when it overshoots (direction preserved).
    The example clamps a physical LENGTH move through a nonlinear
    ``latent_to_L`` and so needs a bisection; that specialization stays in
    the example.  For a latent-space step the rescale is exact — no
    bisection — and it reduces to ``|Δlatent| <= step_clamp`` in the
    scalar/identity case the example tests exercise.

    Parameters
    ----------
    cost_fn : callable(latent) -> scalar
        Differentiable scalar objective (``jax.value_and_grad`` is taken
        internally).  Pure in ``cost_fn`` so this is testable against a
        synthetic cost with no FDTD forward.
    latent_inits : sequence of latent arrays
        One optimization is run from each init; the best is returned.
        Element 0 is the "primary" start (``optimize()`` uses the caller's
        ``init_latent`` here so ``n_starts=1`` is the legacy single run).
    n_iters, lr : int, float
        Adam iterations per start and learning rate.
    best_iterate : bool
        If True, each start returns (and is scored by) its lowest-loss
        visited iterate rather than its final iterate.  Guards the sharp-
        null overshoot the GPU run caught.
    step_clamp : float or None
        If set (>0), clamp the L2 norm of each latent update to this value.
    it_count : list([int]) or None
        Optional mutable one-element counter threaded from ``optimize()``
        so the ``forward()`` first-call banner fires exactly once.
    jit : bool
        Wrap ``jax.value_and_grad(cost_fn)`` in ``jax.jit`` once per call
        by default; see :func:`optimize`. First-call host-read tracing errors
        fall back to the eager loop with one warning. ``jit=False`` is eager.

    Returns
    -------
    (best_latent, best_loss_history, all_loss_histories, best_start)
        ``best_latent`` is the winning start's final iterate (or its best
        visited iterate when ``best_iterate=True``).  ``best_loss_history``
        is that start's per-iteration loss list.

    Raises
    ------
    RuntimeError
        Only for multiple starts when no eligible design has finite loss.
        A single start preserves the legacy
        fail-soft contract (warn + return the last finite design).
    """
    if step_clamp is not None and step_clamp <= 0:
        raise ValueError(f"optimize: step_clamp must be > 0, got {step_clamp}")

    fallback = _TraceFallback()
    endpoint = None
    if len(latent_inits) > 1 and not best_iterate:
        endpoint = _jit_with_fallback(cost_fn, jit, "optimize", fallback=fallback)
    cost_fn = _PreparedScalarObjective(
        cost_fn, _jit_with_fallback(jax.value_and_grad(cost_fn), jit, "optimize",
                                   fallback=fallback),
    )

    held: list[bool] = []

    def _run_one(init_lat):
        latent, loss_history, latents, _solves = _run_optimizer(
            _Adam(lr, beta1, beta2, eps_adam, step_clamp), cost_fn, init_lat, None,
            n_iters=n_iters, m=0, jit=jit, verbose=verbose, it_count=it_count,
            keep_iterates=best_iterate, held=held,
        )

        if loss_history:
            if best_iterate:
                best_i = int(np.argmin(np.asarray(loss_history)))
                ret_latent = latents[best_i]
                score = loss_history[best_i]
            elif endpoint is not None:
                ret_latent = latent
                score = float(endpoint(latent)) if bool(jnp.all(jnp.isfinite(latent))) else None
            else:
                ret_latent = latent
                score = loss_history[-1]
        else:
            ret_latent = latent
            score = None
        return loss_history, ret_latent, score

    all_histories: list[list[float]] = []
    results = []
    for init_lat in latent_inits:
        lh, rl, sc = _run_one(init_lat)
        all_histories.append(lh)
        results.append((lh, rl, sc))

    eligible = [
        (i, r) for i, r in enumerate(results)
        if r[2] is not None and math.isfinite(r[2])
    ]
    if eligible:
        best_start, (best_lh, best_lat, _score) = min(
            eligible, key=lambda t: t[1][2]
        )
        return best_lat, best_lh, all_histories, best_start
    if len(latent_inits) == 1:
        lh, rl, _sc = results[0]
        return rl, lh, all_histories, 0
    if any(all_histories):
        raise RuntimeError("optimize multi-start: no finite final design and loss.")
    raise RuntimeError(
        f"optimize multi-start: all {len(latent_inits)} starts produced a "
        "non-finite loss at every iterate; no usable optimum."
    )


@host_loop
def optimize(
    sim: Simulation,
    region: DesignRegion,
    objective: Callable,
    *,
    n_iters: int = 50,
    lr: float = 0.01,
    init_latent: jnp.ndarray | None = None,
    n_steps: int | None = None,
    num_periods: float = 20.0,
    verbose: bool = True,
    skip_preflight: bool = False,
    checkpoint_every: int | None = None,
    emit_time_series: bool = True,
    n_warmup: int = 0,
    distributed: bool = False,
    port_s11_freqs: object | None = None,
    checkpoint_segments: int | None = None,
    n_starts: int = 1,
    best_iterate: bool = False,
    step_clamp: float | None = None,
    seed: int = 0,
    jit: bool | None = None,
    design_method: str = "full",
) -> OptimizeResult:
    """Run gradient-based optimization on a design region.

    See also: rfx.minimize for problems with a few scalar parameters.

    Refuses simulations with refinement, as the underlying ``forward()``
    path has no subgridded solve.

    The optimizer holds fixed floors in the unit of the objective. For an objective far below one they shorten
    the steps, and the design can stay at its start; a ``ConfigurationWarning`` says so. Divide such an
    objective by a fixed reference.

    Parameters
    ----------
    sim : Simulation
        Base simulation (the design region overrides eps_r in its box).
    region : DesignRegion
        Design region specification.
    objective : callable(Result) -> scalar
        Objective function to minimize.  Must be JAX-differentiable
        through the simulation.
    n_iters : int
        Number of optimization iterations.
    lr : float
        Learning rate (Adam).
    init_latent : array or None
        Initial latent parameters.  If None, initialized to zeros
        (maps to midpoint of eps_range).
    n_steps : int or None
        Number of simulation timesteps per iteration. Controls memory
        usage — fewer steps = less memory for ``jax.grad``. If None,
        auto-computed from *num_periods*.
    num_periods : float
        Periods at freq_max for auto n_steps (default 20). Reduce to
        10 for lower memory usage with minimal accuracy loss.
    verbose : bool
        Print progress every 10 iterations.
    n_warmup : int
        Forwarded verbatim to ``sim.forward(n_warmup=...)`` at every
        iteration. On a non-uniform / distributed-non-uniform
        ``sim``, this trades an APPROXIMATE (truncated) gradient for
        reduced reverse-mode memory/compute — see ``Simulation.forward``'s
        own ``n_warmup`` docstring for the measured error curve; a design loop built on this
        objective inherits that
        bias, not just a single forward call, so verify the bias is
        acceptable for your loss window before using a nonzero value here.
        On a uniform-mesh ``sim`` it raises ``NotImplementedError``. Default ``0`` (no
        warmup split, full gradient).
    port_s11_freqs : array-like or None
        Frequencies (Hz) at which to accumulate per-port V/I DFTs in the
        JIT scan body so that ``result.s_params`` is populated with
        wave-decomposition |S11| values.  Required when the objective is
        :func:`minimize_s11_at_freq_wave_decomp`.
    checkpoint_segments : int or None
        If set, route ``sim.forward`` through the segmented-checkpoint
        path which trades ≈2× compute for ≈√n_steps memory.
        Must divide ``n_steps``; useful when ``n_steps`` is large enough
        that the linear-memory scan would OOM.  ``None`` (default)
        preserves the legacy per-step ``jax.checkpoint`` behaviour.

        Works on one device on a uniform or a graded mesh;
        ``distributed=True`` raises ``NotImplementedError``. There every
        step is stored, on either mesh, unless ``checkpoint_every`` gives a
        number of steps.
    n_starts : int
        Number of random-initialized restarts (opt-in; default 1 = the
        legacy single run).  Start 0 always uses ``init_latent`` (so
        ``n_starts=1`` is byte-identical to before this parameter existed);
        starts 1..N-1 draw i.i.d. standard-normal latents from ``seed``.
        The best restart by final loss (or best-visited loss when
        ``best_iterate=True``) is returned. With multiple starts, scoring
        final designs adds one forward per eligible start and can compile
        a separate value-only function. Scores stay out of loss_history.
    best_iterate : bool
        If True, return the lowest-loss iterate visited during the run
        rather than the final iterate (default False = final iterate =
        legacy behaviour).  Guards against overshooting a sharp null.  Selection
        among ``n_starts`` restarts uses the same
        best-visited loss when this is True.
    step_clamp : float or None
        If set (>0), clamp the L2 norm of each Adam latent update to this
        value, rescaling the whole step (direction preserved) when it
        overshoots.  Default None = unclamped = legacy behaviour.  Generic
        analogue of the example's physical-length clamp.
    seed : int
        PRNG seed for the extra ``n_starts`` restart inits (deterministic /
        reproducible).  Unused when ``n_starts=1``.
    jit : bool or None
        Default None means True without ``distributed`` and False with it.
        True compiles the loss and gradient once per call, reused across
        iterations and starts; first-call host-read tracing errors fall back
        to eager execution with one warning naming the reason. ``jit=False``
        selects the eager loop without a fallback warning. A multi-device run
        on GPUs refuses an enclosing jit, so ``distributed=True`` stays eager
        unless ``jit=True`` is passed. A wire port with a conductor and a
        traced ``dz_profile`` does not trace under jit.

        The jitted loss and gradient can differ from the eager ones in the
        last float32 bits, because XLA compiles the whole step as one
        program. Measured on CPU in float32 ULP at the peak of each array
        (``max|eager - jitted|`` over the spacing at ``max|eager|``): 0 to 9
        in the loss and up to ~20 in a design-region gradient on the models
        tested, and ~150 in the loss of a waveguide-port model. These are
        measurements, not a bound: on a wire-port model where two parts of
        the objective's gradient partly cancel at the port cell, the
        whole-grid permittivity gradient differed by 12 to 56 ULP at the
        peak. The optimisation path can therefore drift from an eager run's
        at that level.
    design_method : str
        "full" (default) writes the design into the whole grid. "auto" uses the
        design box of :meth:`Simulation.forward`, whose gradient record holds the
        design's cells only, where the box computes the same model and its record is
        not estimated to be larger; elsewhere it uses the whole grid. The
        result's ``design_method`` ("box" or "full") says which one ran, and
        ``design_reason`` why the whole grid was used.

    Returns
    -------
    OptimizeResult
        For ``n_starts>1`` this is the winning restart's result
        (``loss_history`` is that restart's own trajectory).
    """
    if sim._boundary_spec.conformal_faces() and sim._has_pec_to_conform():
        raise NotImplementedError("optimize() refuses conformal PEC before time stepping")
    resolve_field_dtype(sim._precision)
    if n_starts < 1:
        raise ValueError(f"optimize: n_starts must be >= 1, got {n_starts}")
    sim._auto_preflight(skip=skip_preflight, context="optimize", read_freqs=port_s11_freqs)

    is_nonuniform = (
        sim._dz_profile is not None
        or sim._dx_profile is not None
        or sim._dy_profile is not None
    )
    if is_nonuniform:
        grid = sim._build_nonuniform_grid()
        from rfx.materials.thin_conductor import refuse_f0_sheets as _refuse_f0
        from rfx.model.wall_loss import refuse_wall_loss
        refuse_wall_loss(sim, "optimize() non-uniform design")
        _refuse_f0(sim._thin_conductors, "optimize() non-uniform design")
        _opt_sheets: list = []
        _opt_wires: list = []
        poles = False
        base_materials, _, _, base_pec_mask = sim._assemble_materials_nu(
            grid, pec_sheets=_opt_sheets, pec_wires=_opt_wires)
        _n_steps_auto = steps_for_periods(grid.dt, sim._freq_max, num_periods)
    else:
        grid = sim._build_grid()
        from rfx.materials.thin_conductor import refuse_f0_sheets as _refuse_f0
        from rfx.model.wall_loss import refuse_wall_loss
        refuse_wall_loss(sim, "optimize() design")
        _refuse_f0(sim._thin_conductors, "optimize() design")
        _opt_sheets, _opt_wires = [], []
        base_materials, debye, lorentz, base_pec_mask, _, _, kerr = sim._assemble_materials(
            grid, pec_sheets=_opt_sheets, pec_wires=_opt_wires)
        poles = any(part is not None for part in (debye, lorentz, kerr))
        _n_steps_auto = uniform_steps_for_periods(grid, sim._stencil_order, num_periods)

    from rfx._internal._axis_frame import box_index, solved_nodes
    from rfx._internal._periodic import interval_indices
    lo_idx, hi_idx = interval_indices(grid, region.corner_lo, region.corner_hi)
    region_nodes = solved_nodes(grid, lo_idx, hi_idx)
    design_window = box_index(region_nodes, grid.shape)
    design_shape = tuple(map(len, region_nodes))
    if not all(design_shape):
        raise ValueError(
            f"Design region is empty after clamping to interior "
            f"(lo_idx={lo_idx}, hi_idx={hi_idx}). Ensure the design "
            f"region does not lie entirely within the CPML boundary."
        )

    base_eps_r = base_materials.eps_r
    dtype = base_eps_r.dtype if init_latent is None else jnp.result_type(base_eps_r, init_latent)
    init_latent = (jnp.zeros(design_shape, dtype=dtype) if init_latent is None
                   else jnp.asarray(init_latent, dtype=dtype))
    base_eps_r = base_eps_r.astype(dtype)
    eps_min, eps_max = jnp.asarray(region.eps_range, dtype=dtype)
    _n_steps = n_steps if n_steps is not None else _n_steps_auto

    it_count = [0]
    route = choose_design_route(
        sim, grid, region, region_nodes, _n_steps, requested=design_method, poles=poles,
        settings=[name for name, value in (
            ("distributed", distributed), ("n_warmup", n_warmup), ("checkpoint_every", checkpoint_every),
            ("checkpoint_segments", checkpoint_segments)) if value])

    def forward(lat):
        """Forward pass: latent -> eps_override -> sim.forward() -> objective."""
        eps_design = _latent_to_eps(lat, eps_min, eps_max)

        if verbose and it_count[0] == 0:
            cells = grid.nx * grid.ny * grid.nz
            mesh_kind = "NU" if is_nonuniform else "uniform"
            print(f"  optimize: n_steps={_n_steps}, grid={grid.shape} "
                  f"({cells/1e6:.1f}M cells, {mesh_kind} mesh)")

        options = dict(
            pec_mask_override=base_pec_mask,
            n_steps=_n_steps,
            checkpoint_segments=checkpoint_segments,
            checkpoint_every=checkpoint_every,
            emit_time_series=emit_time_series,
            n_warmup=n_warmup,
            distributed=distributed,
            port_s11_freqs=port_s11_freqs,
            skip_preflight=True,
        )
        result = route.solve(
            lambda: sim.forward(eps_override=base_eps_r.at[design_window].set(eps_design),
                                checkpoint=None if distributed else True, **options),
            lambda: sim.forward(design_box=region, design_eps_override=eps_design, checkpoint=False, **options))
        import inspect
        sig = inspect.signature(objective)
        if 'ntff_box' in sig.parameters:
            return objective(result, ntff_box=result.ntff_box)
        return objective(result)

    latent_inits = [init_latent]
    if n_starts > 1:
        keys = jax.random.split(jax.random.PRNGKey(seed), n_starts - 1)
        latent_inits.extend(
            jax.random.normal(k, design_shape, dtype=dtype) for k in keys
        )

    best_latent, loss_history, _all_histories, _best_start = _adam_multistart(
        forward,
        latent_inits,
        n_iters=n_iters,
        lr=lr,
        best_iterate=best_iterate,
        step_clamp=step_clamp,
        verbose=verbose,
        it_count=it_count,
        jit=(not distributed) if jit is None else jit,
    )

    eps_design = _latent_to_eps(best_latent, eps_min, eps_max)
    return OptimizeResult(
        eps_design=eps_design,
        loss_history=loss_history,
        latent=best_latent,
        design_method=route.method,
        design_reason=route.reason,
    )



@dataclass
class GradientCheckResult:
    """Result of AD-vs-FD gradient comparison.

    Attributes
    ----------
    ad_grad : jnp.ndarray
        Gradient from reverse-mode autodiff.
    fd_grad : jnp.ndarray
        Gradient from central finite differences.
    relative_error : float
        max |ad - fd| / (max |ad| + max |fd| + 1e-30).
    """
    ad_grad: jnp.ndarray
    fd_grad: jnp.ndarray
    relative_error: float


@host_loop
def gradient_check(
    sim: Simulation,
    design_params: jnp.ndarray,
    objective_fn: Callable,
    *,
    eps: float = 1e-3,
    n_steps: int | None = None,
    num_periods: float = 20.0,
) -> GradientCheckResult:
    """Compare AD gradient with finite-difference gradient.

    Runs the simulation via ``sim.forward()`` with permittivity
    overrides derived from *design_params*, computes the gradient
    of *objective_fn* with respect to *design_params* using both
    reverse-mode AD and central finite differences, and returns
    the comparison.

    Parameters
    ----------
    sim : Simulation
        Configured simulation (ports, probes already added).
    design_params : jnp.ndarray
        Flat array of design parameters.  These are added element-wise
        to the baseline ``eps_r`` from ``sim._assemble_materials()``.
        Shape must broadcast with ``grid.shape``.
    objective_fn : callable(SimResult) -> scalar
        Differentiable objective function.
    eps : float
        Finite-difference perturbation (default 1e-3).
    n_steps : int or None
        Number of timesteps.  Passed to ``sim.forward()``.
    num_periods : float
        Periods at freq_max if *n_steps* is None.

    Returns
    -------
    GradientCheckResult
        Contains ad_grad, fd_grad, and relative_error.
    """
    resolve_field_dtype(sim._precision)
    grid = sim._build_realized_grid()
    from rfx.materials.thin_conductor import refuse_f0_sheets as _refuse_f0_gc
    from rfx.model.wall_loss import refuse_wall_loss
    refuse_wall_loss(sim, "gradient-check")
    _refuse_f0_gc(sim._thin_conductors, "gradient-check")
    assemble = (sim._assemble_materials_nu if sim._uses_nonuniform_mesh
                else sim._assemble_materials)
    base_materials, *_ = assemble(grid, pec_sheets=[], pec_wires=[])
    base_eps = base_materials.eps_r

    fwd_kw = {}
    if n_steps is not None:
        fwd_kw["n_steps"] = n_steps
    else:
        fwd_kw["num_periods"] = num_periods

    def loss_fn(params):
        eps_r = base_eps + params
        result = sim.forward(eps_override=eps_r, checkpoint=True, **fwd_kw)
        return objective_fn(result)

    ad_grad = jax.grad(loss_fn)(design_params)

    flat = design_params.ravel()
    fd_grad_flat = jnp.zeros_like(flat)
    n_params = flat.shape[0]

    for i in range(n_params):
        e_vec = jnp.zeros_like(flat).at[i].set(eps)
        p_plus = (flat + e_vec).reshape(design_params.shape)
        p_minus = (flat - e_vec).reshape(design_params.shape)
        f_plus = loss_fn(p_plus)
        f_minus = loss_fn(p_minus)
        fd_grad_flat = fd_grad_flat.at[i].set((f_plus - f_minus) / (2 * eps))

    fd_grad = fd_grad_flat.reshape(design_params.shape)

    ad_abs = float(jnp.max(jnp.abs(ad_grad)))
    fd_abs = float(jnp.max(jnp.abs(fd_grad)))
    diff = float(jnp.max(jnp.abs(ad_grad - fd_grad)))
    rel_err = diff / (ad_abs + fd_abs + 1e-30)

    return GradientCheckResult(
        ad_grad=ad_grad,
        fd_grad=fd_grad,
        relative_error=rel_err,
    )




@dataclass(frozen=True)
class ProgressiveStage:
    """One resolution stage in a progressive_optimize schedule.

    Attributes
    ----------
    dx : float
        Target cell size for this stage (metres). Passed to ``sim_factory``.
    n_iters : int
        Number of Adam iterations at this resolution.
    lr : float
        Learning rate for this stage (defaults to 0.01).
    num_periods : float
        Periods at freq_max for auto n_steps computation (default 20).
    n_steps : int or None
        Explicit step count override. None -> auto from ``num_periods``.
    """
    dx: float
    n_iters: int
    lr: float = 0.01
    num_periods: float = 20.0
    n_steps: int | None = None


@dataclass
class ProgressiveOptimizeResult:
    """Result of a progressive_optimize run.

    Attributes
    ----------
    stages : list of OptimizeResult
        Per-stage optimize() output, in schedule order.
    final_eps_design : jnp.ndarray
        Optimized permittivity at the finest stage's design-region shape.
    final_latent : jnp.ndarray
        Final latent at the finest stage's shape.
    loss_history : list of float
        Concatenated loss across all stages.
    stage_boundaries : list of int
        Iteration index where each stage starts (cumulative sum of
        ``n_iters``). Useful for plotting.
    """
    stages: list[OptimizeResult]
    final_eps_design: jnp.ndarray
    final_latent: jnp.ndarray
    loss_history: list[float]
    stage_boundaries: list[int]


@host_loop
def progressive_optimize(
    sim_factory: Callable[[float], Simulation],
    region: DesignRegion,
    objective: Callable,
    schedule: list[ProgressiveStage],
    *,
    init_latent: jnp.ndarray | None = None,
    interp_method: str = "linear",
    verbose: bool = True,
    skip_preflight: bool = False,
    checkpoint_every: int | None = None,
    emit_time_series: bool = True,
    n_warmup: int = 0,
    distributed: bool = False,
    jit: bool | None = None,
) -> ProgressiveOptimizeResult:
    """Progressive multi-resolution inverse design.

    Runs ``optimize()`` at each stage in ``schedule``, upsampling the
    latent between stages. Coarse stages produce a fast loss-landscape
    scan; finer stages refine on top.

    Parameters
    ----------
    sim_factory : callable(dx) -> Simulation
        Builds a Simulation at the given dx. Called once per stage.
    region : DesignRegion
        Design region in physical coordinates (resolution-independent).
    objective : callable(Result) -> scalar
        JAX-differentiable loss.
    schedule : list of ProgressiveStage
        Must be non-empty. Stages usually go coarse -> fine.
    init_latent : jnp.ndarray or None
        Initial latent at the FIRST stage's design-region shape.
        If None, optimize() initialises to zeros.
    interp_method : str
        Latent-upsample interpolation ("linear", "nearest", "cubic").
    verbose : bool
        Print per-stage progress banner.
    n_warmup : int
        Forwarded to each stage's ``optimize(..., n_warmup=...)`` call —
        see :func:`optimize`'s own ``n_warmup`` entry for the full
        behaviour: an approximation on non-uniform
        meshes, a fail-loud ``NotImplementedError`` on uniform ones.

    jit : bool or None
        Forwarded to each stage's :func:`optimize` (default None: compiled once
        per stage unless ``distributed``). First-call host-read tracing errors
        fall back with one warning per stage.

    Returns
    -------
    ProgressiveOptimizeResult

    Notes
    -----
    Each stage transfers its latent to the next grid's physical material
    cell centres. Outside the previous range the closest endpoint is
    held constant. High-wall storage takes the nearest inside value
    after interpolation and never contributes to a later stage.
    """
    if not schedule:
        raise ValueError("progressive_optimize: schedule must be non-empty")

    from rfx.model.design_transfer import design_centres, transfer_latent

    stage_results: list[OptimizeResult] = []
    loss_history: list[float] = []
    stage_boundaries: list[int] = [0]
    previous_centres = None

    for stage_idx, stage in enumerate(schedule):
        if verbose:
            print(f"\n=== stage {stage_idx + 1}/{len(schedule)}: "
                  f"dx={stage.dx * 1e3:.3f}mm, n_iters={stage.n_iters}, "
                  f"lr={stage.lr} ===")

        sim = sim_factory(stage.dx)
        resolve_field_dtype(sim._precision)

        is_nonuniform = (
            sim._dz_profile is not None
            or sim._dx_profile is not None
            or sim._dy_profile is not None
        )
        grid = (sim._build_nonuniform_grid()
                if is_nonuniform else sim._build_grid())

        from rfx._internal._axis_frame import solved_nodes
        from rfx._internal._periodic import interval_indices
        region_nodes = solved_nodes(grid, *interval_indices(grid, region.corner_lo, region.corner_hi))
        stage_shape = tuple(map(len, region_nodes))
        if not all(stage_shape):
            raise ValueError(
                f"progressive_optimize stage {stage_idx}: design region "
                f"collapses after CPML clamping at dx={stage.dx}"
            )

        centres = design_centres(grid, [r.start for r in region_nodes], stage_shape) if len(schedule) > 1 else None
        if previous_centres is None:
            stage_init = init_latent
            if stage_init is not None and stage_init.shape != stage_shape:
                stage_init = jax.image.resize(stage_init, shape=stage_shape, method=interp_method)
        else:
            stage_init = transfer_latent(
                stage_results[-1].latent, previous_centres, centres, stage_shape, interp_method,
            )
        stage_result = optimize(
            sim, region, objective,
            n_iters=stage.n_iters,
            lr=stage.lr,
            init_latent=stage_init,
            n_steps=stage.n_steps,
            num_periods=stage.num_periods,
            verbose=verbose,
            skip_preflight=skip_preflight,
            checkpoint_every=checkpoint_every,
            emit_time_series=emit_time_series,
            n_warmup=n_warmup,
            distributed=distributed,
            jit=jit,
        )

        stage_results.append(stage_result)
        loss_history.extend(stage_result.loss_history)
        stage_boundaries.append(stage_boundaries[-1] + len(stage_result.loss_history))
        previous_centres = centres

    return ProgressiveOptimizeResult(
        stages=stage_results,
        final_eps_design=stage_results[-1].eps_design,
        final_latent=stage_results[-1].latent,
        loss_history=loss_history,
        stage_boundaries=stage_boundaries,
    )
