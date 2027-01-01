"""Density-based topology optimization for differentiable FDTD.

Leverages ``jax.grad`` through the entire pipeline:
    density field -> permittivity -> FDTD -> objective -> gradient

This is the killer feature for a differentiable FDTD simulator: the
ability to optimize *arbitrary* material layouts (not just parametric
shapes) using gradient information from the full electromagnetic solve.

Typical workflow
----------------
>>> from rfx import Simulation
>>> from rfx.topology import TopologyDesignRegion, topology_optimize
>>> sim = Simulation(freq_max=10e9, domain=(0.05, 0.05, 0.025))
>>> sim.add_port((0.005, 0.025, 0.001), "ez")
>>> sim.add_probe((0.045, 0.025, 0.001), "ez")
>>> region = TopologyDesignRegion(
...     corner_lo=(0.01, 0.01, 0), corner_hi=(0.04, 0.04, 0.001),
...     material_bg="air", material_fg="fr4",
... )
>>> result = topology_optimize(sim, region,
...     objective=lambda r: -jnp.sum(r.time_series ** 2),
...     n_iterations=100)

Key concepts
------------
- **Density field**: Each cell in the design region has a continuous
  density rho in [0, 1].  rho=0 -> background material, rho=1 -> foreground.
- **Density filter**: Spatial averaging (cone kernel) enforces a minimum
  feature size and regularizes the optimization.
- **Threshold projection**: A smooth Heaviside pushes densities toward
  0 or 1 (binary), controlled by sharpness parameter beta.
- **Beta continuation**: Gradually increasing beta during optimization
  starts with a smooth (convex-ish) landscape and ends with near-binary.

The density filter uses at least float32 and preserves float64 densities.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfx.api import Simulation

from rfx._design_route import choose_design_route
from rfx.errors import AccuracyWarning, RfxRefusal
from rfx._internal._precision import resolve_field_dtype

from dataclasses import dataclass
from typing import Callable

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._precision import HIGHEST
from rfx._traced_inputs import host_loop
from rfx._warning_origin import user_stacklevel
from rfx.core.jax_utils import is_tracer
from rfx.optimize import _value_and_grad_with_fallback, _warn_held_by_floor
from rfx.optimizers import _Adam
from rfx.preflight.realization import release_inspection
from rfx.stepping.step_count import uniform_steps_for_periods


@dataclass(frozen=True)
class TopologyDesignRegion:
    """Density-based design region for topology optimization.

    Each cell in the region has a continuous density rho in [0, 1].
    rho=0 corresponds to *material_bg* (background) and rho=1 to
    *material_fg* (foreground). Between them the permittivity and the
    conductivity are interpolated, or the metal occupancy when one of the
    two is PEC. The two materials replace the materials that the model has in
    the region, their permeability and dispersion included. Metal that the
    model already has there stays, also at rho=0.

    A material with Debye, Lorentz or Drude poles or with ``chi3``, and two
    materials of different permeability, are refused: only permittivity and
    conductivity follow the density.

    Parameters
    ----------
    corner_lo, corner_hi : (x, y, z) in metres
        Bounding box of the design region.
    material_bg : str
        Background material name (from MATERIAL_LIBRARY).
    material_fg : str
        Foreground material name.
    filter_radius : float or None
        Radius (in metres) for the cone density filter.
        If None, no filtering is applied.
    beta_projection : float
        Initial sharpness of the threshold projection.
        beta=1 is gentle; beta>=64 is near-binary.
    min_feature_size : float or None
        Alias for filter_radius (diameter = 2 * filter_radius).
        If provided, overrides filter_radius.
    """
    corner_lo: tuple[float, float, float]
    corner_hi: tuple[float, float, float]
    material_bg: str = "air"
    material_fg: str = "pec"
    filter_radius: float | None = None
    beta_projection: float = 1.0
    min_feature_size: float | None = None

    @property
    def effective_filter_radius(self) -> float | None:
        """Return the filter radius, accounting for min_feature_size alias."""
        if self.min_feature_size is not None:
            return self.min_feature_size / 2.0
        return self.filter_radius


@dataclass(frozen=True)
class TopologyMaterialFields:
    """Material fields produced by the density pipeline."""
    eps: jnp.ndarray
    sigma: jnp.ndarray
    pec_occupancy: jnp.ndarray | None = None


def apply_density_filter(
    rho: jnp.ndarray, radius_cells: float, *, dtype=jnp.float32, periodic: tuple[bool, ...] | None = None,
) -> jnp.ndarray:
    """Cone-shaped density filter for minimum feature size control.

    Convolves the density field with a normalized cone kernel:
        w(r) = max(0, 1 - r/R)
    where R is the filter radius in cells.

    This is a standard technique from topology optimization (Bruns & Tortorelli,
    2001) that ensures smooth density fields and imposes a minimum length scale.

    Parameters
    ----------
    rho : array, shape (nx, ny) or (..., nx, ny, nz)
        Density field in [0, 1]. Leading axes select independent 3D layouts.
    radius_cells : float
        Filter radius in grid cells. Keep it static under JIT.
    dtype : dtype, optional
        Minimum filter precision, at least float32. A float64 density
        retains its precision when JAX 64-bit mode is enabled.
    periodic : tuple of bool, optional
        One flag per axis of a layout: True where it fills a whole period.
        There the filter reads across the seam, as on the repeated layout.

    Returns
    -------
    rho_filtered : same shape as rho, values in [0, 1]
    """
    if radius_cells < 0.5:
        return rho

    if rho.ndim < 2:
        raise ValueError(f"Density field must have at least two axes, got ndim={rho.ndim}")

    spatial = rho.shape[-3:]
    wraps = (False,) * len(spatial) if periodic is None else tuple(periodic)
    if len(wraps) != len(spatial) or not all(isinstance(flag, (bool, np.bool_)) for flag in wraps):
        raise ValueError(f"periodic={periodic} must hold one True or False per axis of a layout, {len(spatial)} here")
    batch = math.prod(rho.shape[:-3])
    work_dtype = jnp.promote_types(rho.dtype, jnp.promote_types(dtype, jnp.float32))
    r_int = math.ceil(radius_cells)
    ax = jnp.arange(-r_int, r_int + 1, dtype=work_dtype)
    coords = jnp.meshgrid(*([ax] * len(spatial)), indexing="ij")
    dist = jnp.sqrt(sum(coord**2 for coord in coords))
    kernel = jnp.maximum(0., 1. - dist / jnp.asarray(radius_cells, dtype=work_dtype))
    weights = kernel[None, None, ...]

    beyond = [(r_int, r_int) if flag else (0, 0) for flag in wraps]
    outside = [(0, 0) if flag else (r_int, r_int) for flag in wraps]

    def convolve(values):
        if any(wraps):
            values = jnp.pad(values, [(0, 0), (0, 0), *beyond], mode="wrap")
        return jax.lax.conv_general_dilated(
            values, weights, window_strides=(1,) * len(spatial),
            padding=outside, precision=HIGHEST,
        )

    layouts = jnp.asarray(rho, dtype=work_dtype).reshape((batch, 1, *spatial))
    support = convolve(jnp.ones((1, 1, *spatial), dtype=work_dtype))
    return (convolve(layouts) / support).reshape(rho.shape)


def _projection_weights(rho, beta, eta=0.5):
    """Return both sides of the normalized tanh projection.

    The foreground fraction is sinh(beta*rho) * cosh(beta*(1-eta))
    divided by sinh(beta) * cosh(beta*(rho-eta)). Factoring out the
    largest exponential keeps the exponents nonpositive. Reflecting rho
    and eta gives the background fraction even when the other rounds to 1.
    Works in at least single precision. A sharpness near zero uses the
    series of the quotient, whose limit is the identity.
    """
    kind = jnp.result_type(rho, beta, eta, jnp.float32)
    rho, beta, eta = (jnp.asarray(a, dtype=kind) for a in (rho, beta, eta))
    beta = jnp.abs(beta)
    gentle = beta < 1e-4
    steep = jnp.where(gentle, 1, beta)
    x = beta * (rho - eta)
    left = x <= 0
    tail = jnp.exp(2 * jnp.where(left, x, -x))
    span = jnp.expm1(-2 * steep)

    def series(argument):
        return 1 + argument / 2 * (1 + argument / 3 * (1 + argument / 4))

    def weight(distance, threshold, factor):
        fraction = jnp.where(gentle, distance * series(-2 * (beta * distance)) / series(-2 * beta),
                             jnp.expm1(-2 * (steep * distance)) / span)
        ratio = (1 + jnp.exp(-2 * (beta * threshold))) / (1 + tail)
        return fraction * ratio * factor

    fg = weight(rho, 1 - eta, jnp.where(left, tail, 1))
    bg = weight(1 - rho, eta, jnp.where(left, 1, tail))
    lower = fg <= bg
    return jnp.where(lower, fg, 1 - bg), jnp.where(lower, 1 - fg, bg)


def apply_projection(rho: jnp.ndarray, beta: float, eta: float = 0.5) -> jnp.ndarray:
    """Smooth Heaviside projection for binarization.

    Projects continuous densities toward 0 or 1 using:
        rho_proj = (tanh(beta*eta) + tanh(beta*(rho - eta)))
                   / (tanh(beta*eta) + tanh(beta*(1 - eta)))

    Parameters
    ----------
    rho : array
        Filtered density field, values in [0, 1].
    beta : float
        Sharpness parameter. beta=1 is gentle, beta>=64 is near-binary.
    eta : float
        Threshold level (default 0.5).

    Returns
    -------
    rho_projected : same shape, values in [0, 1]

    References
    ----------
    Wang, F., Lazarov, B. S., & Sigmund, O. (2011). On projection methods,
    convergence and robust formulations in topology optimization.
    """
    return _projection_weights(rho, beta, eta)[0]


def density_to_material_fields(
    rho: jnp.ndarray,
    eps_bg: float,
    eps_fg: float,
    filter_radius_cells: float | None = None,
    beta: float = 1.0,
    sigma_bg: float = 0.0,
    sigma_fg: float = 0.0,
    *,
    pec_bg: bool = False,
    pec_fg: bool = False,
    dtype=jnp.float32,
    periodic: tuple[bool, ...] | None = None,
) -> TopologyMaterialFields:
    """Convert density to differentiable material fields.

    For finite materials, linear interpolation starts at the nearer
    endpoint so rounding the contrast cannot erase a small endpoint value.
    Each weight is computed directly when small. In particular, a rounded
    foreground fraction of one may coexist with a small background weight.
    When one side of the interpolation is PEC, it instead keeps the
    non-conducting material properties and emits a relaxed conductor
    occupancy field for the solver-level PEC operator.

    The arithmetic uses at least float32 whatever the type of the density and
    the endpoints, and preserves float64 densities. ``periodic`` is that of
    :func:`apply_density_filter`.
    """
    rho_f = rho
    if filter_radius_cells is not None and filter_radius_cells >= 0.5:
        rho_f = apply_density_filter(rho, filter_radius_cells, dtype=dtype, periodic=periodic)
    rho_p, rho_bg = _projection_weights(rho_f, beta)

    if pec_bg and pec_fg:
        eps = jnp.full_like(rho_p, eps_bg)
        sigma = jnp.full_like(rho_p, sigma_bg)
        return TopologyMaterialFields(eps=eps, sigma=sigma, pec_occupancy=jnp.ones_like(rho_p))

    if pec_fg and not pec_bg:
        eps = jnp.full_like(rho_p, eps_bg)
        sigma = jnp.full_like(rho_p, sigma_bg)
        return TopologyMaterialFields(eps=eps, sigma=sigma, pec_occupancy=rho_p)

    if pec_bg and not pec_fg:
        eps = jnp.full_like(rho_p, eps_fg)
        sigma = jnp.full_like(rho_p, sigma_fg)
        return TopologyMaterialFields(eps=eps, sigma=sigma, pec_occupancy=rho_bg)

    def interpolate(bg, fg):
        kind = jnp.result_type(rho_p, bg, fg)
        bg, fg = jnp.asarray(bg, dtype=kind), jnp.asarray(fg, dtype=kind)
        contrast = fg - bg
        return jnp.where(
            rho_p <= 0.5, bg + rho_p * contrast, fg - rho_bg * contrast,
        )

    eps = interpolate(eps_bg, eps_fg)
    sigma = interpolate(sigma_bg, sigma_fg)
    return TopologyMaterialFields(eps=eps, sigma=sigma, pec_occupancy=None)


def density_to_eps(
    rho: jnp.ndarray,
    eps_bg: float,
    eps_fg: float,
    filter_radius_cells: float | None = None,
    beta: float = 1.0,
    sigma_bg: float = 0.0,
    sigma_fg: float = 0.0,
    periodic: tuple[bool, ...] | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Backward-compatible density -> (eps, sigma) helper.

    Filtering uses at least float32 and preserves float64 densities.
    ``periodic`` is that of :func:`apply_density_filter`.
    """
    fields = density_to_material_fields(
        rho,
        eps_bg,
        eps_fg,
        filter_radius_cells=filter_radius_cells,
        beta=beta,
        sigma_bg=sigma_bg,
        sigma_fg=sigma_fg,
        dtype='float32',
        periodic=periodic,
    )
    return fields.eps, fields.sigma


@dataclass
class TopologyResult:
    """Result of a topology optimization run.

    Attributes
    ----------
    density : jnp.ndarray
        Final (raw) density field in the design region.
    density_projected : jnp.ndarray
        Final density after filtering and projection.
    eps_design : jnp.ndarray
        Final permittivity distribution in the design region.
    history : list of float
        Objective value at each iteration.
    beta_history : list of float
        Projection sharpness at each attempt, including a failed last attempt.
    final_result : object or None
        ``None`` when returned by ``topology_optimize``. Simulation results
        remain inside the differentiated objective and are not retained;
        no additional forward simulation is run for the final design.
    design_method : str
        "box" or "full": how the design was written into the runs.
    design_reason : str
        Why the whole grid was used.
    """
    density: jnp.ndarray
    density_projected: jnp.ndarray
    eps_design: jnp.ndarray
    history: list[float]
    beta_history: list[float]
    final_result: object = None
    pec_occupancy_design: jnp.ndarray | None = None
    design_method: str = "full"
    design_reason: str = "requested"

    @property
    def loss_history(self) -> list[float]:
        """Alias for ``history``, consistent with ``OptimizeResult.loss_history``."""
        return self.history


_DEFAULT_BETA_SCHEDULE: list[tuple[int, float]] = [
    (0, 1.0),
    (30, 4.0),
    (60, 16.0),
    (80, 64.0),
]


def _projection_schedule(initial, schedule):
    """Keep only increases after the region's initial projection."""
    if schedule is not None:
        if not schedule:
            raise ValueError("beta_schedule must contain at least one entry")
        return schedule
    return [(0, initial)] + [
        (it, beta) for it, beta in _DEFAULT_BETA_SCHEDULE[1:] if beta > initial
    ]


def _get_beta(iteration: int, schedule: list[tuple[int, float]]) -> float:
    """Look up beta for the current iteration from a schedule.

    The schedule is a list of (iteration, beta) pairs. Beta is held
    constant until the next breakpoint.
    """
    beta = schedule[0][1]
    for it_break, b in schedule:
        if iteration >= it_break:
            beta = b
    return beta


def _region_permeability(region, background, foreground, pec_threshold) -> float:
    """The one permeability of the two materials; refuse what a density of permittivity and loss cannot carry."""
    fills = [(name, spec) for name, spec in ((region.material_bg, background), (region.material_fg, foreground))
             if spec.sigma < pec_threshold]
    for name, spec in fills:
        extra = [text for held, text in ((spec.debye_poles, "Debye poles"),
                                         (spec.lorentz_poles, "Lorentz or Drude poles"),
                                         (spec.chi3, "chi3")) if held]
        if extra:
            raise RfxRefusal(
                f"topology_optimize: the material {name!r} has {' and '.join(extra)}, and the density changes only the "
                "permittivity and the conductivity, so a cell filled with it would not behave as this material. "
                "Declare a material with the constant eps_r and sigma it has at the design frequency "
                "(add_material(name, eps_r=..., sigma=...)), and check the final design with the full material.")
    values = {name: float(spec.mu_r) for name, spec in fills}
    if len(set(values.values())) > 1:
        raise RfxRefusal(
            "topology_optimize: the density changes only the permittivity and the conductivity, and the two materials "
            f"differ in mu_r ({', '.join(f'{name!r}: {value:g}' for name, value in values.items())}). Use two "
            "materials of the same mu_r.")
    return next(iter(values.values()), 1.0)


def _name_partly_metal_cells(occupancy, beta):
    """Warn when the design that is handed back holds cells between empty and metal: each is solved as a loss.

    A traced design has no values to count, and nothing is said about it.
    """
    import warnings
    if is_tracer(occupancy) or is_tracer(beta):
        return
    metal = np.asarray(occupancy)
    partly = int(np.count_nonzero((metal > 1e-4) & (metal < 1 - 1e-4)))
    if partly:
        warnings.warn(
            f"topology_optimize: {partly} of {metal.size} design cells end partly metal (beta {float(beta):g}). The solver "
            "gives such a cell a loss that no metal has and that grows as the mesh is refined, so the objective is "
            "not that of a metal structure. Go on from this density with a larger beta (beta_schedule), then set "
            "each cell to 0 or 1 and check that design with forward(pec_occupancy_override=...).",
            AccuracyWarning, stacklevel=user_stacklevel())


@host_loop
def topology_optimize(
    sim: Simulation,
    design_region: TopologyDesignRegion,
    objective: Callable,
    *,
    n_iterations: int = 100,
    learning_rate: float = 0.01,
    beta_schedule: list[tuple[int, float]] | None = None,
    init_density: jnp.ndarray | None = None,
    verbose: bool = True,
    skip_preflight: bool = False,
    jit: bool = True,
    design_method: str = "full",
) -> TopologyResult:
    """Run density-based topology optimization.

    The optimizer holds fixed floors in the unit of the objective. For an objective far below one they shorten
    the steps, and the design can stay at its start; a ``ConfigurationWarning`` says so. Divide such an
    objective by a fixed reference.

    Optimizes a continuous density field within the design region to
    minimize an objective function, using gradient information from
    ``jax.value_and_grad`` through the full FDTD pipeline.

    Uses Adam (rfx's own update) for the optimizer.

    Parameters
    ----------
    sim : Simulation
        Base simulation (the design region overrides eps_r in its box).
    design_region : TopologyDesignRegion
        Region and material specification.
    objective : callable(Result) -> scalar
        Objective function to minimize.  Must be JAX-differentiable
        through the simulation.
    n_iterations : int
        Number of optimization iterations.
    learning_rate : float
        Learning rate for Adam optimizer.
    beta_schedule : list of (iteration, beta) or None
        An explicit schedule takes precedence over the region's sharpness.
        Otherwise start at beta_projection and increase to 4, 16 and 64
        at iterations 30, 60 and 80, skipping values already reached.
    init_density : array or None
        Initial density field.  If None, initialized to 0.5 everywhere
        (uniform mixture of bg and fg materials). For an active cone
        filter, omit the storage plane at each unpadded high wall.
    verbose : bool
        Print progress every 10 iterations.

    jit : bool
        Default True compiles the loss and gradient once across iterations
        and beta values. First-call host-read tracing errors fall back with
        one warning. ``jit=False`` selects the eager loop without that warning.
    design_method : str
        "full" (default) writes the design into the whole grid. "auto" uses the
        design box of :meth:`Simulation.forward`, whose gradient record holds the
        design's cells only, where the box computes the same model and its record is
        not estimated to be larger; elsewhere it uses the whole grid. The
        result's ``design_method`` ("box" or "full") says which one ran, and
        ``design_reason`` why the whole grid was used.

    Returns
    -------
    TopologyResult
        Contains final density, permittivity, loss history, and beta history.
        ``final_result`` is ``None``: the simulation result is used only
        inside the differentiated objective, which returns a scalar loss.
        No additional forward simulation is run for the final design.
    The reported binarization is zero for binary density and one for uniformly half-filled density."""
    dtype = jnp.promote_types(resolve_field_dtype(sim._precision) or jnp.float32, jnp.float32)
    sim._require_uniform_mesh("topology_optimize")
    sim._auto_preflight(skip=skip_preflight, context="topology_optimize")
    from rfx.materials.thin_conductor import refuse_f0_sheets as _refuse_f0
    from rfx.model.wall_loss import refuse_wall_loss
    refuse_wall_loss(sim, "topology-optimization")
    _refuse_f0(sim._thin_conductors, "topology-optimization")
    from rfx.runners._admission import admit
    admit(sim, "topology_optimize")
    sim._require_no_refinement_without_a_subgrid("topology_optimize()")

    grid = sim._build_grid()
    from rfx._internal._periodic import interval_indices
    from rfx._internal._axis_frame import box_index, box_pieces, solved_nodes
    lo_idx, hi_idx = interval_indices(grid, design_region.corner_lo, design_region.corner_hi)
    region_nodes = solved_nodes(grid, lo_idx, hi_idx)
    design_shape = tuple(map(len, region_nodes))
    if not all(design_shape):
        raise ValueError(
            f"Design region is empty after clamping to interior "
            f"(lo_idx={lo_idx}, hi_idx={hi_idx}). Ensure the design "
            f"region does not lie entirely within the CPML boundary."
        )

    filt_r = design_region.effective_filter_radius
    filter_radius_cells = None if filt_r is None else filt_r / grid.dx
    if filter_radius_cells is not None and filter_radius_cells >= 0.5:
        from rfx.model.design_transfer import material_shape
        design_shape = material_shape(grid, [r.start for r in region_nodes], design_shape)
        region_nodes = tuple(r[:count] for r, count in zip(region_nodes, design_shape))
        if init_density is not None and jnp.shape(init_density) != design_shape:
            raise ValueError(
                f"init_density must match the filtered design shape {design_shape}, "
                f"got {jnp.shape(init_density)}. Supply one value per material cell."
            )

    whole_periods = tuple("xyz"[a] in grid.periodic_axes and len(nodes) == grid.shape[a]
                          for a, nodes in enumerate(region_nodes))
    region_bounds = box_pieces(region_nodes, grid.shape)
    design_region_cells = SimpleNamespace(pieces=region_bounds)
    from rfx.current_moments import monitor_for_simulation
    monitor_for_simulation(sim, grid, sim._periodic_flags(),
                           overrides={"design_region": design_region_cells})

    from rfx.model.thin_conductors import refuse_design_films
    for bounds in region_bounds:
        refuse_design_films(sim, grid, bounds)

    beta_schedule = _projection_schedule(design_region.beta_projection, beta_schedule)
    applied_beta = jnp.asarray(_get_beta(0, beta_schedule), dtype=dtype)
    if not bool(jnp.isfinite(applied_beta) & (jnp.tanh(applied_beta * 0.5) > 0)):
        raise ValueError("Initial projection beta must be finite and positive in the field precision")

    try:
        mat_bg = sim._resolve_material(design_region.material_bg)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc
    try:
        mat_fg = sim._resolve_material(design_region.material_fg)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc
    eps_bg = mat_bg.eps_r
    eps_fg = mat_fg.eps_r
    sigma_bg = mat_bg.sigma
    sigma_fg = mat_fg.sigma
    pec_threshold = sim._PEC_SIGMA_THRESHOLD
    bg_is_pec = sigma_bg >= pec_threshold
    fg_is_pec = sigma_fg >= pec_threshold
    region_mu_r = _region_permeability(design_region, mat_bg, mat_fg, pec_threshold)

    _topo_pec_sheets: list = []
    _topo_pec_wires: list = []
    base_materials, debye_spec, lorentz_spec, base_pec_mask, _, _, kerr = sim._assemble_materials(
        grid, pec_sheets=_topo_pec_sheets, pec_wires=_topo_pec_wires)
    from rfx.geometry._pole_keying import spec_without_cells
    window = box_index(region_nodes, grid.shape)
    base_mu_r = base_materials.mu_r.at[window].set(region_mu_r)
    debye_spec, lorentz_spec = (spec_without_cells(spec, window) for spec in (debye_spec, lorentz_spec))

    if init_density is None:
        init_density = 0.5 * jnp.ones(design_shape, dtype=dtype)

    init_logit = jnp.log(init_density / (1.0 - init_density + 1e-8) + 1e-8)

    opt = _Adam(learning_rate)
    state = opt.init(init_logit, bounds=None)

    logit = init_logit
    history: list[float] = []
    beta_history: list[float] = []

    n_steps = uniform_steps_for_periods(grid, sim._stencil_order, 20.0)
    metal = bg_is_pec or fg_is_pec
    route = choose_design_route(
        sim, grid, design_region, region_nodes, n_steps, requested=design_method,
        design="occupancy" if metal else "permittivity",
        poles=any(part is not None for part in (debye_spec, lorentz_spec, kerr)),
        settings=[f"pec_occupancy_model={sim._pec_occupancy_model!r}"]
        if metal and sim._pec_occupancy_model != "edge_keep" else ())

    def forward(logit_param, beta):
        """Forward pass: logit -> material fields -> simulation -> objective."""
        rho = jax.nn.sigmoid(logit_param)
        fields = density_to_material_fields(
            rho,
            eps_bg,
            eps_fg,
            filter_radius_cells=filter_radius_cells,
            beta=beta,
            sigma_bg=sigma_bg,
            sigma_fg=sigma_fg,
            pec_bg=bg_is_pec,
            pec_fg=fg_is_pec,
            dtype=dtype,
            periodic=whole_periods,
        )

        from rfx.model.overrides import apply_material_overrides
        from rfx.core.yee import MaterialArrays
        from rfx.model.occupancy import occupancy_from_design
        cells = MaterialArrays(eps_r=base_materials.eps_r, sigma=base_materials.sigma,
                               mu_r=base_mu_r, sigma_film=base_materials.sigma_film)
        eps = fields.eps.astype(base_materials.eps_r.dtype)
        sigma = fields.sigma.astype(base_materials.sigma.dtype)

        def filled():
            return apply_material_overrides(
                cells, eps_override=eps, sigma_override=sigma,
                window=(slice(None),) * 3, box_local=window)._replace(mu_r=base_mu_r)

        def solve(materials, **options):
            return sim._forward_from_materials(
                grid,
                materials,
                debye_spec,
                lorentz_spec,
                n_steps=n_steps,
                pec_mask=base_pec_mask,
                pec_sheets=tuple(_topo_pec_sheets),
                pec_wires=tuple(_topo_pec_wires),
                monitor_overrides={"design_region": design_region_cells},
                **options,
            )

        def box():
            values = ({"design_occupancy_override": fields.pec_occupancy} if metal else
                      {"design_eps_override": eps, "design_sigma_override": sigma})
            spec, occupancy = sim._resolve_design_box_override(
                grid, design_box=design_region, eps_override=None, sigma_override=None, mu_r_override=None,
                pec_occupancy_override=None, debye_spec=debye_spec, lorentz_spec=lorentz_spec, kerr_chi3=kerr,
                **{"design_eps_override": None, "design_sigma_override": None, "design_occupancy_override": None,
                   **values})
            return solve(filled() if metal else cells, checkpoint=False, design_box=spec, design_occupancy=occupancy)

        result = route.solve(
            lambda: solve(filled(), checkpoint=True, pec_occupancy=occupancy_from_design(
                grid.shape, window, fields.pec_occupancy, dtype=dtype)), box)
        import inspect
        sig = inspect.signature(objective)
        if 'ntff_box' in sig.parameters:
            return objective(result, ntff_box=result.ntff_box)
        return objective(result)

    grad_fn = _value_and_grad_with_fallback(forward, jit, "topology_optimize")
    last_good = (logit, applied_beta)
    for it in range(n_iterations):
        beta = _get_beta(it, beta_schedule)
        if beta_history and beta != beta_history[-1]:
            state = opt.restart(state)
        beta_history.append(beta)

        req = opt.ask(state)
        logit = req.x
        applied_beta = jnp.asarray(beta, dtype=dtype)
        loss, grad = grad_fn(req.x, applied_beta)

        if not (bool(jnp.isfinite(loss)) and bool(jnp.all(jnp.isfinite(grad)))):
            import warnings as _w
            recovery = ("returning the last finite design at its evaluated beta"
                        if history else "no finite iterate, returning the initial design")
            _w.warn(
                f"topology_optimize: non-finite loss/gradient (NaN or Inf) at "
                f"iteration {it}. Stopping early, {recovery}.", AccuracyWarning,
                stacklevel=user_stacklevel(),
            )
            logit, applied_beta = last_good
            break

        last_good = (req.x, applied_beta)
        loss_val = float(loss)
        history.append(loss_val)
        if it == 0:
            _warn_held_by_floor("topology_optimize", opt, state, loss, grad)

        state = opt.tell(state, req, loss, grad, None, None)
        logit = state.x

        if verbose and (it % 10 == 0 or it == n_iterations - 1):
            rho_raw = jax.nn.sigmoid(logit)
            rho_proj = apply_projection(rho_raw, beta)
            binarization = float(jnp.mean(4.0 * rho_proj * (1.0 - rho_proj)))
            print(
                f"  iter {it:4d}  loss = {loss_val:.6e}  "
                f"beta = {beta:.1f}  binarization = {binarization:.3f}"
            )

    final_rho = jax.nn.sigmoid(logit) if history else init_density
    final_fields = density_to_material_fields(
        final_rho,
        eps_bg,
        eps_fg,
        filter_radius_cells=filter_radius_cells,
        beta=applied_beta,
        sigma_bg=sigma_bg,
        sigma_fg=sigma_fg,
        pec_bg=bg_is_pec,
        pec_fg=fg_is_pec,
        dtype=dtype,
        periodic=whole_periods,
    )
    final_eps = final_fields.eps

    rho_filtered = final_rho
    if filter_radius_cells is not None and filter_radius_cells >= 0.5:
        rho_filtered = apply_density_filter(final_rho, filter_radius_cells, dtype=dtype, periodic=whole_periods)
    rho_projected = apply_projection(rho_filtered, applied_beta)
    if (bg_is_pec or fg_is_pec) and sim._pec_occupancy_model == "edge_keep":
        _name_partly_metal_cells(final_fields.pec_occupancy, applied_beta)

    release_inspection(sim)
    return TopologyResult(
        density=final_rho,
        density_projected=rho_projected,
        eps_design=final_eps,
        history=history,
        beta_history=beta_history,
        pec_occupancy_design=final_fields.pec_occupancy,
        design_method=route.method,
        design_reason=route.reason,
    )
