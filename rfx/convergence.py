"""Automatic mesh convergence study with Richardson extrapolation.

Runs a simulation at multiple cell sizes and estimates the grid-independent
result using Richardson extrapolation.  Useful for verifying that a design
is adequately resolved before trusting quantitative metrics.

Usage
-----
>>> result = quick_convergence(sim, metric="resonance", resonance_band=(4e9, 5e9))
>>> result.summary()
>>> result.plot()
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal, overload

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

from rfx._internal._precision import resolve_field_dtype
from rfx._plotting import _pyplot
from rfx._traced_inputs import host_loop
from rfx.measurement.resonance_tracking import ResonanceMetric


@dataclass(frozen=True)
class RichardsonDiagnostics:
    """How the order was chosen on the finest selected samples.

    ``monotone`` compares the signs of two resolved differences at distinct
    spacings. It is None when that comparison is unavailable. ``clipped``
    describes the returned order, independent of any initial guess used
    to start a fit. Both flags are None for invalid input or fit arithmetic.
    """

    order_source: Literal["fit", "bound", "two_point", "roundoff", "repeated_spacing", "invalid"]
    monotone: bool | None
    clipped: bool | None


_INVALID = RichardsonDiagnostics("invalid", None, None)


def _richardson_order(h1, h2, h3, diff21, diff32, expected_order) -> tuple[float, RichardsonDiagnostics]:
    """Choose the order after both adjacent differences pass the roundoff guard."""
    ratio = diff32 / diff21
    lower_order, upper_order = 0.5, 10.0
    p = float(np.clip(expected_order, lower_order, upper_order))
    if not h1 > h2 > h3:
        return p, RichardsonDiagnostics("repeated_spacing", None, bool(p != expected_order))

    log21 = np.log(h2 / h1)
    log32 = np.log(h3 / h2)
    finite = all(map(math.isfinite, (diff21, diff32, ratio, log21, log32)))

    def log_difference_ratio(order):
        """Evaluate the spacing-power ratio without dimensional powers."""
        return (order * log21 + np.log(-np.expm1(order * log32))
                - np.log(-np.expm1(order * log21)))

    if ratio <= 0:
        p = upper_order
        clipped = True
    else:
        log_ratio = np.log(ratio)
        lower_limit = log_difference_ratio(lower_order)
        finite = finite and math.isfinite(log_ratio) and math.isfinite(lower_limit)
        if log_ratio >= lower_limit:
            p = lower_order
            clipped = bool(log_ratio > lower_limit)
        else:
            upper_limit = log_difference_ratio(upper_order)
            finite = finite and math.isfinite(upper_limit)
            if log_ratio <= upper_limit:
                p = upper_order
                clipped = bool(log_ratio < upper_limit)
            else:
                clipped = False
                for _ in range(50):
                    residual = log_difference_ratio(p) - log_ratio
                    finite = finite and math.isfinite(residual)
                    if residual == 0:
                        break
                    if residual > 0:
                        lower_order = p
                    else:
                        upper_order = p
                    p = (lower_order + upper_order) / 2

    if not finite or not math.isfinite(p):
        return p, _INVALID
    monotone = bool((diff21 > 0) == (diff32 > 0))
    return p, RichardsonDiagnostics("bound" if clipped else "fit", monotone, clipped)


@overload
def richardson_extrapolation(
    values: ArrayLike, dx_values: ArrayLike, expected_order: float = 2.0,
    *, return_diagnostics: Literal[False] = False,
) -> tuple[float, float]: ...


@overload
def richardson_extrapolation(
    values: ArrayLike, dx_values: ArrayLike, expected_order: float = 2.0,
    *, return_diagnostics: Literal[True],
) -> tuple[float, float, RichardsonDiagnostics]: ...


@overload
def richardson_extrapolation(
    values: ArrayLike, dx_values: ArrayLike, expected_order: float = 2.0,
    *, return_diagnostics: bool,
) -> tuple[float, float] | tuple[float, float, RichardsonDiagnostics]: ...


def richardson_extrapolation(
    values: ArrayLike,
    dx_values: ArrayLike,
    expected_order: float = 2.0,
    *,
    return_diagnostics: bool = False,
) -> tuple[float, float] | tuple[float, float, RichardsonDiagnostics]:
    """Richardson extrapolation to estimate the grid-independent value.

    Uses the three finest grid points to estimate both the converged value
    and the effective convergence order.  Falls back to two-point
    extrapolation when only two values are available.

    Parameters
    ----------
    values : array-like
        Metric values at each cell size (must have >= 2 elements).
    dx_values : array-like
        Cell sizes corresponding to *values* (same length).
    expected_order : float
        Initial guess for the convergence order (default 2 for Yee).
    return_diagnostics : bool, keyword-only
        Append a RichardsonDiagnostics instance when True (default False).

    Returns
    -------
    (extrapolated, order) : (float, float)
        Estimated grid-independent value and order used for extrapolation.
    (extrapolated, order, info) : (float, float, RichardsonDiagnostics)
        With diagnostics enabled, ``info.order_source`` distinguishes a fit
        (including exact endpoint equality) from a bound, a supplied order
        (two_point, roundoff or repeated_spacing) or invalid input or fit
        arithmetic. A fit alone does not establish convergence. Check the
        estimate separately for finiteness even with a supplied order.

    Raises
    ------
    ValueError
        Fewer than two values or unequal input lengths, in either mode.

    Notes
    -----
    When three or more values are available the order *p* is estimated by
    solving the ratio of successive differences:

        (f3 - f2) / (f2 - f1) = (h3^p - h2^p) / (h2^p - h1^p)

    where h = dx and f = metric.  Dimensionless spacing ratios bracket
    *p* within the supported interval [0.5, 10], starting from the initial
    guess.  Ratios outside that interval select its nearest endpoint.
    Non-monotone samples select order 10 and the corresponding finest-pair
    extrapolation; that clipped fit does not establish convergence. Nonfinite
    selected data or guess, and nonpositive spacing, return (nan, nan).
    If either absolute difference is at most float64 epsilon times the
    larger magnitude in its pair, the finest value and *expected_order*
    are returned. With two finite values the *expected_order* is used directly.
    """
    def result(estimate: float, order: float, info: RichardsonDiagnostics):
        if return_diagnostics:
            return estimate, order, info
        return estimate, order

    values = np.asarray(values, dtype=np.float64)
    dx_values = np.asarray(dx_values, dtype=np.float64)
    if len(values) < 2:
        raise ValueError("Need at least 2 values for Richardson extrapolation")
    if len(values) != len(dx_values):
        raise ValueError("values and dx_values must have the same length")

    order_idx = np.argsort(dx_values)[::-1]
    h = dx_values[order_idx]
    f = values[order_idx]

    if (not np.all(np.isfinite(h[-3:]))
            or not np.all(np.isfinite(f[-3:]))
            or not np.isfinite(expected_order) or h[-1] <= 0):
        return result(float("nan"), float("nan"), _INVALID)

    if len(f) >= 3:
        h1, h2, h3 = h[-3], h[-2], h[-1]
        f1, f2, f3 = f[-3], f[-2], f[-1]

        diff21 = f2 - f1
        diff32 = f3 - f2

        eps = np.finfo(np.float64).eps
        if (abs(diff21) <= eps * max(abs(f1), abs(f2))
                or abs(diff32) <= eps * max(abs(f2), abs(f3))):
            return result(float(f[-1]), expected_order, RichardsonDiagnostics("roundoff", None, False))

        p, info = _richardson_order(h1, h2, h3, diff21, diff32, expected_order)
        r = (h3 / h2) ** p
        extrapolated = float((f3 - r * f2) / (1.0 - r))
        if info.order_source in ("fit", "bound") and not math.isfinite(extrapolated):
            info = _INVALID
    else:
        h1, h2 = h[0], h[1]
        f1, f2 = f[0], f[1]
        p = expected_order
        r = (h2 / h1) ** p
        extrapolated = float((f2 - r * f1) / (1.0 - r))
        info = RichardsonDiagnostics("two_point", None, False)

    return result(extrapolated, float(p), info)


@dataclass
class ConvergenceResult:
    """Structured result from a mesh convergence study.

    Attributes
    ----------
    dx_values : ndarray
        Cell sizes tested (coarse to fine).
    metrics : ndarray
        Metric value at each cell size.
    extrapolated : float
        Richardson-extrapolated grid-independent value.
    order : float
        Estimated convergence order.
    errors : ndarray
        Relative error of each metric w.r.t. the extrapolated value.
        Undefined (NaN) when the extrapolated value is zero.
    absolute_errors : ndarray
        Absolute residuals in the units returned by the metric function.
        Use these to judge a metric whose true limit is zero. Roundoff can
        leave a tiny nonzero extrapolate and a very large relative error.
    results : list
        Raw simulation results (one per dx).
    tracked : str or None
        The resonance a ``"resonance"`` study follows, as the summary prints it.
    diagnostics : RichardsonDiagnostics or None
        How ``order`` was chosen. Where the finest meshes show no trend,
        ``extrapolated``, ``order`` and ``errors`` still hold what
        :func:`richardson_extrapolation` returned, and :meth:`summary` and
        :meth:`plot` state the reason instead of a limit.
    """

    dx_values: np.ndarray
    metrics: np.ndarray
    extrapolated: float
    order: float
    errors: np.ndarray
    results: list
    tracked: str | None = None
    diagnostics: RichardsonDiagnostics | None = None

    def _no_limit(self) -> str | None:
        """Why the finest meshes give no grid-independent value, or None when they do."""
        info = self.diagnostics
        if info is None:
            return None
        if info.order_source == "invalid" or not math.isfinite(self.extrapolated):
            return "a metric, a cell size or the fit is not finite"
        if info.order_source == "repeated_spacing":
            return "two of the three finest cell sizes are equal"
        if info.monotone is False:
            return "the metric turns back between the three finest meshes"
        if info.order_source == "bound":
            return ("the change between meshes shrinks more slowly than order 0.5, or not at all" if self.order < 1.0
                    else "the last change is too small for any order up to 10")
        return None

    def _order_origin(self) -> str:
        """What to add to the printed order when no three meshes measured it."""
        source = None if self.diagnostics is None else self.diagnostics.order_source
        return {"two_point": " (assumed: two meshes)",
                "roundoff": " (assumed: two of the finest meshes agree to rounding)"}.get(source or "", "")

    @property
    def absolute_errors(self) -> np.ndarray:
        """Absolute differences from the extrapolate in the metric's units."""
        return np.abs(self.metrics - self.extrapolated)

    def _error_column(self) -> tuple[np.ndarray, bool]:
        """Return distances and whether they use the metric's original units."""
        if self._no_limit() is not None:
            finest = self.metrics[int(np.argmin(self.dx_values))]
            distances = np.abs(self.metrics - finest)
            if finest == 0:
                return distances, True
            return distances / abs(finest), False
        if self.extrapolated == 0:
            return self.absolute_errors, True
        return self.errors, False

    def plot(self, *, ax=None, title: str = "Mesh Convergence"):
        """Plot the metric and error against cell size.

        A zero limit or zero finest-mesh reference uses absolute distances.
        Linear axes keep zero distances visible in metric units.

        Parameters
        ----------
        ax : matplotlib Axes or None
            If provided, only the metric-vs-dx plot is drawn on this axes.
            If None, a two-panel figure is created.
        title : str
            Figure/axes title.

        Returns
        -------
        matplotlib Figure
        """
        plt = _pyplot()
        import matplotlib
        matplotlib.use("Agg")
        no_limit = self._no_limit()

        def draw_limit(axes):
            if no_limit is None:
                axes.axhline(self.extrapolated, color="r", ls="--", alpha=0.7,
                             label=f"Extrapolated = {self.extrapolated:.6g}")
            else:
                axes.plot([], [], " ", label=f"No limit: {no_limit}")

        if ax is not None:
            ax.plot(self.dx_values * 1e3, self.metrics, "o-", label="Simulated")
            draw_limit(ax)
            ax.set_xlabel("Cell size dx (mm)")
            ax.set_ylabel("Metric")
            ax.set_title(title)
            ax.legend()
            ax.grid(True, alpha=0.3)
            return ax.figure

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.plot(self.dx_values * 1e3, self.metrics, "o-", color="C0",
                 label="Simulated")
        draw_limit(ax1)
        ax1.set_xlabel("Cell size dx (mm)")
        ax1.set_ylabel("Metric")
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        errors, in_metric_units = self._error_column()
        scale = 1 if in_metric_units else 100
        nonzero = errors > 0
        if in_metric_units and np.any(errors == 0):
            ax2.plot(self.dx_values * 1e3, errors, "s-", color="C1")
        elif np.any(nonzero):
            ax2.loglog(self.dx_values[nonzero] * 1e3,
                       errors[nonzero] * scale, "s-", color="C1")
            if np.sum(nonzero) >= 2 and no_limit is None:
                dx_ref = self.dx_values[nonzero]
                err_fit = errors[nonzero][-1] * (dx_ref / dx_ref[-1]) ** self.order
                ax2.loglog(dx_ref * 1e3, err_fit * scale, "k--", alpha=0.4,
                           label=f"Order {self.order:.1f} slope{self._order_origin()}")
                ax2.legend()
        ax2.set_xlabel("Cell size dx (mm)")
        if no_limit is not None:
            units = "metric units" if in_metric_units else "%"
            ax2.set_ylabel(f"Distance from the finest mesh ({units})")
        else:
            ax2.set_ylabel("Absolute error (metric units)" if in_metric_units else "Relative error (%)")
        ax2.set_title("Relative error undefined at zero limit"
                      if in_metric_units and no_limit is None else "Convergence Rate")
        ax2.grid(True, alpha=0.3, which="both")

        fig.tight_layout()
        return fig

    def summary(self) -> str:
        """Return a formatted convergence summary table.

        Without a trend in the finest meshes the table gives the reason in
        place of an extrapolated value, and differences from the finest mesh
        in place of errors.

        Returns
        -------
        str
            Multi-line summary table.
        """
        no_limit = self._no_limit()
        errors, in_metric_units = self._error_column()
        heading = "Abs. Error" if in_metric_units else "Rel. Error"
        if no_limit is not None:
            heading = "Distance from the finest mesh"
        header = f"{'dx (mm)':>10s}  {'Metric':>14s}  {heading:>12s}"
        rule_width = max(50, len(header))
        lines = ["Mesh Convergence Summary", "=" * rule_width]
        if self.tracked is not None:
            lines.append(self.tracked)
        if in_metric_units:
            lines.append("The finest mesh gives zero. Distances use metric units." if no_limit is not None
                         else "Relative error is undefined at zero. Absolute errors use metric units.")
        width = max(12, len(heading))
        lines.append(header)
        lines.append("-" * rule_width)
        for dx, m, e in zip(self.dx_values, self.metrics, errors):
            value = f"{e:{width}.6g}" if in_metric_units else f"{e*100:{width-1}.4f}%"
            lines.append(f"{dx*1e3:10.4f}  {m:14.6g}  {value}")
        lines.append("-" * rule_width)
        if no_limit is None:
            lines.append(f"Extrapolated value : {self.extrapolated:.6g}")
            lines.append(f"Convergence order  : {self.order:.2f}{self._order_origin()}")
        else:
            lines.append(f"Extrapolated value : none, {no_limit}")
        text = "\n".join(lines)
        print(text)
        return text


@host_loop
def convergence_study(
    sim_factory: Callable,
    dx_values: ArrayLike,
    metric_fn: Callable,
    *,
    n_steps: int | None = None,
    until_decay: float | None = None,
    run_kwargs: dict | None = None,
    expected_order: float = 2.0,
) -> ConvergenceResult:
    """Run a mesh convergence study.

    Parameters
    ----------
    sim_factory : callable(dx) -> Simulation
        Builds a simulation at the given cell size.
    dx_values : list of float
        Cell sizes to test (coarse to fine).
    metric_fn : callable(Result) -> float
        Extracts the metric of interest (e.g., resonance frequency).
    n_steps : int or None
        If given, passed as ``n_steps`` to each ``sim.run()``.
    until_decay : float or None
        If given, passed as ``until_decay`` to each ``sim.run()``.
    run_kwargs : dict or None
        Additional keyword arguments forwarded to ``sim.run()``.
    expected_order : float
        Initial guess for convergence order (default 2 for standard Yee).

    Returns
    -------
    ConvergenceResult
        Container with dx_values, metrics, extrapolated value, order,
        relative errors, and raw results. If the metric is expected to tend
        to zero, compare ``absolute_errors`` with a tolerance in the units of
        ``metric_fn``. Roundoff can leave a small nonzero extrapolate. Only
        an exactly zero extrapolate makes the relative errors undefined.
    """
    dx_values = np.asarray(dx_values, dtype=np.float64).ravel()
    if len(dx_values) < 2:
        raise ValueError("Need at least 2 dx values for a convergence study")

    sort_idx = np.argsort(dx_values)[::-1]
    dx_values = dx_values[sort_idx]

    kw: dict[str, Any] = dict(run_kwargs) if run_kwargs else {}
    if n_steps is not None:
        kw["n_steps"] = n_steps
    if until_decay is not None:
        kw["until_decay"] = until_decay

    results = []
    metrics = []
    resonance = metric_fn if isinstance(metric_fn, ResonanceMetric) else None
    for dx in dx_values:
        sim = sim_factory(float(dx))
        result = sim.run(**kw)
        results.append(result)
        value = metric_fn(result)
        metrics.append(value if resonance else float(value))

    tracked = None
    if resonance:
        metrics, tracked = resonance.track(dx_values, metrics)
    metrics_arr = np.asarray(metrics, dtype=np.float64)

    extrapolated, order, diagnostics = richardson_extrapolation(
        metrics_arr, dx_values, expected_order=expected_order, return_diagnostics=True,
    )

    if extrapolated == 0:
        errors = np.full_like(metrics_arr, np.nan)
    else:
        errors = np.abs(metrics_arr - extrapolated) / abs(extrapolated)

    return ConvergenceResult(
        dx_values=dx_values,
        metrics=metrics_arr,
        extrapolated=extrapolated,
        order=order,
        errors=errors,
        results=results,
        tracked=tracked,
        diagnostics=diagnostics,
    )


@host_loop
def quick_convergence(
    sim: object,
    *,
    metric: str | Callable = "resonance",
    dx_factors: list[float] | None = None,
    n_steps: int | None = None,
    until_decay: float | None = None,
    run_kwargs: dict | None = None,
    resonance_band: tuple[float, float] | None = None,
) -> ConvergenceResult:
    """Run a convergence study on an existing Simulation with dx scaling.

    Carries every declaration of *sim*, scaling its built dx and any dt pin.
    At factors other than one, waveguide reported planes are declared metre
    planes fixed to the base grid, and waveguide and lumped sampling counts scale.
    CPML layers, TF/SF and current-moment margins, MSL counts and auto memos stay
    unchanged. At factors other than one, resolved
    profiles (including inferred profiles), nominal profiles, dt_min_cell,
    node-pinned sheets, node-index DFT crops and frozen meshes are refused.
    Use ``convergence_study`` with a factory that builds each rung, or an
    explicit uniform dx without mesh pins/profiles and metric conductors.

    Parameters
    ----------
    sim : rfx.api.Simulation
        A fully configured simulation. Its realized grid's dx is the reference
        cell size scaled by each factor.
    metric : str or callable
        ``"resonance"`` selects the strongest resonance at the first probe
        on the finest mesh and tracks the nearest frequency in Hz on each
        other mesh. The summary identifies the selected frequency.
        ``"peak_field"`` extracts the peak probe amplitude.
        A callable ``metric(Result) -> float`` is used directly.
    dx_factors : list of float or None
        Scaling factors applied to the base dx.  Default ``[2.0, 1.5, 1.0, 0.75]``.
        Values > 1 mean coarser; < 1 mean finer.
    n_steps : int or None
        Forwarded to ``sim.run()``.
    until_decay : float or None
        Forwarded to ``sim.run()``.
    run_kwargs : dict or None
        Additional keyword arguments forwarded to ``sim.run()``.
    resonance_band : (float, float) or None
        Restrict resonance candidates on every mesh to this inclusive band
        in Hz. By default all modes from ``find_resonances()`` are eligible.

    Raises
    ------
    ValueError
        If a mesh has no candidate, or its nearest frequency lies closer to
        another resonance of the finest mesh. The error lists the
        frequencies found on that mesh.

    Returns
    -------
    ConvergenceResult
    """
    from rfx._declarations import declaration_at_dx

    if resonance_band is not None and metric != "resonance":
        raise ValueError("resonance_band requires metric='resonance'.")
    resolve_field_dtype(sim._precision)
    if dx_factors is None:
        dx_factors = [2.0, 1.5, 1.0, 0.75]

    base = declaration_at_dx(sim, caller="quick_convergence")
    base_grid = base._build_realized_grid()
    base_dx = float(base_grid.dx)
    variants = {}
    dx_values = []
    for factor in dx_factors:
        variant = declaration_at_dx(sim, factor, caller="quick_convergence", _base_grid=base_grid)
        dx = base_dx * float(factor)
        dx_values.append(dx)
        variants[dx] = variant

    metric_fn: Callable
    if isinstance(metric, str):
        if metric == "resonance":
            metric_fn = ResonanceMetric(resonance_band)
        elif metric == "peak_field":
            def metric_fn(result):
                ts = np.asarray(result.time_series)
                return float(np.max(np.abs(ts)))
        else:
            raise ValueError(
                f"Unknown metric {metric!r}. "
                f"Use 'resonance', 'peak_field', or pass a callable."
            )
    else:
        metric_fn = metric

    def sim_factory(dx):
        if dx not in variants:
            variants[dx] = declaration_at_dx(
                sim, dx / base_dx, caller="quick_convergence", _base_grid=base_grid)
        return variants[dx]

    return convergence_study(
        sim_factory=sim_factory,
        dx_values=dx_values,
        metric_fn=metric_fn,
        n_steps=n_steps,
        until_decay=until_decay,
        run_kwargs=run_kwargs,
    )
