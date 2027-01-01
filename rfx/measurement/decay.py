"""The decay stop of ``until_decay``: conserved field energy after the drive.

Both time loops (``simulation.run_until_decay`` on the uniform mesh,
``nonuniform.run_nonuniform_until_decay`` on the graded mesh) call this
module at their chunk boundaries ``c = k * interval``; neither scan
program contains any of it.

* ``drive_end`` (``rfx.measurement.record_end``): the step at which every
  built drive has ended, the source-end rule at distance zero.
* ``boundary_energy``: the leapfrog field energy
  ``sum((eps E^c . E^c + (mu0/eps0) mu H^(c-1/2) . H^(c+1/2)) dV)``
  plus the stored energy of polarization and lumped circuit states.
  ``H^(c+1/2)`` comes from one side step of the loop's own chunk program on
  the boundary state (scan length 1); that step's output is discarded except
  its H fields, so the measure reads whatever the step does (absorber, PEC
  damping, cut-face stages) and the run's trajectory is untouched.
* ``DecayStop``: reference = running max of W over boundaries at or after
  the drive end; a boundary is below when ``W_c < max(thr * ref,
  KAPPA * Wmax_c)``, ``Wmax_c`` the largest W at any boundary up to ``c``,
  drive included; stop at the first boundary at or after ``min_steps`` that
  ends ``consecutive`` boundaries below.
* ``finish_decay``: what ended the run, as one ``until_decay.stop`` Diagnostic.
* The DC advisories: ``warn_dc_floor`` before the run (``run()``) and
  ``static_remnant_advisory`` after a capped run (both loops, via ``finish_decay``).

A physical mode whose energy is below ``KAPPA`` of the drive's peak and decays more slowly than 5 % per 50 steps is stopped as rounding.
"""

from __future__ import annotations
from rfx._warning_origin import user_stacklevel

from rfx.errors import AccuracyWarning, RfxRefusal

import math
from collections.abc import Mapping
from typing import NamedTuple
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.yee import EPS_0, MU_0
from rfx.measurement.reactive_energy import circuit_energy, dot as _dot, pole_energy, wide as _wide
from rfx.measurement.record_end import drive_end

AUTO_END = object()
MU0_OVER_EPS0 = MU_0 / EPS_0

KAPPA = 1e-12
FLOOR_FLAT = 0.95
FLOOR_SPAN = 50
FLOOR_TEXT = ("below about 1e-12 of the drive's peak energy the remaining field is at the "
              "single-precision rounding level of the drive's peak field; the requested "
              "threshold was not met")
DC_ADVISE = 1e-6
REMEDIES = (
    "GaussianPulse deposits no charge (it starts at zero and its time integral is "
    "zero); ModulatedGaussian keeps a DC part unless bandwidth <= 0.4, and even then "
    "some; radiated_flux_box=((x0,y0,z0),(x1,y1,z1)) enclosing the radiator stops on "
    "the outgoing flux, which a static field does not carry; or run a fixed n_steps")


def warn_unused_decay_monitor(component, position):
    """One warning at the public call for the retired point-monitor options."""
    if component != "ez" or position is not None:
        import warnings
        warnings.warn(
            "decay_monitor_component/decay_monitor_position no longer affect until_decay; "
            "the stop reads the field energy after the drive. They will be removed.",
            DeprecationWarning, stacklevel=user_stacklevel())


def known_drive_ready_step(waveguide_ports, interval):
    """First check-grid step with known drive share <= 1e-2 at all read bins.

    Prefix DFTs evaluate the same ratio as ``drive_tail_share`` at every grid
    point in one host pass. Check all points: the ratio need not be monotone.
    The tables end at their converged causal half, so a finite step exists.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.model.waveguide_medium import declared_drive
    from rfx.model.waveguide_modes import incident_tables_uncut
    from rfx.measurement.ringdown_tail import plain_dft

    ports = tuple(declared_drive(cfg) for cfg in waveguide_ports or ())
    if any(is_tracer(x) for cfg in ports for x in jax.tree_util.tree_leaves(
            cfg._asdict() if hasattr(cfg, '_asdict') else vars(cfg))):
        raise ValueError("until_decay: known waveguide drives are traced; use fixed n_steps")
    bins = np.unique(np.concatenate([np.asarray(cfg.freqs, dtype=np.float64)
                                    for cfg in ports])) if ports else np.array([])
    drives = [(table, cfg.dt) for cfg in ports for table in incident_tables_uncut(cfg)]
    if not drives or not bins.size:
        return 0
    length = max(len(table) for table, _ in drives)
    checks = np.arange(interval, length + interval, interval)
    ready = np.ones(len(checks), dtype=bool)
    for table, dt in drives:
        total = plain_dft(table, dt, bins)
        prefix = np.zeros(len(bins), dtype=np.complex128)
        block = max(1, 4096 // interval)
        for k in range(0, len(checks), block):
            ends = checks[k:k + block]
            lo, hi = k * interval, min(int(ends[-1]), len(table))
            if lo >= len(table):
                break
            nn = np.arange(lo, hi, dtype=np.float64)
            terms = np.exp(-2j * np.pi * bins[:, None] * dt * nn) * table[lo:hi] * dt
            cumulative = np.cumsum(terms, axis=1)
            inside = prefix[:, None] + cumulative[:, np.minimum(ends, hi) - lo - 1]
            tail = np.abs(total[:, None] - inside)
            tail[:, ends >= len(table)] = 0.
            ready[k:k + len(ends)] &= np.all(tail <= 1e-2 * np.abs(inside), axis=0)
            prefix += cumulative[:, -1]
    return int(checks[np.flatnonzero(ready)[0]])


def refuse_windowed_flux(sim, path):
    """Refuse a flux monitor with a non-rectangular DFT window under
    ``until_decay`` (both meshes): a streaming windowed DFT needs the total
    step count in advance, which a decay-terminated run does not know."""
    for monitor in getattr(sim, "_flux_monitors", None) or []:
        window = getattr(monitor, "dft_window", "rect")
        if window != "rect":
            raise RfxRefusal(
                f"flux monitor {monitor.name!r} uses dft_window={window!r}, which is not "
                f"supported with until_decay on the {path} path: a streaming windowed DFT "
                "needs the true total step count in advance, and a decay-terminated run "
                "does not know it (sizing by decay_max_steps would silently mis-weight "
                "every sample). Use dft_window='rect' (the default) or a fixed n_steps run.")


def one_step_xs(count, *tables):
    """The scan input of step ``count`` alone (step index, then one row per
    table); past a table's end, the zero row the loops pad their tables with."""
    rows = tuple(t[count:count + 1] if count < t.shape[0]
                 else jnp.zeros((1,) + tuple(t.shape[1:]), t.dtype) for t in tables)
    return (jnp.arange(count, count + 1, dtype=jnp.int32),) + rows


def _interior(grid):
    """Non-absorber slice bounds; 2-D TMz keeps its single z cell."""
    z = (0, grid.nz) if getattr(grid, "is_2d", False) else (
        grid.pad_z_lo, grid.nz - grid.pad_z_hi)
    return ((grid.pad_x_lo, grid.nx - grid.pad_x_hi),
            (grid.pad_y_lo, grid.ny - grid.pad_y_hi), z)


def field_axes(grid):
    """(E axes, H axes) the grid's mode carries: 2-D TMz Ez, Hx, Hy; 2-D TEz
    Ex, Ey, Hz; 3-D all six."""
    from rfx.core.drives import mode_field_axes
    return mode_field_axes(getattr(grid, "mode", "3d"))


def conserved_energy(state, next_h, eps, mu, volume, region, *, axes=((0, 1, 2), (0, 1, 2))):
    """``sum((eps E.E + (mu0/eps0) mu H.H') dV)`` over ``region``.

    ``state`` holds E^c and H^(c-1/2), ``next_h`` holds H^(c+1/2); ``eps``
    and ``mu`` are per-component relative arrays; ``volume`` is the cell
    volume (scalar or broadcastable to ``region``) or a pair (E volumes, H
    volumes) of per-component control volumes; ``axes`` = (E axes, H axes)
    of the grid's mode (``field_axes``).
    """
    e_axes, h_axes = axes
    field = lambda s, n, a: _wide(getattr(s, n + "xyz"[a])[region])
    e2 = [_wide(eps[a][region]) * _dot(field(state, "e", a), field(state, "e", a)) for a in e_axes]
    hh = [_wide(mu[a][region]) * _dot(field(state, "h", a), field(next_h, "h", a)) for a in h_axes]
    if isinstance(volume, tuple):
        ve, vh = volume
        return (sum(jnp.sum(x * _wide(ve[a])) for x, a in zip(e2, e_axes))
                + MU0_OVER_EPS0 * sum(jnp.sum(x * _wide(vh[a])) for x, a in zip(hh, h_axes)))
    return jnp.sum((sum(e2) + MU0_OVER_EPS0 * sum(hh)) * _wide(volume))


def yee_volumes(grid, region):
    """Graded mesh: each component's own Yee control volume on ``region``, as
    (E volumes, H volumes). E_a: primal width along a, dual widths across;
    H_a: dual width along a, primal widths across (``grid.cells``,
    ``grid.duals``). The single primal cell volume for all six left W
    drifting by 5e-3 in a closed lossless graded box."""
    from rfx.model.graded_admission import host_cells, refuse_window_cells
    for a in range(3):
        refuse_window_cells(grid, a, region[a], "waveguide ports energy volume")
    primal = [jnp.asarray(host_cells(grid, a)[region[a]], jnp.float32) for a in range(3)]
    dual = [jnp.asarray(np.asarray(grid.duals(a))[region[a]], jnp.float32) for a in range(3)]
    box = lambda w: w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]
    e = tuple(box([primal[b] if b == a else dual[b] for b in range(3)]) for a in range(3))
    h = tuple(box([dual[b] if b == a else primal[b] for b in range(3)]) for a in range(3))
    return e, h


def boundary_energy(grid, materials, side_step, *, dx=None, absorbing=True, design_box=None,
                    periodic=(False, False, False), debye=None, lorentz=None, rlc_metas=()):
    """``measure(carry, count) -> float``: W at the chunk boundary ``count``.

    ``side_step = (program, xs_of, extra)``: ``program(carry, xs, extra)`` is
    the loop's own chunk program, run for one step on the scan input
    ``xs_of(count)`` of step ``count``; only the advanced carry's H fields,
    H^(c+1/2), are read. The step and the reduction are one jitted program
    that returns the scalar W, so the advanced carry never leaves it. ``eps`` and ``mu`` are the arrays the E and H
    updates read (the realized components, through ``rfx._internal._realized`` when it
    observes); dV is ``dx**3`` with the loop's cell size on the uniform mesh
    and each component's Yee control volume on the graded mesh (``yee_volumes``). The sum covers the
    non-absorber interior for absorbing boundaries, and the whole grid (pads
    included) for a closed box. The per-cell arrays are arguments of the jitted
    reduction, not constants.
    """
    from rfx._internal import _realized
    from rfx.core.jax_utils import split_loop_invariants
    from rfx.model.materials import edge_permittivity, with_components

    graded = hasattr(grid, "dx_arr")
    if not graded and dx is None:
        raise ValueError("the uniform energy measure needs the loop's cell size dx")
    periodic = grid.step_periodic if graded else tuple(periodic)
    materials = with_components(materials, grid, periodic=periodic)
    sizes = (grid.dx_arr, grid.dy_arr, grid.dz) if graded else None
    bounds = _interior(grid) if absorbing else ((0, grid.nx), (0, grid.ny), (0, grid.nz))
    region = tuple(slice(lo, hi) for lo, hi in bounds)
    axes = field_axes(grid)
    from rfx.model.materials import kernel_materials
    eps = edge_permittivity(materials, dispersive=debye is not None or lorentz is not None)
    if design_box is not None:
        from rfx.model.overrides import design_edge_permittivity
        eps = design_edge_permittivity(materials, grid, design_box, eps)
    arrays, rebuild = split_loop_invariants(dict(materials=kernel_materials(materials, epsilon=False), eps=eps),
                                            (grid.nx, grid.ny, grid.nz))
    if graded:
        arrays = dict(arrays=arrays, volumes=yee_volumes(grid, region))
        rebuild_inner = rebuild
        rebuild = lambda a: rebuild_inner(a["arrays"])

    def energy(carry, next_h, arrays, debye_coeffs, lorentz_coeffs):
        operands = rebuild(arrays)
        m, eps = operands["materials"], operands["eps"]
        sigma, mu = m.components.sigma_update, m.components.mu_update
        if _realized.ACTIVE is not None:
            kw = dict(cell_sizes=sizes, periodic=periodic) if graded else dict(periodic=periodic)
            eps, _ = _realized.electric(m, eps, sigma, "yee.E", periodic=periodic)
            mu = _realized.magnetic(m, mu, "yee.H", **kw)
        volume = arrays["volumes"] if graded else dx ** 3
        w = conserved_energy(carry["fdtd"], next_h, eps, mu, volume, region, axes=axes)
        if debye_coeffs is not None or lorentz_coeffs is not None:
            w += pole_energy(carry, debye_coeffs, lorentz_coeffs, region, volume, axes[0])
        if rlc_metas:
            w += circuit_energy(carry["rlc_states"], rlc_metas, region, axes[0])
        return w

    program, xs_of, extra = side_step
    coeffs = tuple(pair[0] if pair is not None else None for pair in (debye, lorentz))
    reactive = debye is not None or lorentz is not None or any(
        m.has_inductor or m.is_series for m in rlc_metas)

    @jax.jit
    def stepped_energy(carry, xs, extra, arrays, coeffs):
        return energy(carry, program(carry, xs, extra)["fdtd"], arrays, *coeffs)

    def measure(carry, count):
        w = float(stepped_energy(carry, xs_of(count), extra, arrays, coeffs))
        if reactive and (not math.isfinite(w) or w < 0):
            raise RfxRefusal("until_decay: invalid total stored energy on a reactive grid. "
                             "Check the material and load parameters or use fixed n_steps.")
        return w

    measure.lower = lambda carry, count: stepped_energy.lower(carry, xs_of(count), extra, arrays, coeffs)
    return measure


@dataclass
class DecayStop:
    """Host rule at chunk boundaries ``count = k * interval``.

    With the energy criterion as the run's stop rule (``enabled``), W is
    formed at every boundary to track ``wmax`` (drive included); ``ref`` is
    the running max of W over boundaries at or after ``n_end``. A boundary
    ``count >= n_end`` is below when ``W < thr * ref`` (on the threshold) or
    when ``W < KAPPA * wmax`` and ``W >= FLOOR_FLAT ** (interval / FLOOR_SPAN) *
    W_previous`` (on the floor: less than 5 % decay per 50 steps); ``below`` counts consecutive ones and resets
    otherwise. ``stop`` is the
    first boundary with ``below >= consecutive`` and ``count >= max(min_steps, n_d)``;
    ``criterion`` is then "threshold" when every boundary of that final
    consecutive run had ``W < thr * ref``, else "float32_floor". Not enabled (a forced-length run that still
    writes rows), W is formed only where a ``decay_checks`` row is written.
    With ``n_end`` None (a drive still on) nothing is read and nothing
    stops. ``enabled`` refuses ``consecutive < 2``.
    """

    thr: float
    min_steps: int
    interval: int
    consecutive: int
    n_end: int | None
    enabled: bool = True
    ref: float = 0.0
    wmax: float = 0.0
    below: int = 0
    below_thr: int = 0
    w_prev: float | None = None
    stop: int | None = None
    criterion: str | None = None
    last: tuple | None = None
    decay_checks: list = field(default_factory=list)
    n_d: int = 0
    echo_bound: Mapping[str, float | str | None] | None = None
    dt: float | None = None
    remnant_eps: tuple | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.enabled and self.consecutive < 2:
            raise ValueError(
                "until_decay: decay_energy_consecutive must be >= 2 with the energy "
                f"criterion, got {self.consecutive} (one sub-threshold check stops on "
                "a transient dip; zero or less stops at min_steps whatever the energy)")

    def check(self, count, energy):
        """``energy()`` is called only at a boundary the rule reads."""
        if self.n_end is None or count % self.interval:
            return self.stop
        if not self.enabled:
            if count >= max(self.n_end, self.min_steps):
                w = float(energy())
                self.ref = max(self.ref, w)
                self.decay_checks.append((count, w, self.ref))
            return self.stop
        w = float(energy())
        self.wmax = max(self.wmax, w)
        previous, self.w_prev = self.w_prev, w
        if count < self.n_end:
            return self.stop
        self.ref = max(self.ref, w)
        on_floor = (w < KAPPA * self.wmax and previous is not None
                    and w >= FLOOR_FLAT ** (self.interval / FLOOR_SPAN) * previous)
        self.below = self.below + 1 if (w < self.thr * self.ref or on_floor) else 0
        self.below_thr = self.below_thr + 1 if w < self.thr * self.ref else 0
        self.last = (count, w, self.ref, self.wmax)
        if count >= self.min_steps:
            self.decay_checks.append((count, w, self.ref))
            if (self.stop is None and self.below >= self.consecutive and count >= self.n_d
                    and echo_stop_ready(self, count)):
                self.stop = count
                self.criterion = ("threshold" if self.below_thr >= self.below
                                  else "float32_floor")
        return self.stop


def refuse_radiated_flux_stop(box, until_decay, boundary):
    """A flux box selects an absorbing-boundary decay stop, never a fixed-run monitor."""
    if box is None:
        return
    if until_decay is None or not until_decay > 0:
        raise RfxRefusal(
            "radiated_flux_box selects the radiated-flux until_decay stop; use a positive "
            "until_decay with cpml, or omit the box and use add_flux_monitor() "
            "for a fixed n_steps measurement")
    if boundary != "cpml":
        raise RfxRefusal(
            "radiated_flux_box selects the radiated-flux until_decay stop and requires "
            "cpml; use an absorbing boundary, or omit the box to use the "
            "after-drive energy stop")


@dataclass
class FluxStop:
    """Radiated-power envelope, with its peak tracked from the first check.

    ``ahead`` gives the largest power over the next interval, or None if incomplete. A stop needs it low as well:
    readings one interval apart can all fall on the zeros of a ringing mode's power.
    """

    thr: float
    min_steps: int
    interval: int
    consecutive: int
    n_end: int | None
    n_d: int = 0
    env_checks: int = 4
    peak: float = 0.0
    below: int = 0
    stop: int | None = None
    history: list = field(default_factory=list)
    drive_reason: str | None = None
    echo_bound: Mapping[str, float | str | None] | None = None
    dt: float | None = None

    def check(self, count, power, ahead=None):
        if count % self.interval:
            return self.stop
        sample = abs(float(power()))
        if not math.isfinite(sample) or not math.isfinite(self.peak):
            raise RfxRefusal(
                f"until_decay: radiated flux or peak is nonfinite at step {count}. "
                "Cannot judge decay. Check field magnitudes and precision.")
        self.history.append(sample)
        env = max(self.history[-self.env_checks:])
        self.peak = max(self.peak, env)
        if (self.n_end is not None and count >= max(self.min_steps, self.n_end, self.n_d)
                and self.peak > 0.0 and env < self.thr * self.peak):
            self.below += 1
            if (self.stop is None and self.below >= self.consecutive and self.thr > 0
                    and echo_stop_ready(self, count)):
                coming = ahead() if ahead is not None else None
                if coming is not None and not math.isfinite(coming):
                    raise RfxRefusal(
                        f"until_decay: radiated flux is nonfinite during confirmation after step {count}. "
                        "Cannot judge decay. Check field magnitudes and precision.")
                if coming is not None and abs(coming) < self.thr * self.peak:
                    self.stop = count
                else:
                    self.below = 0
        else:
            self.below = 0
        return self.stop


def _echo_ready_step(rule):
    """First check with k steps past both drive end and round(count / 2).

    At count = 2k - 1, ties to even leave k steps exactly when k is odd.
    """
    from rfx.measurement.record_end import ECHO_BOUND_FACTOR

    duration = ECHO_BOUND_FACTOR * float(rule.echo_bound['tau_max'])
    dt = float(rule.dt)
    if not math.isfinite(duration / dt):
        return math.nan
    k = math.floor(duration / dt)
    if k * dt < duration:
        k += 1
    first = max(int(rule.n_end or 0) + k, 2 * k - k % 2, rule.interval)
    return ((first + rule.interval - 1) // rule.interval) * rule.interval


def echo_stop_ready(rule, count):
    """A would-stop record must contain the complete identification window."""
    return rule.echo_bound is None or count >= _echo_ready_step(rule)


def _decay_echo_bound(grid, materials, waveguide_ports, echo_bound, debye, lorentz):
    """Refuse an enabled decay stop when its global-domain bound is unavailable."""
    from rfx.measurement.record_end import echo_delay_bound

    bound = (echo_bound if echo_bound is not None else echo_delay_bound(
        grid, materials=materials, waveguide_ports=waveguide_ports, debye=debye, lorentz=lorentz))
    if bound.get('reason'):
        raise RfxRefusal(f"until_decay: {bound['reason']}; use fixed n_steps")
    tau_max = float(bound['tau_max'])
    if not math.isfinite(tau_max) or tau_max < 0:
        raise RfxRefusal("until_decay: cannot judge: echo delay bound unavailable; use fixed n_steps")
    return bound


def make_field_decay_stop(grid, *, thr, min_steps, interval, max_steps,
                          consecutive=2, env_checks=4, n_end=AUTO_END,
                          sources=(), mag_sources=(), tfsf=None, waveguide_ports=(), materials=None,
                          echo_bound: Mapping[str, float | str | None] | None = None,
                          debye=None, lorentz=None, dt=None):
    """Resolve the applied-drive end for the radiated-flux stop."""
    drives = dict(sources=sources, mag_sources=mag_sources, tfsf=tfsf,
                  waveguide_ports=waveguide_ports)
    if n_end is AUTO_END:
        n_end = drive_end(grid, max_steps, dt=dt, **drives) if thr > 0 else None
    n_d = known_drive_ready_step(waveguide_ports, interval) if thr > 0 else 0
    common = dict(thr=thr, min_steps=min_steps, interval=interval, n_end=n_end, n_d=n_d)
    rule = FluxStop(**common, consecutive=consecutive, env_checks=env_checks)
    if thr > 0 and materials is not None:
        rule.echo_bound = _decay_echo_bound(grid, materials, waveguide_ports, echo_bound, debye, lorentz)
        rule.dt = float(grid.dt if dt is None else dt)
    if n_end is None and thr > 0:
        from rfx.measurement.record_end import injection_end
        _, rule.drive_reason, _ = injection_end(
            max_steps, grid.dt if dt is None else dt, grid=grid, **dict(drives, tfsf=None if tfsf is None else tfsf[0]),
            return_detail=True)
    return rule


def make_decay_stop(grid, materials, *, thr, min_steps, interval, consecutive,
                    criterion, max_steps, side_step, n_end=AUTO_END, rows=False, dx=None, absorbing=True,
                    rlc_metas=(),
                    sources=(), mag_sources=(), tfsf=None, waveguide_ports=(),
                    periodic=(False, False, False),
                    echo_bound: Mapping[str, float | str | None] | None = None,
                    debye=None, lorentz=None, dt=None, design_box=None):
    """The rule and its W measurement for one loop.

    ``criterion``: the energy criterion is this run's stop rule (no flux
    box, on closed or absorbing boundaries). ``rows``: the loop returns ``decay_checks``
    (graded), so a ``thr = 0`` run still writes its rows. ``n_end`` is the
    runner's value; direct loop callers leave it to ``drive_end`` here.
    ``side_step = (program, xs_of, extra)``: one step of the loop's own chunk
    program (see ``boundary_energy``). ``dx``: the uniform loop's cell size.
    """
    enabled = criterion and thr > 0
    if not criterion or not (enabled or (rows and min_steps <= max_steps)):
        n_end = None
    elif n_end is AUTO_END:
        try:
            n_end = drive_end(grid, max_steps, sources=sources, mag_sources=mag_sources,
                              tfsf=tfsf, waveguide_ports=waveguide_ports, dt=dt)
        except ValueError:
            if enabled:
                raise
            n_end = None
    rule = DecayStop(thr, min_steps, interval, consecutive, n_end, enabled)
    if enabled:
        if materials is not None and (getattr(materials.components, "has_tensor", False) or any(
                part is not None for part in (materials.wire_factors, materials.mu_r_wire, materials.eps_r_lumped))):
            from rfx.model.materials import edge_permittivity, with_components
            materials = with_components(materials, grid, periodic=getattr(grid, "step_periodic", periodic))
            rule.remnant_eps = edge_permittivity(materials, dispersive=debye is not None or lorentz is not None)
        rule.n_d = known_drive_ready_step(waveguide_ports, interval)
        from rfx.model.overrides import with_design_region
        rule.echo_bound = _decay_echo_bound(
            grid, with_design_region(materials, design_box), waveguide_ports, echo_bound, debye, lorentz)
        rule.dt = float(grid.dt if dt is None else dt)
    measure = (boundary_energy(grid, materials, side_step, dx=dx, design_box=design_box,
                               absorbing=absorbing, periodic=periodic,
                               debye=debye, lorentz=lorentz, rlc_metas=rlc_metas)
               if n_end is not None else None)
    return rule, measure



def _stop_record(rule, steps, *, fired, flux):
    """(quantity, criterion, reached, floor_ratio) of one run end."""
    nan = float("nan")
    if flux is not None:
        history, checks, peak = flux
        reached = max(history[-checks:]) / peak if history and peak > 0 else nan
        return "radiated_flux", "threshold" if fired else "cap", reached, nan
    if rule.stop is not None:
        criterion = rule.criterion
    else:
        criterion = "cap"
    if rule.last is None or rule.last[2] <= 0:
        return "conserved_energy", criterion, nan, nan
    _, w, ref, wmax = rule.last
    return "conserved_energy", criterion, w / ref, KAPPA * wmax / ref


def finish_decay(rule, steps, *, fired=False, flux=None, reporter=None,
           state=None, materials=None, grid=None, advisory=None, sources=()):
    """One ``until_decay.stop`` Diagnostic for a run that ended at ``steps``.

    ``rule`` is the loop's DecayStop or FluxStop. ``flux`` = (|P| history, envelope
    checks, peak) when the radiated-flux criterion was the stop rule;
    ``fired`` says whether the flux criterion stopped the run. Data:
    ``criterion`` ("threshold", "float32_floor" or "cap"),
    ``requested_threshold``, ``reached`` (W_c/ref at the stop, or at the last
    boundary read for a cap; that rule's own ratio for flux),
    ``floor_ratio`` (KAPPA * Wmax_c / ref), ``stop_step``,
    ``drive_end_step`` and ``quantity``; NaN where a value does not exist.
    A float32-floor end also warns once (UserWarning). An energy "cap" end
    runs the static-remnant advisory with ``advisory`` (``advisory_inputs``;
    None: from the loop's own ``sources`` tables and material arrays). With a progress reporter the
    criterion line is printed as the last line. Returns None for a
    forced-length run (``thr = 0``).
    """
    import warnings

    from rfx.diagnostic_records import Diagnostic

    if not rule.thr > 0:
        return None
    if isinstance(rule, FluxStop):
        flux = (rule.history, rule.env_checks, rule.peak)
        fired = rule.stop is not None
    quantity, criterion, reached, floor_ratio = _stop_record(
        rule, steps, fired=fired, flux=flux)
    nan = float("nan")
    head = f"until_decay ended at step {steps} ({quantity})"
    if criterion == "threshold":
        message = (f"{head}: requested threshold {rule.thr:.3g}, reached {reached:.3g}; "
                   "the requested threshold was met")
    elif criterion == "float32_floor":
        _, w, _, wmax = rule.last
        message = (f"{head}: requested threshold {rule.thr:.3g}; the energy stopped falling at "
                   f"{reached:.3g} of the after-drive reference ({w / wmax:.3g} of the drive's "
                   f"peak energy); {FLOOR_TEXT}")
        warnings.warn(message, AccuracyWarning, stacklevel=user_stacklevel())
    elif quantity == "conserved_energy" and rule.n_end is None:
        message = (f"{head}: requested threshold {rule.thr:.3g} not met at decay_max_steps; "
                   "a drive was still on at decay_max_steps, so the energy stop could not fire")
    elif rule.n_end is None:
        message = (f"{head}: requested threshold {rule.thr:.3g} not met at decay_max_steps; "
                   f"{getattr(rule, 'drive_reason', None) or 'a drive was still on at decay_max_steps'}, "
                   f"so the {quantity} stop could not fire")
    else:
        message = (f"{head}: requested threshold {rule.thr:.3g} not met at decay_max_steps; "
                   f"last level reached {reached:.3g}")
    if (criterion == "cap" and quantity == "conserved_energy"
            and rule.last is not None and rule.last[2] > 0):
        _, _, ref, wmax = rule.last
        message += (f"; the after-drive reference is {ref / wmax:.3g} "
                    "of the drive's peak energy")
    if criterion == "cap" and rule.n_d > steps:
        message += (f"; the drive's known tail exceeded 1e-2 of the in-record drive "
                    f"until step {rule.n_d}")
    if criterion == "cap" and quantity == "conserved_energy" and state is not None:
        if advisory is None:
            advisory = dict(drives=table_dc(sources), lossy=None)
        static_remnant_advisory(state, materials, grid, advisory["drives"], advisory["lossy"],
                                 eps=rule.remnant_eps)
    if reporter is not None:
        reporter.note(f"{criterion} | {message}")
    from rfx.measurement.record_end import ECHO_BOUND_FACTOR
    echo_values = {}
    if rule.echo_bound is not None:
        tau_max = float(rule.echo_bound['tau_max'])
        echo_values = {"echo_tau_max_s": tau_max,
                       "echo_factor": float(ECHO_BOUND_FACTOR),
                       "echo_ready_step": float(_echo_ready_step(rule))}
    return Diagnostic(
        "until_decay.stop", "info" if criterion == "threshold" else "warning", criterion,
        message,
        {"criterion": criterion, "requested_threshold": float(rule.thr),
         "reached": float(reached), "floor_ratio": float(floor_ratio),
         **echo_values,
         "stop_step": int(steps),
         "drive_end_step": nan if rule.n_end is None else int(rule.n_end),
         "known_drive_ready_step": int(rule.n_d),
         "quantity": quantity})


def drive_steps(sim_result, n_steps, s_param_n_steps=None, *, until_decay=None,
                decay_max_steps=None):
    """Use the realized main record for port drives unless explicitly overridden.

    Uniform loops return a SimResult; graded loops keep the same decay-stop
    Diagnostic in a dict. A fixed-length run has no decay-stop diagnostic and
    its record is ``n_steps`` long; a forced-length run (``until_decay=0``)
    has none either, and its record is ``decay_max_steps`` long.
    """
    if s_param_n_steps is not None:
        return s_param_n_steps
    stop = (sim_result.get("decay_stop") if isinstance(sim_result, dict)
            else getattr(sim_result, "decay_stop", None))
    if stop is not None:
        return stop.values["stop_step"]
    if until_decay is not None and not until_decay > 0:
        return decay_max_steps
    return n_steps


def decay_stop_first(result, settling_db, witness):
    """The record-length verdict (``Result.settling_witness``) of an until_decay
    run that ended on the float32 floor or the cap: the stop line goes first in
    its ``reason``, which run()'s settling warnings quote."""
    stops = [d for d in getattr(result, "diagnostics", ()) if d.code == "until_decay.stop"]
    if (isinstance(witness, dict) and stops
            and stops[0].values.get("criterion") in ("float32_floor", "cap")):
        witness = {**witness, "reason": f"{stops[0].message}; {witness.get('reason', '')}"}
    return settling_db, witness



def _relative_dc(samples, dt):
    """(|sum s dt| / sum |s| dt, sum s dt), or None for an empty/nonfinite drive."""
    s = np.asarray(samples, dtype=np.float64)
    if s.ndim != 1 or not np.all(np.isfinite(s)):
        return None
    denom = float(np.sum(np.abs(s))) * dt
    if denom == 0.0:
        return None
    s_int = float(np.sum(s)) * dt
    return abs(s_int) / denom, s_int


class DCNotEvaluated(NamedTuple):
    """A soft drive whose user waveform could not be evaluated for DC."""

    label: str
    waveform: str
    error: str


def dc_census(sim, *, dt, n_table):
    """Each soft drive's waveform DC over the planned table.

    Rows ``(label, class name, relative DC, sum s dt, t_done)`` for every
    evaluated soft source (``impedance == 0`` excited port entries) and excited MSL
    port (the same soft-Ez deposit), with ``relative DC = |sum s(t_n) dt| /
    sum |s(t_n)| dt`` over ``n_table`` steps and ``t_done = t0 + 4.5 tau``
    (None when the waveform has no ``tau``). A soft current source deposits
    ``sum s dt`` as a static end-charge. Failed waveform calls
    produce a ``DCNotEvaluated`` row with the exception type and text.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.api._port_kind import is_soft_source

    if is_tracer(dt):
        return []
    dt = float(dt)
    if not dt > 0.0 or n_table <= 0:
        return []
    t = np.arange(int(n_table), dtype=np.float64) * dt
    soft = [pe for pe in sim._ports if is_soft_source(pe) and getattr(pe, "excite", True)]
    soft += [pe for pe in sim._msl_ports if getattr(pe, "excite", True)]
    rows = []
    for pe in soft:
        wf = getattr(pe, "waveform", None)
        if wf is None or isinstance(wf, str):
            continue
        label = f"{pe.position} ({getattr(pe, 'component', 'msl port')})"
        try:
            s = np.asarray(jax.vmap(wf)(jnp.asarray(t)), dtype=np.float64)
        except (TimeoutError,):
            raise
        except Exception as exc:  # noqa: BLE001
            rows.append(DCNotEvaluated(label, type(wf).__name__, f"{type(exc).__name__}: {exc}"))
            continue
        dc = _relative_dc(s, dt) if s.shape == t.shape else None
        if dc is None:
            continue
        t_done = None
        try:
            tau = float(wf.tau)
        except (AttributeError, TypeError, ValueError):
            tau = None
        if tau is not None and math.isfinite(tau) and tau > 0.0:
            try:
                t0 = float(wf.t0)
            except (AttributeError, TypeError, ValueError):
                t0 = 3.0 * tau
            t_done = t0 + 4.5 * tau
        rows.append((label, type(wf).__name__, dc[0], dc[1], t_done))
    return rows


def table_dc(sources):
    """``dc_census`` rows from a loop's own source tables (direct loop calls,
    which have no waveform objects): label ``source[i]``, class "drive table"."""
    from rfx.core.jax_utils import is_tracer

    rows = []
    for index, src in enumerate(sources or ()):
        table = src.waveform if hasattr(src, "waveform") else src[4]
        if table is None or is_tracer(table):
            continue
        dc = _relative_dc(np.asarray(table), 1.0)
        if dc is not None:
            rows.append((f"source[{index}]", "drive table", dc[0], dc[1], None))
    return rows


def warn_dc_floor(sim, *, dt, n_table):
    """Pre-run predictor: warn for each soft drive whose waveform's
    relative DC over the planned ``n_table``-step table exceeds ``DC_ADVISE``.

    The deposited static charge's field neither decays nor is absorbed by
    CPML; under the after-drive reference a relative DC of 6e-5 already
    blocked the stop, so the threshold is 1e-6. When the table ends inside
    the pulse (``n_table * dt < t0 + 4.5 tau``) the DC is the truncation's,
    and the message says so instead.
    """
    import warnings

    for row in dc_census(sim, dt=dt, n_table=n_table):
        if isinstance(row, DCNotEvaluated):
            warnings.warn(f"soft source at {row.label}: waveform {row.waveform} DC not evaluated: "
                          f"{row.error}", AccuracyWarning, stacklevel=user_stacklevel())
            continue
        label, name, rel_dc, s_int, t_done = row
        if rel_dc <= DC_ADVISE:
            continue
        if t_done is not None and n_table * float(dt) < t_done:
            warnings.warn(
                f"soft source at {label}: waveform {name} shows relative DC {rel_dc:.2e} "
                f"over the planned {int(n_table)}-step table, but the planned "
                f"decay_max_steps window ends inside the source pulse (table "
                f"{n_table * float(dt):.3e} s < pulse completion t0+4.5*tau ~ {t_done:.3e} s) "
                "— the DC estimate is truncation-dominated, not intrinsic waveform DC; "
                "until_decay may cap-hit. Increase decay_max_steps (or run "
                "with a fixed n_steps) so the table covers the full pulse; raising the "
                "waveform cutoff makes this WORSE (it lengthens the onset).",
                AccuracyWarning, stacklevel=user_stacklevel())
        else:
            warnings.warn(
                f"soft source at {label}: waveform {name} has relative DC {rel_dc:.2e} "
                f"(|sum s*dt| = {abs(s_int):.3e} over the planned {int(n_table)}-step "
                "table): it deposits a static charge whose field neither decays nor is "
                "absorbed by CPML, so the energy left after the drive may never fall to "
                "the until_decay threshold and the run may cap-hit; thin "
                "source cells make a small charge's field large, so this warns from "
                f"relative DC {DC_ADVISE:g}. Remedies: {REMEDIES}.",
                AccuracyWarning, stacklevel=user_stacklevel())


def advisory_inputs(sim, *, dt, n_table):
    """What the cap advisory names: ``drives``, the soft drives' DC
    (``dc_census`` rows), and ``lossy``, every material the model places
    with ``sigma > 0`` as ``(name, eps_r, sigma)``."""
    lossy, seen = [], set()
    for entry in getattr(sim, "_geometry", ()):
        name = entry.material_name
        if name not in seen:
            seen.add(name)
            spec = sim._resolve_material(name)
            if spec.sigma > 0:
                lossy.append((repr(name), float(spec.eps_r), float(spec.sigma)))
    return dict(drives=dc_census(sim, dt=dt, n_table=n_table), lossy=lossy)


def array_lossy(materials):
    """``advisory_inputs`` lossy rows from a loop's material arrays (direct
    loop calls, which have no material names): distinct (eps_r, sigma > 0)."""
    from rfx.core.yee import cell_totals
    sigma = np.atleast_1d(np.asarray(cell_totals(materials, "sigma"), dtype=np.float64))
    eps = np.broadcast_to(np.asarray(cell_totals(materials, "eps_r"), dtype=np.float64), sigma.shape)
    lossy = sigma > 0
    if not lossy.any():
        return []
    pairs = np.unique(np.stack([eps[lossy], sigma[lossy]], axis=1), axis=0)
    return [(f"cells with eps_r {e:g}, sigma {g:g} S/m", float(e), float(g)) for e, g in pairs[:5]]


def _curl_share(state, grid, sl, e_axes, u_e, volumes=None):
    """Magnetic energy that the curl of E would build at ``freq_max``, over the electric energy.

    A static field has no curl. A standing wave read at an instant without H has one, in proportion to the square of
    its frequency over ``freq_max``. A plane without both differences of a curl component is left out.
    ``volumes`` holds the magnetic volumes of a graded mesh, in the unit that ``u_e`` uses.
    """
    freq_max = getattr(grid, "freq_max", None)
    if not freq_max or u_e <= 0:
        return 0.0
    graded = hasattr(grid, "dx_arr")
    cells = [_wide(width)[sl[i]] if graded else width for i, width in enumerate(
        (grid.dx_arr, grid.dy_arr, grid.dz) if graded else
        (grid.dx, getattr(grid, "dy", grid.dx), getattr(grid, "dz", grid.dx)))]

    def slope(component, axis):
        if component not in e_axes:
            return 0.0
        field = getattr(state, "e" + "xyz"[component])[sl]
        if field.shape[axis] < 2:
            return 0.0
        width = cells[axis].reshape([-1 if a == axis else 1 for a in range(3)]) if graded else cells[axis]
        return (jnp.roll(field, -1, axis=axis) - field) / width

    def curl2(b, c):
        curl = slope(c, b) - slope(b, c)
        if not jnp.ndim(curl):
            return 0.0
        held = tuple(slice(-1) if a in (b, c) and curl.shape[a] > 1 and "xyz"[a] not in grid.periodic_axes
                     else slice(None) for a in range(3))
        weight = 1.0 if volumes is None else volumes[3 - b - c][held]
        return float(jnp.sum(jnp.square(curl[held]) * weight))

    total = sum(curl2(b, c) for b, c in ((0, 1), (1, 2), (0, 2)))
    return 0.5 * total / (MU_0 * (2.0 * np.pi * float(freq_max)) ** 2) / u_e


def static_remnant_advisory(state, materials, grid, soft_drives=(), lossy=None, *, eps=None) -> None:
    """Post-run advisory on an energy "cap" end.

    Warns when the final interior energy is electrostatic: physical energy
    (1/2 eps |E|^2 against 1/2 mu |H|^2) with ``H-share < 1e-2``, and E has
    no curl. A propagating field is equipartitioned (H-share about 0.5), a
    static remnant is E-only (about 1e-10). One standing mode is E-only too at
    its E-max instant, and only its curl tells it from a static field.
    Names each soft drive in ``soft_drives`` (``dc_census`` rows) whose
    relative DC exceeds ``DC_ADVISE``, with its class and value. When none
    does, the remnant is quasi-static charge left by the drive or relaxing in
    a lossy medium: each lossy material (``lossy`` rows; None: from the
    material arrays) whose eps/sigma is at least one step is named with that
    relaxation time in steps.
    """
    import warnings

    from rfx.model.materials import edge_permittivity, h_components, with_components

    e_axes, h_axes = field_axes(grid)
    (ix0, ix1), (iy0, iy1), (iz0, iz1) = _interior(grid)
    sl = (slice(ix0, ix1), slice(iy0, iy1), slice(iz0, iz1))
    periodic = tuple(a in grid.periodic_axes for a in "xyz")
    if eps is None and any(part is not None for part in (
            materials.wire_factors, materials.mu_r_wire, materials.eps_r_lumped)):
        materials = with_components(materials, grid, periodic=periodic)
        eps = edge_permittivity(materials, dispersive=False)
    state = state._replace(**{n: _wide(getattr(state, n)) for n in ("ex", "ey", "ez", "hx", "hy", "hz")})
    mu_h = h_components(materials, grid, periodic=periodic)
    mu_h = tuple(_wide(m[sl]) if jnp.ndim(m) else m for m in mu_h)

    def squared(component):
        field = getattr(state, component)[sl]
        return _dot(field, field)

    ve = vh = None
    if hasattr(grid, "dx_arr"):
        ve, vh = (tuple(_wide(v / grid.dx**3) for v in part) for part in yee_volumes(grid, sl))
    e2 = {a: squared("e" + "xyz"[a]) * (1. if ve is None else ve[a]) for a in e_axes}
    if eps is None:
        weighted_e2 = _wide(materials.eps_r[sl]) * sum(e2.values())
    else:
        weighted_e2 = sum(_wide(eps[a][sl]) * e2[a] for a in e_axes)
    u_e = 0.5 * EPS_0 * float(jnp.sum(weighted_e2))
    h2 = {a: squared("h" + "xyz"[a]) * (1. if vh is None else vh[a]) for a in h_axes}
    weighted_h2 = sum(mu_h[a] * h2[a] for a in h_axes)
    if h_axes == (0, 1, 2):
        same = (mu_h[0] == mu_h[1]) & (mu_h[0] == mu_h[2])
        weighted_h2 = jnp.where(same, mu_h[0] * sum(h2.values()), weighted_h2)
    u_h = 0.5 * MU_0 * float(jnp.sum(weighted_h2))
    tot = u_e + u_h
    if tot <= 0.0:
        return
    h_share = u_h / tot
    if h_share >= 1e-2 or _curl_share(state, grid, sl, e_axes, u_e, vh) >= 1e-2:
        return
    named = []
    for row in soft_drives:
        if isinstance(row, DCNotEvaluated):
            named.append(f"{row.label}: {row.waveform}, DC not evaluated: {row.error}")
        elif row[2] > DC_ADVISE:
            named.append(f"{row[0]}: {row[1]}, relative DC {row[2]:.2e}")
    if not named:
        lossy = array_lossy(materials) if lossy is None else lossy
        media = [f"{name} (eps_r {eps:g}, sigma {sig:g} S/m): eps/sigma = {EPS_0 * eps / sig:.3g} s = "
                 f"{EPS_0 * eps / sig / float(grid.dt):.0f} steps" for name, eps, sig in lossy
                 if EPS_0 * eps / sig >= float(grid.dt)]
        warnings.warn(
            f"run(until_decay=...) cap-hit at max_steps without the energy criterion firing, "
            f"and {100 * (1 - h_share):.1f}% of the final interior energy is electrostatic "
            f"(H-share {h_share:.1e}). No soft drive has relative DC above {DC_ADVISE:g}: the "
            "remnant is quasi-static charge left by the drive, or charge relaxing in a lossy "
            "medium (relaxation time eps/sigma). Lossy materials: "
            f"{'; '.join(media) if media else 'none (no sigma > 0 in the model)'}. Its field is "
            "out of band and the record stays correct. Remedies: a fixed n_steps, "
            "radiated_flux_box=((x0,y0,z0),(x1,y1,z1)) enclosing the radiator, or a larger "
            "until_decay threshold.",
            AccuracyWarning, stacklevel=user_stacklevel())
        return
    warnings.warn(
        f"run(until_decay=...) cap-hit at max_steps without the energy criterion firing, "
        f"and {100 * (1 - h_share):.1f}% of the final interior energy is electrostatic "
        f"(H-share {h_share:.1e}): a static charge left by a soft drive holds the energy "
        "above the threshold; it neither radiates nor is absorbed by CPML. "
        "Soft drives with relative DC above "
        f"{DC_ADVISE:g} or not evaluated: {'; '.join(named)}. "
        f"Remedies: {REMEDIES}.",
        AccuracyWarning, stacklevel=user_stacklevel())
