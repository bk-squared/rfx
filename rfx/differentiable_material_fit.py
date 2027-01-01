"""Differentiable material fitting — fit Debye/Lorentz poles via jax.grad.

Unlike the scipy-based fitting in ``material_fit.py`` which fits to eps(f),
this module differentiates through the full FDTD simulation to fit
dispersive material models.  No de-embedding is needed because the fixture
geometry is included in the simulation.

ACCURACY CAVEAT — despite the name, neither loss mode fits true 2-port
S-parameters; both build a diagonal per-probe proxy. The difference between
the two ``normalization=`` modes is what the proxy preserves:

* ``"per_probe_max"`` (default, legacy): each probe spectrum is divided by
  its own maximum magnitude. This matches only the *shape* of each probe's
  spectrum — it is invariant to ANY frequency-independent field scaling,
  including the physical magnitude changes that loss tangent and
  conductivity produce, so a fit can look converged while the absolute
  level is wrong. Appropriate only when magnitude is genuinely
  uncalibrated (unknown drive, uncalibrated measurement chain).
* ``"reference_probe"``: every probe spectrum is divided, complex and
  per-frequency, by ONE designated reference probe's spectrum (typically a
  probe recording the incident wave). Relative level between probes and
  the response-vs-reference level both enter the loss, so magnitude-acting
  parameters (conductivity-like Debye loss) are identifiable; the ratio is
  still invariant to the shared drive amplitude, which is the calibration
  you want. Appropriate whenever the fixture can afford one probe on the
  incident side.

A real S-parameter fit (off-diagonal terms, port de-embedding) remains
planned (the review-remediation plan, Stage 3.5a).

The gradient path is::

    log_poles
      -> exp() -> physical poles
      -> init_debye() / init_lorentz() -> ADE coefficients
      -> simulation.run(checkpoint=True) -> field evolution
      -> S-parameter extraction -> sparam_loss() -> scalar
      <- jax.grad -> d(loss)/d(log_poles)

All intermediate operations are pure JAX (``init_debye`` and ``init_lorentz``
use ``jnp`` throughout) so ``jax.grad`` flows end-to-end without any custom
VJP rules.

Example
-------
>>> from rfx import Simulation, Box, GaussianPulse
>>> from rfx.differentiable_material_fit import differentiable_material_fit
>>>
>>> def fixture(eps_inf, debye_poles, lorentz_poles):
...     sim = Simulation(freq_max=10e9, domain=(0.03, 0.01, 0.01))
...     sim.add_material("dut", eps_r=eps_inf, debye_poles=debye_poles)
...     sim.add(Box((0.01, 0, 0), (0.02, 0.01, 0.01)), material="dut")
...     sim.add_port((0.003, 0.005, 0.005), "ez")
...     sim.add_port((0.027, 0.005, 0.005), "ez")
...     return sim
>>>
>>> result = differentiable_material_fit(
...     fixture, s_measured, freqs, n_debye_poles=1,
... )
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rfx.material_fit import DebyeFitResult
    from rfx.material_fit import LorentzFitResult

from rfx._internal._grid_metric import field_index
from dataclasses import dataclass, field
from typing import Callable, cast
import warnings

import jax
import jax.numpy as jnp

from rfx._declarations import declaration_variant
from rfx.core.scale import over_power_of_two, wave_ratio
from rfx.measurement import dft
import numpy as np

from rfx.materials.debye import DebyePole, init_debye
from rfx.materials.lorentz import LorentzPole, init_lorentz
from rfx.optimize import _adam_update
from rfx.errors import AccuracyWarning, RfxRefusal
from rfx.material_fit import _EPS_INF_FLOOR, _warn_fit_bounds


@dataclass
class MaterialFitResult:
    """Result of differentiable material fitting.

    Attributes
    ----------
    eps_inf : float
        High-frequency permittivity.
    debye_poles : list[DebyePole]
        Fitted Debye poles (may be empty).
    lorentz_poles : list[LorentzPole]
        Fitted Lorentz poles (may be empty).
    loss_history : list[float]
        Loss value at each iteration.
    final_s_params : np.ndarray or None
        S-parameters from the final simulation. NaN at a frequency where the
        reference recorded nothing; the fit leaves it out.
    freqs : np.ndarray
        Frequency array in Hz.
    converged : bool
        True if the last five recorded losses are all zero, or all finite
        with a range below 1% of the first loss in that window.
    """

    eps_inf: float
    debye_poles: list = field(default_factory=list)
    lorentz_poles: list = field(default_factory=list)
    loss_history: list = field(default_factory=list)
    final_s_params: np.ndarray | None = None
    freqs: np.ndarray | None = None
    converged: bool = False


def _loss_has_plateaued(loss_history: list[float]) -> bool:
    recent = loss_history[-5:]
    if len(recent) < 5 or not np.isfinite(recent).all():
        return False
    if recent[0] <= 0:
        return all(loss == 0 for loss in recent)
    return (max(recent) - min(recent)) / recent[0] < 0.01


def _poles_to_params(
    eps_inf: float,
    debye_poles: list[DebyePole],
    lorentz_poles: list[LorentzPole],
) -> jnp.ndarray:
    """Pack pole parameters into a log-space JAX vector.

    Layout: [log(eps_inf), log(de_1), log(tau_1), ...,
             log(de_L1), log(omega0_L1), log(delta_L1), ...]
    """
    from rfx.materials.pole_map import refuse_maps
    refuse_maps(lorentz_poles, "differentiable_material_fit")
    params = [jnp.log(jnp.array(max(eps_inf, 1e-12)))]
    for pole in debye_poles:
        params.append(jnp.log(jnp.array(max(pole.delta_eps, 1e-12))))
        params.append(jnp.log(jnp.array(max(pole.tau, 1e-30))))
    for lorentz_pole in lorentz_poles:
        from rfx.materials.relative_strength import RelativeStrength
        from rfx.errors import RfxUnsupported
        if isinstance(lorentz_pole.kappa, RelativeStrength):
            raise RfxUnsupported("differentiable_material_fit does not optimize RelativeStrength; supply SI pole strengths")
        omega_0 = max(lorentz_pole.omega_0, 1e-6)
        delta_eps = lorentz_pole.kappa / (omega_0 ** 2) if omega_0 > 0 else 1.0
        params.append(jnp.log(jnp.array(max(delta_eps, 1e-12))))
        params.append(jnp.log(jnp.array(omega_0)))
        params.append(jnp.log(jnp.array(max(lorentz_pole.delta, 1e-12))))
    return jnp.stack(params)


def _params_to_debye_poles(
    params: jnp.ndarray,
    n_debye: int,
) -> tuple[jnp.ndarray, list[DebyePole]]:
    """Unpack log-space vector into (eps_inf, debye_poles).

    Returns JAX-traced eps_inf and DebyePole instances whose fields
    are JAX-traced scalars.
    """
    eps_inf = jnp.exp(params[0])
    poles = []
    idx = 1
    for _ in range(n_debye):
        delta_eps = jnp.exp(params[idx])
        tau = jnp.exp(params[idx + 1])
        poles.append(DebyePole(delta_eps=delta_eps, tau=tau))
        idx += 2
    return eps_inf, poles


def _params_to_lorentz_poles(
    params: jnp.ndarray,
    n_lorentz: int,
    offset: int,
) -> list[LorentzPole]:
    """Unpack log-space vector into LorentzPole instances.

    The LorentzPole fields are JAX-traced so that ``init_lorentz``
    is differentiable w.r.t. the parameters.
    """
    poles = []
    idx = offset
    for _ in range(n_lorentz):
        delta_eps = jnp.exp(params[idx])
        omega_0 = jnp.exp(params[idx + 1])
        delta = jnp.exp(params[idx + 2])
        kappa = delta_eps * omega_0 ** 2
        poles.append(LorentzPole(omega_0=omega_0, delta=delta, kappa=kappa))
        idx += 3
    return poles


def sparam_loss(
    s_sim: jnp.ndarray,
    s_meas: jnp.ndarray,
    *,
    weight_mag: float = 1.0,
    weight_phase: float = 0.1,
) -> jnp.ndarray:
    """Weighted MSE loss between simulated and measured S-parameters.

    The magnitude error of each measured curve (one entry over frequency) is
    taken relative to the curve's own peak, the largest |s_meas| over
    frequency. A 5 % error counts the same in a curve at 0.01 and in one at 1.
    A curve measured as zero everywhere keeps the absolute error.

    Parameters
    ----------
    s_sim, s_meas : (..., n_freqs) complex arrays
        S-parameter arrays (any leading shape, typically (n_ports, n_ports, n_freqs)).
    weight_mag : float
        Weight on the relative magnitude error.
    weight_phase : float
        Weight on phase error (wrapped to [-pi, pi]). Zero disables phase
        even at a spectral null, where the phase derivative is undefined.

    Returns
    -------
    Scalar loss value.
    """
    return _curve_loss(s_sim, s_meas, weight_mag, weight_phase, True)


def _curve_loss(s_sim, s_meas, weight_mag, weight_phase, measured):
    """Only observed bins set each peak and enter the two means."""
    s_sim = jnp.where(measured, s_sim, 0)
    s_meas = jnp.where(measured, s_meas, 0)
    mag_sim = jnp.abs(s_sim)
    mag_meas = jnp.abs(s_meas)
    peak = jnp.max(mag_meas, axis=-1, keepdims=True)
    mag_loss = jnp.mean(((mag_sim - mag_meas) / jnp.where(peak > 0, peak, 1.0)) ** 2)

    if isinstance(weight_phase, (int, float)) and weight_phase == 0:
        return weight_mag * mag_loss
    omit = jnp.logical_not(measured) | (weight_phase == 0)

    def phase(s):
        (scaled,), _ = over_power_of_two(jnp.where(omit, jnp.ones_like(s), s), axis=())
        return jnp.angle(scaled)

    phase_diff = phase(s_sim) - phase(s_meas)
    phase_diff = jnp.arctan2(jnp.sin(phase_diff), jnp.cos(phase_diff))
    phase_loss = jnp.mean(phase_diff ** 2)

    return weight_mag * mag_loss + weight_phase * phase_loss


def _default_debye_guess(
    freqs: np.ndarray,
    n_poles: int,
) -> tuple[float, list[DebyePole]]:
    """Generate a reasonable default initial guess for Debye poles."""
    f_min = max(float(np.min(freqs)), 1.0)
    f_max = max(float(np.max(freqs)), f_min * 10)
    tau_guesses = np.logspace(
        np.log10(1.0 / (2 * np.pi * f_max)),
        np.log10(1.0 / (2 * np.pi * f_min)),
        n_poles,
    )
    eps_inf = 2.0
    poles = [DebyePole(delta_eps=1.0, tau=float(t)) for t in tau_guesses]
    return eps_inf, poles


def _default_lorentz_guess(
    freqs: np.ndarray,
    n_poles: int,
) -> list[LorentzPole]:
    """Generate a reasonable default initial guess for Lorentz poles."""
    f_min = max(float(np.min(freqs)), 1.0)
    f_max = max(float(np.max(freqs)), f_min * 10)
    omega_guesses = np.logspace(
        np.log10(2 * np.pi * f_min),
        np.log10(2 * np.pi * f_max),
        n_poles,
    )
    poles = []
    for w0 in omega_guesses:
        delta = float(w0 * 0.05)
        kappa = 1.0 * w0 ** 2
        poles.append(LorentzPole(omega_0=float(w0), delta=delta, kappa=kappa))
    return poles


def _adam_step(
    params: jnp.ndarray,
    grad: jnp.ndarray,
    m: jnp.ndarray,
    v: jnp.ndarray,
    step: int,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single Adam optimizer step. Returns (new_params, new_m, new_v)."""
    update, m, v = _adam_update(m, v, grad, step, lr, beta1, beta2, eps)
    return params - update, m, v


def _normalize_probe_spectra(
    s_raw: "jnp.ndarray",
    n_ports: int,
    target_shape: tuple,
    *,
    normalization: str = "per_probe_max",
    reference_probe: "int | None" = None,
) -> "jnp.ndarray":
    """Probe DFT spectra -> diagonal S-proxy, under the selected mode.

    Pure function (unit-tested directly). ``s_raw`` is
    (n_probes, n_freqs) complex; returns ``target_shape`` complex
    ((n_ports, n_ports, n_freqs)) with only the diagonal populated.

    ``per_probe_max``: probe i divided by max|probe i| — shape-only, blind
    to any frequency-independent magnitude change (the legacy proxy).
    ``reference_probe``: probe i divided complex-per-frequency by the
    designated reference probe's spectrum — preserves relative and
    response-vs-reference magnitude and phase; invariant to the shared
    drive amplitude.

    A frequency where the reference recorded nothing is NaN in the whole
    matrix, the zeros between the ports included: nothing was measured there.
    """
    n_probes = s_raw.shape[0]
    s_sim = jnp.zeros(target_shape, dtype=jnp.result_type(s_raw, jnp.complex64))
    if normalization == "per_probe_max":
        (s_raw,), _ = over_power_of_two(s_raw, axis=1)
        if n_probes >= n_ports:
            for i in range(min(n_ports, n_probes)):
                mag = jnp.abs(s_raw[i])
                s_sim = s_sim.at[i, i, :].set(wave_ratio(s_raw[i], jnp.max(mag)))
        else:
            mag = jnp.abs(s_raw[0])
            s_sim = wave_ratio(s_raw[0], jnp.max(mag)).reshape(target_shape)
        return s_sim
    if normalization == "reference_probe":
        ref = s_raw[reference_probe]
        for i in range(min(n_ports, n_probes)):
            s_sim = s_sim.at[i, i, :].set(wave_ratio(s_raw[i], ref))
        return jnp.where(jnp.isfinite(wave_ratio(1., ref)), s_sim, jnp.nan)
    raise ValueError(
        f"normalization must be 'per_probe_max' or 'reference_probe', "
        f"got {normalization!r}"
    )


def _loss_where_measured(s_sim, s_meas, weight_mag, weight_phase):
    """:func:`sparam_loss` as a mean over the entries that have a value."""
    measured = jnp.isfinite(s_sim) & jnp.isfinite(s_meas)
    loss = _curve_loss(s_sim, s_meas, weight_mag, weight_phase, measured)
    return loss * (measured.size / jnp.maximum(measured.sum(), 1))



def _frequencies_without_reference(s_sim, freqs, normalization):
    """The frequencies that no port can be read at; a fit that has no other is refused."""
    diagonal = np.isfinite(np.asarray(s_sim))[np.arange(s_sim.shape[0]), np.arange(s_sim.shape[1])]
    if not diagonal.any(axis=1).all():
        ports = np.flatnonzero(~diagonal.any(axis=1)).tolist()
        what = "the reference probe" if normalization == "reference_probe" else "the probe itself"
        raise RfxRefusal(
            f"differentiable_material_fit: {what} recorded nothing, or no finite value, at every frequency for "
            f"port(s) {ports}, so there is no measurement to fit. Move the probe off the metal and out of a field "
            "null, or choose frequencies the source excites.")
    return np.asarray(freqs)[~diagonal.all(axis=0)]


def _require_supported_fixture(sim) -> None:
    """Admit each factory declaration, including its traced rebuild."""
    from rfx.runners._admission import admit
    admit(sim, "material_fit")
    if any(axis != "z" or sim._mode == "3d" for axis in sim._periodic_axes):
        raise NotImplementedError(
            "differentiable_material_fit() does not support periodic axes "
            "(BoundarySpec per-face periodic declarations). Remove the "
            "periodic-axis override from sim_factory; use Simulation.forward() "
            "with a custom loss to retain it.")


def _on_the_template_mesh(sim, template, mesh):
    """A copy of a trial model that keeps the starting model's mesh; a trial that declares another mesh is refused."""
    own, start = ({**model._declared_mesh, **model.__dict__.get("_frozen_mesh", {})} for model in (sim, template))
    changed = [name[1:] for name in own if not np.array_equal(own[name], start[name])]
    if changed:
        raise RfxRefusal(
            f"differentiable_material_fit(): sim_factory returned a model with another {', '.join(changed)} than "
            "for the starting material. The fit solves every iteration on one mesh; let sim_factory declare the "
            "same mesh for every material.")
    variant = declaration_variant(sim)
    variant.__dict__["_frozen_mesh"] = mesh
    return variant


def _require_ports_clear_of_pec(sim, grid, pec_mask, pec_sheets, pec_wires) -> None:
    """Refuse point ports needing the PEC-edge clearing done by forward()."""
    if pec_mask is None and not pec_sheets and not pec_wires:
        return
    from rfx.boundaries.pec import edge_is_pec, realized_pec_edge_masks
    from rfx.core.jax_utils import is_tracer
    from rfx.simulation import resolve_periodic

    with jax.ensure_compile_time_eval():
        edges = realized_pec_edge_masks(
            pec_mask, sheets=pec_sheets, wires=pec_wires,
            periodic=resolve_periodic(grid, None))
    if any(is_tracer(mask) for mask in edges):
        return
    for pe in sim._ports:
        if edge_is_pec(edges, pe.component, *field_index(grid, pe.position, pe.component)):
            raise NotImplementedError(
                "differentiable_material_fit() does not support add_port() "
                f"on a PEC edge (position={pe.position} m, component={pe.component}"
                "). Move the port off the PEC edge in sim_factory, or "
                "use Simulation.forward() with a custom loss to retain its "
                "port-edge clearing."
            )


def differentiable_material_fit(
    sim_factory: Callable,
    s_measured: np.ndarray,
    freqs: np.ndarray,
    n_debye_poles: int = 1,
    n_lorentz_poles: int = 0,
    *,
    n_iterations: int = 50,
    learning_rate: float = 0.01,
    initial_guess: DebyeFitResult | LorentzFitResult | None = None,
    weight_mag: float = 1.0,
    weight_phase: float = 0.1,
    checkpoint: bool = True,
    verbose: bool = True,
    normalization: str = "per_probe_max",
    reference_probe: "int | None" = None,
) -> MaterialFitResult:
    """Fit dispersive material poles to S-parameter data via jax.grad through FDTD.

    Parameters
    ----------
    sim_factory : callable(eps_inf, debye_poles, lorentz_poles) -> Simulation
        Factory that builds a ``Simulation`` with the given material
        parameters.  The fixture geometry, ports, and probes are set
        inside this callable. It is called once outside the gradient
        tape for static setup and again with traced poles for each loss
        evaluation. Declarations not carried by the fit's assembly are
        refused before FDTD, including wire/passive/MSL/modal
        ports, plain/TFSF sources, lumped RLC, periodic overrides, Kerr,
        conformal walls, point ports on PEC edges, and non-default solver,
        precision, stencil or interface settings. Refinements, non-uniform
        meshes, and surface-impedance sheets retain their existing refusals.
    s_measured : (n_ports, n_ports, n_freqs) complex array
        Measured S-parameter matrix.
    freqs : (n_freqs,) array in Hz
        Frequency points matching ``s_measured``.
    n_debye_poles : int
        Number of Debye poles to fit.
    n_lorentz_poles : int
        Number of Lorentz poles to fit.
    n_iterations : int
        Number of Adam optimization iterations.
    learning_rate : float
        Adam learning rate.
    initial_guess : DebyeFitResult, LorentzFitResult, or None
        Initial pole parameters from ``fit_debye`` / ``fit_lorentz``.
        If None, a frequency-band-based default is used. Initial eps_inf below
        1 is refused; Adam updates project eps_inf to at least 1.
    weight_mag, weight_phase : float
        Weights for magnitude and phase in the S-parameter loss
        (:func:`sparam_loss`); the magnitude error is relative to each
        measured curve's peak.
    checkpoint : bool
        Use ``jax.checkpoint`` in the FDTD loop (recommended).
    verbose : bool
        Print progress.
    normalization : {"per_probe_max", "reference_probe"}
        Loss-proxy normalization mode (see the module
        docstring's ACCURACY CAVEAT for when each is appropriate).
        ``"per_probe_max"`` (default, legacy) is shape-only and BLIND to
        magnitude-acting parameters such as conductivity;
        ``"reference_probe"`` divides every probe spectrum, complex and
        per-frequency, by the designated reference probe's spectrum, so
        magnitude and inter-probe level enter the loss while the shared
        drive amplitude cancels.
    reference_probe : int or None
        Required (and only used) with ``normalization="reference_probe"``:
        index into the fixture's registered probe list of the probe that
        records the reference (incident-side) signal. Must not be one of
        the first ``n_ports`` probes — those are the response probes the
        proxy is built from, and self-referencing would reintroduce the
        degeneracy this mode exists to remove.

    Returns
    -------
    MaterialFitResult
        ``final_s_params`` carries the LAST iteration's model-side proxy
        spectrum (same normalization as the loss) — previously this field
        was always ``None``.
    """
    from rfx.simulation import run as sim_run, make_port_source, make_probe, resolve_periodic
    from rfx.sources.sources import LumpedPort, setup_lumped_port

    freqs = np.asarray(freqs, dtype=np.float64)
    s_measured = np.asarray(s_measured)

    if initial_guess is not None:
        from rfx.material_fit import DebyeFitResult, LorentzFitResult

        if isinstance(initial_guess, DebyeFitResult):
            eps_inf_init = initial_guess.eps_inf
            debye_init = list(initial_guess.poles)
            lorentz_init = []
            n_debye_poles = len(debye_init)
        elif isinstance(initial_guess, LorentzFitResult):
            eps_inf_init = initial_guess.eps_inf
            debye_init = []
            lorentz_init = list(initial_guess.poles)
            n_lorentz_poles = len(lorentz_init)
        else:
            raise TypeError(f"Unsupported initial_guess type: {type(initial_guess)}")
    else:
        eps_inf_init, debye_init = _default_debye_guess(freqs, n_debye_poles)
        lorentz_init = _default_lorentz_guess(freqs, n_lorentz_poles)

    if eps_inf_init < _EPS_INF_FLOOR:
        raise RfxRefusal(
            f"initial eps_inf={eps_inf_init:g} is below {_EPS_INF_FLOOR:g}; "
            "fit_debye and fit_lorentz return eps_inf >= 1 when fitted freely; "
            "older results or fits with a fixed eps_inf below 1 are not accepted")

    while len(debye_init) < n_debye_poles:
        debye_init.append(DebyePole(delta_eps=1.0, tau=1e-11))
    while len(lorentz_init) < n_lorentz_poles:
        omega0 = 2 * np.pi * float(np.mean(freqs))
        lorentz_init.append(
            LorentzPole(omega_0=omega0, delta=omega0 * 0.05, kappa=omega0 ** 2)
        )

    dummy_sim = sim_factory(
        eps_inf_init,
        debye_init[:n_debye_poles],
        lorentz_init[:n_lorentz_poles],
    )
    from rfx._internal._precision import resolve_field_dtype
    resolve_field_dtype(dummy_sim._precision)
    s_meas_jnp = jnp.array(s_measured)
    params = _poles_to_params(eps_inf_init, debye_init[:n_debye_poles],
                             lorentz_init[:n_lorentz_poles])

    def forward(p, *, _fixture=None, _validate_only=False):
        """log-space params -> FDTD -> S-params -> loss scalar."""
        eps_inf, debye_poles = _params_to_debye_poles(p, n_debye_poles)
        lorentz_offset = 1 + 2 * n_debye_poles
        lorentz_poles = _params_to_lorentz_poles(p, n_lorentz_poles, lorentz_offset)

        sim = (_fixture if _fixture is not None
               else _on_the_template_mesh(sim_factory(eps_inf, debye_poles, lorentz_poles), dummy_sim, template_mesh))

        field_dtype = resolve_field_dtype(sim._precision) or jnp.float32

        from rfx.materials.thin_conductor import refuse_f0_sheets as _refuse_f0
        from rfx.model.wall_loss import refuse_wall_loss
        refuse_wall_loss(sim, "differentiable material fit")
        _refuse_f0(sim._thin_conductors, "differentiable material fit")
        _require_supported_fixture(sim)
        if _validate_only:
            return None
        from rfx.model.point_placement import admit_simulation_points
        admit_simulation_points(sim, grid)
        _fit_pec_sheets: list = []
        _fit_pec_wires: list = []
        materials, debye_spec, lorentz_spec, pec_mask, *_ = sim._assemble_materials(
            grid, pec_sheets=_fit_pec_sheets, pec_wires=_fit_pec_wires)
        _require_ports_clear_of_pec(sim, grid, pec_mask, _fit_pec_sheets, _fit_pec_wires)

        loaded_ports = []
        for pe in sim._ports:
            lp = LumpedPort(
                position=pe.position,
                component=pe.component,
                impedance=pe.impedance,
                excitation=pe.waveform, allow_in_absorber=pe.allow_in_absorber,
            )
            materials = setup_lumped_port(grid, lp, materials)
            loaded_ports.append(lp)

        from rfx.model.materials import with_components
        periodic = resolve_periodic(grid, None)
        materials = with_components(materials, grid, periodic=periodic,
            debye_spec=debye_spec, lorentz_spec=lorentz_spec, field_dtype=field_dtype)

        debye = None
        if debye_spec is not None:
            debye_poles_spec, debye_masks = debye_spec
            debye = init_debye(
                debye_poles_spec, materials, dt, mask=debye_masks,
                periodic=periodic, field_dtype=field_dtype)

        lorentz = None
        if lorentz_spec is not None:
            lorentz_poles_spec, lorentz_masks = lorentz_spec
            lorentz = init_lorentz(
                lorentz_poles_spec, materials, dt, mask=lorentz_masks,
                periodic=periodic, field_dtype=field_dtype)

        sources = []
        for lp in loaded_ports:
            sources.append(make_port_source(grid, lp, materials, n_steps))

        probes = []
        for pe in sim._probes:
            probes.append(make_probe(grid, pe.position, pe.component))

        boundary = "pec"
        if hasattr(sim, '_boundary'):
            boundary = sim._boundary

        result = sim_run(
            grid, materials, n_steps,
            boundary=boundary,
            debye=debye,
            lorentz=lorentz,
            sources=sources,
            probes=probes,
            checkpoint=checkpoint,
            pec_mask=pec_mask,
            pec_sheets=tuple(_fit_pec_sheets),
            pec_wires=tuple(_fit_pec_wires),
        )

        ts = result.time_series

        s_raw = jnp.stack([
            dft.transform(ts[:, i], freqs, dt, pe.component[0].upper(), window="rect")
            for i, pe in enumerate(sim._probes)
        ], axis=1).T

        n_ports = s_meas_jnp.shape[0]
        s_sim = _normalize_probe_spectra(
            s_raw, n_ports, s_meas_jnp.shape,
            normalization=normalization, reference_probe=reference_probe,
        )

        return _loss_where_measured(s_sim, s_meas_jnp, weight_mag, weight_phase), s_sim

    forward(params, _fixture=dummy_sim, _validate_only=True)
    grid = dummy_sim._build_grid()
    template = declaration_variant(dummy_sim)
    template._freeze_mesh()
    template_mesh = template.__dict__["_frozen_mesh"]
    dt = grid.dt
    n_steps = grid.num_timesteps(num_periods=20.0)

    if normalization not in ("per_probe_max", "reference_probe"):
        raise ValueError(
            f"normalization must be 'per_probe_max' or 'reference_probe', "
            f"got {normalization!r}"
        )
    _n_ports_meas = int(s_measured.shape[0])
    _n_fixture_probes = len(dummy_sim._probes)
    if normalization == "reference_probe":
        if reference_probe is None:
            raise ValueError(
                "normalization='reference_probe' requires reference_probe= "
                "(index into the fixture's registered probe list of the "
                "incident-side reference probe)."
            )
        _ref = int(reference_probe)
        if not (-_n_fixture_probes <= _ref < _n_fixture_probes):
            raise ValueError(
                f"reference_probe={reference_probe} is outside the fixture's "
                f"probe list (n_probes={_n_fixture_probes})."
            )
        _ref_pos = _ref % _n_fixture_probes
        if _ref_pos < _n_ports_meas:
            raise ValueError(
                f"reference_probe={reference_probe} indexes one of the first "
                f"n_ports={_n_ports_meas} probes, which are the response "
                "probes the proxy is built from — self-referencing "
                "reintroduces the magnitude degeneracy this mode removes. "
                "Register a dedicated incident-side probe and point at it."
            )
        if _n_fixture_probes < _n_ports_meas + 1:
            raise ValueError(
                "normalization='reference_probe' needs at least "
                f"n_ports+1={_n_ports_meas + 1} registered probes "
                f"(response probes + the reference); fixture has "
                f"{_n_fixture_probes}."
            )
        reference_probe = _ref_pos

    grad_fn = jax.value_and_grad(forward, has_aux=True)

    m = jnp.zeros_like(params)
    v = jnp.zeros_like(params)
    loss_history = []
    last_s_sim = None

    for it in range(n_iterations):
        (loss_val, s_sim_aux), grad = grad_fn(params)
        unread = _frequencies_without_reference(s_sim_aux, freqs, normalization)
        if unread.size and it == 0:
            warnings.warn(
                f"differentiable_material_fit: the reference recorded nothing at {unread.size} of {np.size(freqs)} "
                f"frequencies ({unread.tolist()} Hz); the fit leaves them out and final_s_params is NaN there.",
                AccuracyWarning, stacklevel=2)
        loss_val = float(loss_val)
        loss_history.append(loss_val)
        last_s_sim = s_sim_aux

        step, m, v = _adam_update(m, v, grad, it, learning_rate)
        params = params - step
        params = params.at[0].set(jnp.maximum(params[0], np.log(_EPS_INF_FLOOR)))

        if verbose and (it % 10 == 0 or it == n_iterations - 1):
            print(f"  iter {it:4d}  loss = {loss_val:.6e}  "
                  f"|grad| = {float(jnp.max(jnp.abs(grad))):.3e}")

    final_eps_inf, final_debye = _params_to_debye_poles(params, n_debye_poles)
    lorentz_offset = 1 + 2 * n_debye_poles
    final_lorentz = _params_to_lorentz_poles(params, n_lorentz_poles, lorentz_offset)

    eps_inf_out = float(final_eps_inf)
    _warn_fit_bounds(eps_inf_out)
    debye_out = [
        DebyePole(delta_eps=float(p.delta_eps), tau=float(p.tau))
        for p in final_debye
    ]
    lorentz_out = [
        LorentzPole(omega_0=float(p.omega_0), delta=float(p.delta), kappa=float(cast(float, p.kappa)))
        for p in final_lorentz
    ]

    return MaterialFitResult(
        eps_inf=eps_inf_out,
        debye_poles=debye_out,
        lorentz_poles=lorentz_out,
        loss_history=loss_history,
        final_s_params=(None if last_s_sim is None
                        else np.asarray(last_s_sim)),
        freqs=freqs,
        converged=_loss_has_plateaued(loss_history),
    )
