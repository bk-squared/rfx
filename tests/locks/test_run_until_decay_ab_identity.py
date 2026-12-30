"""A/B identity gate for the W6.1 shared Yee step kernel, and W6.2 explicit
checkpoint_segments guard for run_until_decay.

``run`` (jax.lax.scan) and ``run_until_decay`` (Python loop + jax.jit) now
share ONE per-step kernel via ``make_core_step``.  This test pins that the
two execution harnesses produce the same trajectory when forced to take the
same number of steps with the same source.

The decay path is forced to run exactly ``N`` steps:
  * ``decay_by=0.0``      → ``val_sq < 0`` is never true, so the early-stop
                            branch can never fire.
  * ``min_steps=N``       → no stop before N steps anyway.
  * ``check_interval>N``  → the decay-check branch is never even evaluated.

2026-10-06 scale update
-----------------------
The component-magnitude term below now uses max|E| or max|H| over both
harnesses. The C*N*eps growth law and curl coupling are unchanged. Historical
measurements below describe the earlier component-scale floor; they are not
new measurements of the field-scale floor.

Historical agreement level
--------------------------
Target was bit-identical (``np.array_equal``).  The two harnesses do NOT
agree bit-for-bit — they agree to the float32 epsilon scale.  Re-measured on
this fixture (CPU, jax 0.11.1, N=80, 2026-09-05): the probe series agrees to
8.2e-7 relative (abs 9.2e-12); the fields agree to at most 2.3e-6 of a
component's own peak (hx, abs 1.0e-13), and the largest ABSOLUTE field
difference is 2.9e-11 (ez, 1.2e-7 of its peak).  The numerically-null hz
supports no relative statement (its own peak is roundoff).  The earlier
"~2.4e-7 relative" figure quoted here was neither of those two field numbers
and did not reproduce. On the tau = 8 dt scene (2026-10-12, Mac CPU) the
probe agrees to 1.35e-8 (2.0e-6 of its 6.59e-3 peak) and the largest field
difference is 7.4e-8 (ez, 1.3e-5 of its peak); rtol*|b| is still below atol
on every compared element.
This is a PRE-EXISTING difference, not introduced by the W6.1 refactor:
``run`` compiles its body inside ``jax.lax.scan`` while ``run_until_decay``
compiles a standalone ``jax.jit`` step driven from a Python loop, and XLA
fuses / contracts the float32 Yee arithmetic differently between the two.

This was verified by running this exact A/B on the pre-refactor
``simulation.py`` (``git stash`` of the refactor): the pre-refactor code
reports the IDENTICAL ``max abs diff = 7.276e-12`` on the probe series with
byte-identical per-element values, confirming the shared-kernel refactor
reproduces both the scan path and the loop path bit-exactly.

We therefore gate at the reassociation agreement level via ``np.allclose``
rather than ``np.array_equal``.  ``rtol`` is left at the pre-existing 1e-6;
it is retained only so the gate keeps a relative component if the fixture
ever grows a much larger dynamic range.  Measured on this fixture under the
DERIVED floors it binds NOTHING: ``rtol*|b| < atol`` on all 750 000 compared
field elements and all 80 probe samples, so the gate is in practice pure-atol.
Under the RETIRED flat ``atol = 1e-10`` that was not quite true — ``rtol*|b|``
exceeded the floor on the 9 peak E elements (1 ez at 2.45e-10, 4 ex and 4 ey
at 1.01e-10) of 375 000 E elements, and nowhere in H.  Immaterial to any
verdict, but "rtol bound nothing under the old floor either" would be false.
Do not read "rtol unchanged" as a statement that the gate's sensitivity is
unchanged — the atol is what gates here.

The absolute floor is no longer the flat ``atol = 1e-10``: that literal was
calibrated to the CPU reassociation scale and is EXCEEDED on GPU (RTX4090:
max abs diff 1.037e-10 > 1e-10 on the probe series).  It is replaced by
floors DERIVED AT RUNTIME from the working dtype's epsilon, the step count,
and the magnitude of EACH COMPARED COMPONENT (with the Yee curl's own E↔H
coupling coefficient carrying one group's roundoff into the other); see the
block above ``_curl_roundoff_coupling`` for the full derivation.  Per
component, not one shared floor: the E and H groups differ by ~1/Z0 in SI
units, so a single E-scale floor would leave the H checks inert (it did —
that is the defect this file's second revision fixes).

Sensitivity of the derived floors (see ``_field_reassoc_atols``):

* for any component whose floor is set by its OWN magnitude, the floor sits
  ``C*n_steps*eps / 1e-3`` = 26x below a 0.1%-relative change — an identity
  in C, n_steps and dtype, independent of the fixture;
* for a component whose floor is set by the CROSS-COUPLED roundoff (here
  hx/hy, whose own peaks are below ``k*max|E|``) the margin is smaller and
  is computed at runtime; measured on this fixture 3.1x (hx) / 3.6x (hy), so
  a 0.1% change in H still reds and a 1% change reds at ~30x;
* what the change COSTS against the retired flat 1e-10 (independent review of
  PR #899, measured on CPU jax 0.6.2): the H floors land at 1.42e-11, 7x
  TIGHTER; the probe series loosens 4.3x (4.29e-10), ex/ey 38x (3.84e-9), ez
  94x (9.36e-9) — the E gate now catches 0.0038% of a component's own peak
  where the flat floor caught 0.00004% of the ez peak. An injected
  source-amplitude error of 1e-5 relative is caught by the retired floor and
  MISSED by the derived floors; at 1e-4 both catch it, so roughly one decade
  of sensitivity in the 1e-5..1e-4 band is given up. No known
  harness-divergence class lives there; an off-by-one step reds at
  3400..5500x the floor on every driven component.
* for a numerically-null component (hz here) no relative statement exists —
  its floor is the coupled-state roundoff by construction, which is exactly
  what keeps it from redding on pure noise.

The floors are linear in n_steps because the forward rounding error of an N-step float32
recurrence grows at most linearly in N, the worst case in which per-step rounding
accumulates coherently rather than as a sqrt(N) random walk, and one measured N gives no
growth law to fit instead.
"""

import math

import jax
import pytest
import numpy as np

from rfx.grid import Grid
from rfx.core.yee import init_materials, EPS_0, MU_0
from rfx.sources.sources import GaussianPulse
from rfx.simulation import run, run_until_decay, make_source, make_probe

LOCK_PROVENANCE = {
    "fixture": "none",
    "generator": "hand-derived",
    "commit": "9230fde",
    "date": "2026-10-12",
    "run_id": ("local (Mac CPU derivation) + VESSL 369367270791 (GPU: scan-vs-jitloop "
               "probe difference 1.583e-8 on the tau = 8 dt scene)"),
    "host": "macOS arm64 jax 0.10.2 cpu; GPU evidence remilab RTX 2070 SUPER jax 0.10.2",
    "pinned_until": "2027-04-12",
}

_RTOL = 1e-6


_REASSOC_COHERENCE_C = 4.0

_E_COMPS = ("ex", "ey", "ez")
_H_COMPS = ("hx", "hy", "hz")


def _curl_roundoff_coupling(grid, materials):
    """Per-step Yee-curl coupling coefficients ``(k_he, k_eh)``.

    ``k_he`` carries an E-side absolute roundoff into H per step
    (``dt / (mu_r*MU_0*d)``); ``k_eh`` carries an H-side roundoff into E
    (``dt / (eps_r*EPS_0*d)``).  Both are read from the grid and the material
    arrays, and both take the worst (largest-coefficient) cell: the smallest
    cell size present and the smallest relative material constant.

    Axis-aware: ``d`` is the minimum of whatever cell sizes the grid exposes,
    so a rectilinear grid is not assumed cubic.  Each candidate is reduced
    with ``np.min`` rather than ``float()`` because those attributes are not
    all scalars: ``rfx.nonuniform.NonUniformGrid`` carries ``dz`` as an
    ``(nz,)`` array and the per-cell profiles ``dx_arr`` / ``dy_arr`` next to
    the scalar boundary ``dx`` / ``dy``, and ``float()`` on the array raised
    ``TypeError: Only scalar arrays can be converted to Python scalars``.
    The per-cell profiles are included where present, since the smallest cell
    anywhere is the largest-coefficient cell and therefore the conservative
    choice for a floor.
    """
    cell_sizes = []
    for name in ("dx", "dy", "dz", "dx_arr", "dy_arr"):
        value = getattr(grid, name, None)
        if value is None:
            continue
        cell_sizes.append(float(np.min(np.asarray(value))))
    d = min(cell_sizes)
    mu_min = float(np.min(np.asarray(materials.mu_r))) * MU_0
    eps_min = float(np.min(np.asarray(materials.eps_r))) * EPS_0
    dt = float(grid.dt)
    return dt / (mu_min * d), dt / (eps_min * d)


def _reassoc_atol(arrays, n_steps):
    """Reassociation floor for ONE group of mutually compared arrays.

    ``C * n_steps * finfo(dtype).eps * max|arrays|``.  Used for the probe time
    series (a single scalar observable).  For the Yee state use
    :func:`_field_reassoc_atols`, which keeps E and H scales separate.
    """
    arrays = [np.asarray(a) for a in arrays]
    dtype = arrays[0].dtype
    eps = float(np.finfo(dtype).eps)
    scale = max(float(np.max(np.abs(a))) for a in arrays)
    return _REASSOC_COHERENCE_C * float(n_steps) * eps * scale


def _field_reassoc_atols(arrays_by_comp, n_steps, grid, materials):
    """Per-component reassociation floors for the six Yee components.

    ``arrays_by_comp`` maps a component name to the list of arrays being
    compared for it (one per harness).  Each component's floor is set by its
    FIELD's peak (E or H), raised to the cross-coupled roundoff scale
    (``k * max|partner group|``) when that is larger -- which is what bounds a
    numerically-null component.

    Returns ``(atols, scales, peaks)``: the floor, the scale it was built from
    and the component's own peak, all per component, so callers can report
    which term set each floor.
    """
    peaks = {}
    dtype = None
    for comp, arrays in arrays_by_comp.items():
        arrays = [np.asarray(a) for a in arrays]
        if dtype is None:
            dtype = arrays[0].dtype
        peaks[comp] = max(float(np.max(np.abs(a))) for a in arrays)
    eps = float(np.finfo(dtype).eps)
    k_he, k_eh = _curl_roundoff_coupling(grid, materials)

    max_e = max((peaks[c] for c in _E_COMPS if c in peaks), default=0.0)
    max_h = max((peaks[c] for c in _H_COMPS if c in peaks), default=0.0)

    atols, scales = {}, {}
    for comp, peak in peaks.items():
        if comp in _H_COMPS:
            group_peak, cross = max_h, k_he * max_e
        elif comp in _E_COMPS:
            group_peak, cross = max_e, k_eh * max_h
        else:  # pragma: no cover
            group_peak, cross = peak, 0.0
        scales[comp] = max(group_peak, cross)
        atols[comp] = _REASSOC_COHERENCE_C * float(n_steps) * eps * scales[comp]
    return atols, scales, peaks


def _build():
    """Small PEC box, one Gaussian Ez source, one Ez probe."""
    grid = Grid(freq_max=10e9, domain=(0.048, 0.048, 0.048))
    materials = init_materials(grid.shape)
    n_steps = 80

    FRACTIONAL_BANDWIDTH = 0.8
    TAU_IN_TIME_STEPS = 8.0
    pulse = GaussianPulse(f0=1.0 / (math.pi * FRACTIONAL_BANDWIDTH * TAU_IN_TIME_STEPS
                                    * float(grid.dt)),
                          bandwidth=FRACTIONAL_BANDWIDTH)
    assert 2.0 * pulse.t0 <= 60 * float(grid.dt), "the tau = 8 dt pulse is complete by step 60 of the 80-step record"
    src = make_source(grid, (0.018, 0.024, 0.024), "ez", pulse, n_steps)
    prb = make_probe(grid, (0.030, 0.024, 0.024), "ez")
    return grid, materials, n_steps, [src], [prb]


def test_run_until_decay_ab_identity():
    grid, materials, n_steps, sources, probes = _build()
    assert 2.0 / math.sqrt(math.prod(_curl_roundoff_coupling(grid, materials))) <= _REASSOC_COHERENCE_C, (
        "C covers the factor 2 between two independently rounded harnesses times 1/S, by which the propagated E-to-H coupling exceeds the one-step k_he")

    res_scan = run(
        grid, materials, n_steps,
        sources=sources, probes=probes,
        return_state=True,
    )

    res_loop = run_until_decay(
        grid, materials,
        decay_by=0.0,
        check_interval=n_steps + 1,
        min_steps=n_steps,
        max_steps=n_steps,
        monitor_component="ez",
        sources=sources, probes=probes,
        return_state=True,
    )

    assert res_scan.time_series.shape[0] == n_steps
    assert res_loop.time_series.shape[0] == n_steps

    ts_scan = np.asarray(res_scan.time_series)
    ts_loop = np.asarray(res_loop.time_series)
    assert ts_scan.shape == ts_loop.shape
    atol_ts = _reassoc_atol([ts_scan, ts_loop], n_steps)
    assert 1e-3 * np.max(np.abs(ts_scan)) > 10.0 * atol_ts, "the probe carries the pulse"
    assert np.allclose(ts_scan, ts_loop, rtol=_RTOL, atol=atol_ts), (
        "probe time series differ beyond derived scan-vs-jitloop reassociation "
        f"floor (atol={atol_ts:.3e}); "
        f"max abs diff = {np.max(np.abs(ts_scan - ts_loop)):.3e}"
    )

    comps = _E_COMPS + _H_COMPS
    arrays_by_comp = {
        c: [np.asarray(getattr(res_scan.state, c)),
            np.asarray(getattr(res_loop.state, c))]
        for c in comps
    }
    atols, scales, peaks = _field_reassoc_atols(
        arrays_by_comp, n_steps, grid, materials
    )
    assert peaks["hx"] > atols["hx"] and peaks["ez"] > atols["ez"], (peaks, atols)
    for comp in comps:
        a, b = arrays_by_comp[comp]
        atol = atols[comp]
        group_peak = max(peaks[c] for c in (_E_COMPS if comp in _E_COMPS else _H_COMPS))
        floored_by = "field magnitude" if scales[comp] <= group_peak else "curl coupling"
        assert np.allclose(a, b, rtol=_RTOL, atol=atol), (
            f"final {comp} differs beyond its derived reassociation floor "
            f"(atol={atol:.3e}, scale={scales[comp]:.3e} set by {floored_by}, "
            f"own peak={peaks[comp]:.3e}); "
            f"max abs diff = {np.max(np.abs(a - b)):.3e}"
        )


def test_checkpoint_segments_raises():
    """W6.2: checkpoint_segments is explicitly unsupported on the decay path.

    run_until_decay uses a Python loop, not jax.lax.scan, so scan-level
    gradient checkpointing does not apply.  Passing checkpoint_segments=N
    must raise NotImplementedError with a descriptive message rather than
    silently accepting the parameter and doing nothing.
    """
    grid, materials, _n, sources, probes = _build()
    with pytest.raises(NotImplementedError, match="checkpoint_segments"):
        run_until_decay(
            grid, materials,
            decay_by=0.0,
            min_steps=1,
            max_steps=1,
            check_interval=2,
            sources=sources,
            probes=probes,
            checkpoint_segments=4,
        )
