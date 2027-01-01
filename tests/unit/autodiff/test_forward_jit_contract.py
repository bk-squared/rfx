"""``forward()`` under ``jax.jit``: set-up is concrete, time stepping is recorded (#1367, #1354, #1364).

The rule, whatever the port or monitor: set-up that reads only the
declaration is evaluated while the caller's function is traced, and the
time-stepping loop is compiled into the caller's program. Before it, #1229
evaluated set-up at trace time for a whitelist of ports (wire ports, loaded
ports on the graded lane) and recorded it for every other model, so a host
read of declaration-only data failed under ``jax.jit``:

* an MSL port's geometry check reads the realized PEC edge mask
  (``TracerArrayConversionError`` at ``rfx/sources/msl_port.py``, #1367);
* ``compute_far_field`` reads the NTFF box's frequencies (#1364; the
  transform on its own is pinned in ``tests/unit/farfield/test_farfield_jit_dispatch.py``).

And for a whitelisted model with no traced input, the time stepping itself ran
while tracing: JAX 0.6.2 (the CI build) raised ``Evaluation rule for 'empty'
not implemented`` (#1354), and 0.10.2 ran the solve uncompiled.

One tiny model per host-read class (wire port, MSL port, graded lumped port,
NTFF box with a far-field loss), on the uniform and graded lanes, under
``jax.jit(jax.value_and_grad)`` with a design input and ``jax.jit`` with no
traced input. Each must trace and agree with the plain call under the
cross-trace rule: the per-step probe record within 9 float32 ULP at its peak,
quantities summed over the record (objective, gradient, far field, S) within
1e-4 of their peak. The time-stepping scan must appear in the jaxpr of a
function with no traced input, for every model. There is no whitelist, so a
port type added later is covered by construction.

Two of the boards are open (CPML, a lumped port per lane) and run 120 steps.
When the loop's operands reached it as constants of the caller's program,
XLA rewrote the loop around their values: the PEC boards at 40 steps still
agreed with the plain call to 3 ULP, while the open boards read 26-33 ULP at
120 steps (up to 128 at 200). ``recorded_scan`` hands the loop operands the
compiler cannot read, as a plain call does, and the jitted record equals
the plain call's.
"""

from __future__ import annotations

import functools
import platform

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation

MM = 1e-3
N_STEPS = 40
N_STEPS_OPEN = 120
MAX_ULP_AT_PEAK = 9
MAX_REL_SUMMED = 1.0e-4
DZ = np.concatenate([np.full(6, 0.5), 0.5 * 1.25 ** np.arange(1, 6)]) * MM
DESIGN_BOX = ((9 * MM, 3 * MM, 1.5 * MM), (11 * MM, 5 * MM, 2.5 * MM))
THETA = np.linspace(0.2, 2.9, 4)
PHI = np.array([0.0, 1.5])

pytestmark = pytest.mark.gpu_gate


def _ulp_at_peak(plain, other):
    """``max|plain - other|`` in float32 spacings at ``max|plain|``."""
    plain = np.asarray(plain, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    return float(np.max(np.abs(plain - other))
                 / np.spacing(np.float32(np.max(np.abs(plain)))))


def _rel_at_peak(plain, other):
    """``max|plain - other| / max|plain|``."""
    plain = np.asarray(plain).astype(np.complex128)
    other = np.asarray(other).astype(np.complex128)
    return float(np.max(np.abs(plain - other)) / np.max(np.abs(plain)))


def _pulse():
    return GaussianPulse(f0=8e9, bandwidth=0.8)


def _board(graded, domain_xy=(16, 12), height=8, boundary="pec"):
    """eps_r 3 substrate (z 1-3 mm) on a PEC ground (z 0-1 mm).

    Closed PEC walls by default: the subject is tracing, and absorbers would
    double the compile time of every case. ``boundary="cpml"`` (4 layers)
    for the open boards.
    """
    extra = {"dz_profile": DZ} if graded else {}
    if boundary == "cpml":
        extra["cpml_layers"] = 4
    height_m = float(DZ.sum()) if graded else height * MM
    sim = Simulation(freq_max=16e9,
                     domain=(domain_xy[0] * MM, domain_xy[1] * MM, height_m),
                     dx=1.0 * MM, boundary=boundary, **extra)
    sim.add_material("sub", eps_r=3.0)
    sim.add(Box((2 * MM, 2 * MM, 1 * MM), (14 * MM, 10 * MM, 3 * MM)),
            material="sub")
    sim.add(Box((2 * MM, 2 * MM, 0), (14 * MM, 10 * MM, 1 * MM)),
            material="pec")
    return sim


def _wire(graded):
    sim = _board(graded)
    sim.add_port(position=(6 * MM, 6 * MM, 1 * MM), component="ez",
                 extent=2 * MM, impedance=50.0, direction="-x",
                 waveform=_pulse())
    sim.add_probe((10 * MM, 6 * MM, 2 * MM), "ez")
    return sim


def _msl(graded):
    sim = _board(graded, domain_xy=(24, 12))
    sim.add(Box((5 * MM, 5 * MM, 3 * MM), (22 * MM, 7 * MM, float(np.cumsum(DZ)[7]) if graded else 4 * MM)),
            material="pec")
    sim.add_msl_port(position=(5 * MM, 6 * MM, 1 * MM), width=2 * MM,
                     height=2 * MM, direction="+x", impedance=50.0,
                     waveform=_pulse())
    sim.add_probe((15 * MM, 6 * MM, 2 * MM), "ez")
    return sim


def _lumped(graded, boundary="pec"):
    sim = _board(graded, boundary=boundary)
    sim.add_port(position=(6 * MM, 6 * MM, 2 * MM), component="ez",
                 impedance=50.0, waveform=_pulse())
    sim.add_probe((10 * MM, 6 * MM, 2 * MM), "ez")
    return sim


def _ntff(graded):
    sim = _board(graded, domain_xy=(16, 16), height=12, boundary="cpml")
    sim.add_source((8 * MM, 8 * MM, 2 * MM), "ez", waveform=_pulse(),
                   amplitude_kind="field")
    sim.add_probe((10 * MM, 6 * MM, 2 * MM), "ez")
    sim.add_ntff_box((1 * MM, 1 * MM, 1 * MM), (15 * MM, 15 * MM, 6 * MM),
                     freqs=np.array([7e9, 8e9]))
    return sim


def _lumped_open(graded):
    return _lumped(graded, boundary="cpml")


MODELS = {
    "wire port/uniform": (_wire, False, "s", "box", N_STEPS),
    "wire port/graded": (_wire, True, "s", "box", N_STEPS),
    "msl port/uniform": (_msl, False, None, "box", N_STEPS),
    "msl port/graded": (_msl, True, None, "eps", N_STEPS),
    "lumped port/graded": (_lumped, True, None, "box", N_STEPS),
    "ntff + compute_far_field/uniform": (_ntff, False, "far field", "box", N_STEPS),
    "ntff + compute_far_field/graded": (_ntff, True, "far field", "box", N_STEPS),
    "lumped port, cpml/uniform": (_lumped_open, False, "s", "box", N_STEPS_OPEN),
    "lumped port, cpml/graded": (_lumped_open, True, None, "box", N_STEPS_OPEN),
}


def _grid(sim, graded):
    return sim._build_nonuniform_grid() if graded else sim._build_grid()


def _design_shape(sim, graded, design):
    grid = _grid(sim, graded)
    if design == "eps":
        return tuple(grid.shape)
    if graded:
        from rfx.nonuniform import position_to_index
        lo = position_to_index(grid, DESIGN_BOX[0])
        hi = position_to_index(grid, DESIGN_BOX[1])
    else:
        lo = grid.position_to_index(DESIGN_BOX[0])
        hi = grid.position_to_index(DESIGN_BOX[1])
    return tuple(int(hi[d]) - int(lo[d]) + 1 for d in range(3))


def _run(sim, graded, observable, design, n_steps, eps):
    """``forward()`` -> (probe record, the summed observable or None)."""
    kw = {}
    if eps is not None and design == "eps":
        kw["eps_override"] = eps
    elif eps is not None:
        kw = {"design_box": DESIGN_BOX, "design_eps_override": eps}
    if observable == "s":
        kw["port_s11_freqs"] = (np.linspace(sim._freq_max / 10, sim._freq_max, 50)
                                if graded else np.array([6e9, 8e9], np.float32))
    r = sim.forward(n_steps=n_steps, skip_preflight=True, checkpoint=False, **kw)
    summed = None
    if observable == "far field":
        from rfx.measurement.farfield import compute_far_field
        ff = compute_far_field(r.ntff_data, r.ntff_box, _grid(sim, graded),
                               THETA, PHI)
        summed = jnp.stack([ff.E_theta, ff.E_phi])
    elif observable == "s":
        summed = r.s_params
    return r.time_series, summed


def _loss(sim, graded, observable, design, n_steps):
    """A smooth O(1) objective of the record and the summed observable.

    Each part is divided by its own peak (held constant for the gradient):
    the lanes' records span 1e-4 to 1e5 V/m at 40 steps, and the far field
    of a 40-step record is far below 1 V/m.
    """
    def _normalized_power(a):
        a = jnp.asarray(a)
        peak = jax.lax.stop_gradient(jnp.max(jnp.abs(a)))
        return jnp.mean(jnp.abs(a / peak) ** 2)

    def loss(eps):
        ts, summed = _run(sim, graded, observable, design, n_steps, eps)
        out = _normalized_power(ts)
        if summed is not None:
            out = out + _normalized_power(summed)
        return out
    return loss


@functools.lru_cache(maxsize=None)
def _model(name):
    build, graded, observable, design, n_steps = MODELS[name]
    return build(graded), graded, observable, design, n_steps


GRAD_MODELS = sorted(name for name, m in MODELS.items() if m[4] == N_STEPS)


@pytest.mark.parametrize("name", GRAD_MODELS)
def test_jit_of_the_gradient_equals_the_plain_call(name):
    """``jax.jit(jax.value_and_grad(loss))`` with a design input traces and
    agrees with the plain call (the objective and its gradient are sums over
    the record: 1e-4 of the peak).
    The open boards are excluded from the gradient comparison because their subject is the per-step
    record.
    """
    sim, graded, observable, design, n_steps = _model(name)
    loss = _loss(sim, graded, observable, design, n_steps)
    eps = jnp.asarray(2.0 + np.random.default_rng(3).random(
        _design_shape(sim, graded, design)), jnp.float32)

    v, g = jax.value_and_grad(loss)(eps)
    vj, gj = jax.jit(jax.value_and_grad(loss))(eps)
    assert np.isfinite(float(v)) and float(jnp.max(jnp.abs(g))) > 0.0
    assert np.all(np.isfinite(np.asarray(g)))
    assert _rel_at_peak(v, vj) <= MAX_REL_SUMMED, (float(v), float(vj))
    assert _rel_at_peak(g, gj) <= MAX_REL_SUMMED, _rel_at_peak(g, gj)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_jit_with_no_traced_input_equals_the_plain_call(name):
    """``jax.jit`` of a function with no traced input compiles the solve (the
    #1354 case) and agrees with the plain call: the probe record within 9 ULP
    at its peak, the far field or S within 1e-4 of its peak."""
    sim, graded, observable, design, n_steps = _model(name)

    def solve():
        return _run(sim, graded, observable, design, n_steps, None)

    ts, summed = solve()
    ts_j, summed_j = jax.jit(solve)()
    assert float(np.max(np.abs(np.asarray(ts)))) > 0.0
    assert _ulp_at_peak(ts, ts_j) <= MAX_ULP_AT_PEAK, _ulp_at_peak(ts, ts_j)
    if summed is not None:
        assert _rel_at_peak(summed, summed_j) <= MAX_REL_SUMMED


def _scan_lengths(jaxpr):
    """Lengths of every ``scan`` in a (closed) jaxpr, sub-jaxprs included."""
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            found.append(int(eqn.params["length"]))
        for value in eqn.params.values():
            for sub in (value if isinstance(value, (tuple, list)) else (value,)):
                if hasattr(sub, "eqns") or hasattr(getattr(sub, "jaxpr", None), "eqns"):
                    found.extend(_scan_lengths(sub))
    return found


@pytest.mark.parametrize("name", sorted(MODELS))
def test_the_time_stepping_is_recorded_not_run_while_tracing(name):
    """With no traced input, the jaxpr holds the record-long scan, for every model.

    Before the fix a whitelisted model (a wire port) evaluated the whole
    solve inside the trace-time region: JAX 0.10.2 returned its result as a
    constant, with no scan in the program, and a record that agreed with
    the plain call to 0 ULP because it WAS the plain call. So the value
    tests above cannot see this; a scan of the record's length in the jaxpr
    is what "the time stepping is recorded" means.
    """
    sim, graded, observable, design, n_steps = _model(name)
    jaxpr = jax.make_jaxpr(
        lambda: _run(sim, graded, observable, design, n_steps, None))()
    assert n_steps in _scan_lengths(jaxpr), _scan_lengths(jaxpr)





@pytest.fixture
def fallback_solve(monkeypatch):
    """The open board through the fallback, without JAX's compile-time switch."""
    from rfx.core import jax_utils

    monkeypatch.setattr(jax_utils, "compile_time_switch", lambda: None)
    import rfx.stepping.scan as scan
    monkeypatch.setattr(scan, "compile_time_switch", lambda: None)
    sim, graded, observable, design, n_steps = _model("lumped port, cpml/uniform")

    def solve():
        return _run(sim, graded, observable, design, n_steps, None)

    return n_steps, solve


def test_the_fallback_records_the_time_stepping_over_opaque_operands(
        fallback_solve, record_property):
    """The fallback records the solve's scan and preserves the summed quantity."""
    n_steps, solve = fallback_solve
    assert n_steps in _scan_lengths(jax.make_jaxpr(solve)())
    _, summed = solve()
    _, summed_j = jax.jit(solve)()
    error = _rel_at_peak(summed, summed_j)
    record_property("fallback_summed_relative_error", error)
    assert error <= MAX_REL_SUMMED, error


@pytest.mark.xfail(
    jax.default_backend() == "cpu"
    and platform.machine().lower() in ("arm64", "aarch64"),
    strict=True,
    raises=AssertionError,
    reason="#1543 with the slab-local absorber the forced fallback reads 34 ULP "
           "plain-vs-jit on arm64 CPU (0 with the switch on); model is literals "
           "in one program and run-time values in the other",
)
def test_the_fallback_probe_record_equals_the_plain_call(fallback_solve):
    """Per-step agreement remains subject to the CPU fallback's known drift.
    An earlier measurement was 34 ULP on macOS arm64, within the bar on x86-64 Linux and 0 ULP on
    GPU.
    """
    _, solve = fallback_solve
    ts, _ = solve()
    ts_j, _ = jax.jit(solve)()
    assert _ulp_at_peak(ts, ts_j) <= MAX_ULP_AT_PEAK, _ulp_at_peak(ts, ts_j)


def _toy_region_scan(xs):
    """A scan with a closed-over array, run through ``recorded_scan`` inside
    the region, as a forward entry does under an outer trace."""
    from rfx.core.jax_utils import declaration_setup
    from rfx.stepping.scan import recorded_scan

    weights = jnp.linspace(0.5, 1.5, 7, dtype=jnp.float32)

    def body(c, x):
        return c * weights + x, jnp.sum(c)

    def solve():
        with declaration_setup():
            return recorded_scan(body, jnp.zeros(7, jnp.float32), xs)
    return body, solve


def test_recorded_scan_in_the_region_of_zero_length():
    """A zero-length record (nothing to step) still returns the plain scan's
    empty outputs and the carry unchanged."""
    body, solve = _toy_region_scan(jnp.ones((0, 7), jnp.float32))
    carry, ys = jax.jit(solve)()
    assert ys.shape == (0,) and np.all(np.asarray(carry) == 0.0)


def _record_scan_carry(jaxpr, length, made=()):
    """Shape and maker (the primitive that formed it) of each carry operand of the scan of ``length``.

    An operand that comes into a nested call keeps the maker it had outside: from JAX 0.12.2 the loop is such a call.
    """
    from rfx.api._ad_carry import scan_carry_invars
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    makers = dict(zip(jaxpr.invars, made))
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan" and eqn.params["length"] == length:
            return [(tuple(var.aval.shape), makers.get(var)) for var in scan_carry_invars(eqn)]
        for value in eqn.params.values():
            for sub in (value if isinstance(value, (tuple, list)) else (value,)):
                if hasattr(sub, "eqns") or hasattr(getattr(sub, "jaxpr", None), "eqns"):
                    found = _record_scan_carry(sub, length, [makers.get(var) for var in eqn.invars])
                    if found is not None:
                        return found
        makers.update((var, eqn.primitive.name) for var in eqn.outvars)
    return None


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="the fields are filled in the program on a CPU only")
@pytest.mark.parametrize("name", ["lumped port, cpml/uniform", "lumped port, cpml/graded"])
def test_zero_starting_fields_are_filled_inside_the_program(name):
    """A jitted ``forward()`` does not carry its six starting fields into the program as whole arrays."""
    sim, graded, observable, design, n_steps = _model(name)
    jaxpr = jax.make_jaxpr(lambda: _run(sim, graded, observable, design, n_steps, None))()
    whole = tuple(_grid(sim, graded).shape)
    fields = [maker for shape, maker in _record_scan_carry(jaxpr, n_steps) if shape == whole]
    assert len(fields) >= 6 and set(fields) == {"broadcast_in_dim"}, fields


def test_a_64_bit_start_under_32_bit_jax_is_refused_not_shortened():
    """Filling a constant start must not hide the scan's own refusal of a carry whose type changes."""
    from rfx.core.jax_utils import declaration_setup
    from rfx.stepping.scan import recorded_scan

    with jax.enable_x64():
        start = jnp.zeros(7, jnp.float64)

    def solve():
        with declaration_setup():
            return recorded_scan(lambda c, x: (c + x, None), start, jnp.ones((3, 7), jnp.float32))
    with jax.enable_x64(False), pytest.raises(TypeError, match="carry"):
        jax.jit(solve)()
