"""The far-field phase array is bounded across directions and frequency bins.

Each summed component must agree with the single pass within 1e-4 of its
own peak. Only the FDTD fixture uses the larger peak for its cross-polar null.
"""
from __future__ import annotations

import jax
import numpy as np
import pytest

from rfx import Box, Simulation, compute_far_field_jax
from rfx.sources import GaussianPulse


def _assert_fields_match(whole, chunked, *, cross_polar_null=False):
    for name in ("E_theta", "E_phi"):
        reference = np.asarray(getattr(whole, name))
        actual = np.asarray(getattr(chunked, name))
        assert actual.shape == reference.shape
        assert actual.dtype == reference.dtype
        peak = np.max(np.abs(reference))
        if cross_polar_null and name == "E_phi":
            peak = max(peak, np.max(np.abs(whole.E_theta)))
        assert peak > 0
        relative_error = np.max(np.abs(actual - reference)) / peak
        assert relative_error <= 1e-4, (name, reference.dtype, relative_error)


def _scanned_operands(scan):
    """The operands a ``scan`` equation walks along: jax 0.10 counts those before them, jax 0.11 gives their tree."""
    if "ft_in" in scan.params:
        consts, carry, _ = scan.params["ft_in"].unpack()
        return scan.invars[len(consts) + len(carry):]
    return scan.invars[scan.params["num_consts"] + scan.params["num_carry"]:]


def _equations(program, primitive):
    if hasattr(program, "eqns"):
        for equation in program.eqns:
            if equation.primitive.name == primitive:
                yield equation
            yield from _equations(equation.params, primitive)
    elif isinstance(program, dict):
        for value in program.values():
            yield from _equations(value, primitive)
    elif isinstance(program, (tuple, list)):
        for value in program:
            yield from _equations(value, primitive)


def _run():
    sim = Simulation(freq_max=20e9, domain=(6e-3, 6e-3, 6e-3), dx=300e-6,
                     boundary="cpml", cpml_layers=6)
    sim.add(Box((2.7e-3, 2.7e-3, 2.7e-3), (3.3e-3, 3.3e-3, 3.3e-3)),
            material="pec")
    sim.add_source(position=(3e-3, 3e-3, 2.4e-3), component="ez",
                   amplitude_kind="current",
                   waveform=GaussianPulse(f0=12e9, bandwidth=0.8))
    sim.add_ntff_box((1.5e-3, 1.5e-3, 1.5e-3), (4.5e-3, 4.5e-3, 4.5e-3),
                     freqs=[10e9, 12e9, 14e9])
    return sim.run(n_steps=300)


def test_chunked_matches_single_shot_to_rounding():
    """A budget that forces several passes gives the unsplit answer to
    rounding at the field peak; theta is passed through, so it stays bitwise."""
    res = _run()
    th = np.radians(np.linspace(0.0, 180.0, 37))
    ph = np.radians(np.linspace(0.0, 350.0, 12))

    whole = compute_far_field_jax(res.ntff_data, res.ntff_box, res.grid,
                                  th, ph, max_phase_bytes=float("inf"))
    SPLIT_PHASE_BUDGET_BYTES = 1e4
    cells = max(f.shape[1] * f.shape[2] for f in res.ntff_data[:6])
    assert len(th) * len(ph) * len(res.ntff_box.freqs) * cells * 16 > SPLIT_PHASE_BUDGET_BYTES
    chunked = compute_far_field_jax(res.ntff_data, res.ntff_box, res.grid,
                                    th, ph, max_phase_bytes=SPLIT_PHASE_BUDGET_BYTES)

    _assert_fields_match(whole, chunked, cross_polar_null=True)
    np.testing.assert_array_equal(chunked.theta, th)
    np.testing.assert_array_equal(chunked.phi, ph)


def test_default_budget_leaves_small_problems_single_shot():
    """The bound must not chunk problems that fit — chunking is for the case
    that would otherwise die, not a change of default behaviour."""
    res = _run()
    th = np.radians(np.linspace(0.0, 180.0, 19))
    ph = np.radians(np.linspace(0.0, 350.0, 8))
    a = compute_far_field_jax(res.ntff_data, res.ntff_box, res.grid, th, ph)
    b = compute_far_field_jax(res.ntff_data, res.ntff_box, res.grid, th, ph,
                              max_phase_bytes=float("inf"))
    assert np.array_equal(np.asarray(a.E_theta), np.asarray(b.E_theta))


def test_default_budget_chunks_a_large_problem():
    """The sizing DECISION must work, not just the split.

    Two tests have now been written for this and neither caught the real
    bug: the first forced a tiny max_phase_bytes (exercising the split,
    never the decision), the second compared chunked against unchunked
    output — which is equal whether or not a split happened. The actual
    defect was that the sizing scanned for NTFFData attributes starting
    with "J", a name no field has, so n_cells was always 0 and the
    DEFAULT path never chunked; a board pattern run then died on the
    214 GB allocation this function exists to prevent, after an 8.5-hour
    solve.

    Observe the realized scan length and direction chunk width in the traced
    program: a mapped split no longer re-enters the public function. The
    split result then matches the unsplit one to rounding at the field peak.
    """
    res = _run()
    th = np.radians(np.linspace(0.0, 180.0, 61))
    ph = np.radians(np.linspace(0.0, 350.0, 24))

    import rfx.measurement.farfield as _ff
    real = _ff.compute_far_field_jax

    n_cells = max(int(getattr(res.ntff_data, f).shape[1])
                  * int(getattr(res.ntff_data, f).shape[2])
                  for f in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi"))
    n_freqs = int(np.asarray(res.ntff_box.freqs).shape[0])
    per_direction = n_freqs * n_cells * 16
    expected_width = 5 * len(ph) - 1
    budget = per_direction * expected_width
    expected_length = -(-(len(th) * len(ph)) // expected_width)
    traced = jax.make_jaxpr(
        lambda theta: real(res.ntff_data, res.ntff_box, res.grid, theta, ph,
                           max_phase_bytes=budget)
    )(th)

    def direction_chunk_maps(program):
        """The scans whose scanned operand is built from theta.

        The faces are also a scan (inside each chunk, or alone when the
        budget does not split); its scanned operands are the face records,
        not theta. The direction-chunk map is the scan whose scanned
        operand descends from the traced theta input.
        """
        top = program.jaxpr
        theta_var = top.invars[0]
        producer = {}
        for equation in top.eqns:
            for out in equation.outvars:
                producer[out] = equation

        def from_theta(var, seen):
            if var is theta_var:
                return True
            equation = producer.get(var)
            if equation is None or id(equation) in seen:
                return False
            seen.add(id(equation))
            return any(from_theta(v, seen) for v in equation.invars
                       if not hasattr(v, "val"))

        found = []
        for scan in _equations(program, "scan"):
            if any(from_theta(v, set()) for v in _scanned_operands(scan)
                   if not hasattr(v, "val")):
                found.append(scan)
        return found

    scans = direction_chunk_maps(traced)
    assert len(scans) == 1, "expected one direction-chunk map"
    scan = scans[0]
    assert scan.params["length"] == expected_length, (
        f"realized {scan.params['length']} chunks; expected {expected_length}")
    direction_operand = _scanned_operands(scan)[0]
    chunk_shape = direction_operand.aval.shape[1:]
    assert chunk_shape == (expected_width, 3), (
        f"realized direction chunk shape {chunk_shape}; expected {(expected_width, 3)}")

    unsplit = jax.make_jaxpr(
        lambda theta: real(res.ntff_data, res.ntff_box, res.grid, theta, ph,
                           max_phase_bytes=float("inf"))
    )(th)
    default = jax.make_jaxpr(
        lambda theta: real(res.ntff_data, res.ntff_box, res.grid, theta, ph)
    )(th)
    assert direction_chunk_maps(default) == []
    assert direction_chunk_maps(unsplit) == [], (
        "an unsplit budget entered a direction-chunk map")
    large = jax.make_jaxpr(
        lambda t, p: real(res.ntff_data, res.ntff_box, res.grid, t, p)
    )(jax.ShapeDtypeStruct((1,), np.float32),
      jax.ShapeDtypeStruct((4_000_000_000 // per_direction + 1,), np.float32))
    assert [eq.params["length"] for eq in direction_chunk_maps(large)] == [2]
    chunked = real(res.ntff_data, res.ntff_box, res.grid, th, ph,
                   max_phase_bytes=budget)

    whole = real(res.ntff_data, res.ntff_box, res.grid, th, ph,
                 max_phase_bytes=float("inf"))
    _assert_fields_match(whole, chunked, cross_polar_null=True)


def test_chunking_block_is_code_not_docstring():
    """The sizing block must be executable, not swallowed by a string literal.

    A docstring edit once moved the whole chunking block inside a second
    triple-quoted string. It parsed, every existing test still passed (they
    forced a tiny budget or compared chunked-vs-unchunked output, both of
    which are satisfied when nothing chunks), and a board pattern run died on
    the same 214 GB allocation the block exists to prevent — after an 8.5-hour
    solve. This pins the shape directly: the sizing symbols belong to the code
    object, not to __doc__.
    """
    import rfx.measurement.farfield as _ff

    doc = _ff.compute_far_field_jax.__doc__ or ""
    assert "max_phase_bytes" in doc, "the budget parameter must stay documented"
    for leaked in ("n_th_total", "jnp.concatenate", "for _name in"):
        assert leaked not in doc, (
            f"{leaked!r} appears in the docstring — the chunking block was "
            "captured by a string literal and is dead code"
        )

    names = _ff.compute_far_field_jax.__code__.co_names
    consts = _ff.compute_far_field_jax.__code__.co_consts
    assert "isfinite" in names, "the budget guard is not in the compiled body"
    flat = [x for c in consts for x in (c if isinstance(c, tuple) else (c,))]
    assert "x_lo" in flat, (
        "the face-name scan is not in the compiled body — sizing cannot run"
    )


def _synthetic_ntff(seed=7271, dtype=np.float32):
    """Random complex faces on a 4 x 5 x 6-cell box, no FDTD.

    Random tangential E and H on every face drive both polarizations, so
    E_phi is not a cross-polar null as it is in ``_run()``'s fixture.
    """
    import jax.numpy as jnp
    from rfx.farfield import NTFFBox, NTFFData
    from rfx.grid import Grid

    rng = np.random.default_rng(seed)
    nx, ny, nz = 4, 5, 6
    spans = {"x": (ny, nz), "y": (nx, nz), "z": (nx, ny)}
    faces = []
    for axis in "xxyyzz":
        shape = (3, *spans[axis], 4)
        faces.append(jnp.asarray((rng.normal(size=shape)
                                  + 1j * rng.normal(size=shape))
                                 .astype(np.result_type(dtype, np.complex64))))
    grid = Grid(freq_max=40e9,
                domain=tuple((n + 2) * 0.0005 for n in (nx, ny, nz)),
                dx=0.0005, cpml_layers=0)
    box = NTFFBox(1, nx + 1, 1, ny + 1, 1, nz + 1,
                  jnp.asarray([20e9, 30e9, 40e9], dtype=dtype))
    return NTFFData(*faces), box, grid


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_split_matches_unsplit_with_both_polarizations_present(dtype):
    """Exercise a split inside a row and a partial final bin batch."""
    with jax.enable_x64(dtype == np.float64):
        data, box, grid = _synthetic_ntff(dtype=dtype)
        th = np.radians(np.linspace(0.0, 180.0, 13))
        ph = np.radians(np.linspace(0.0, 350.0, 18))
        n_cells = max(face.shape[1] * face.shape[2] for face in data[:6])

        def fields(records, budget):
            return compute_far_field_jax(records, box, grid, th, ph, max_phase_bytes=budget)

        whole = fields(data, float("inf"))
        assert whole.E_theta.real.dtype == dtype
        assert np.max(np.abs(whole.E_phi)) >= 0.1 * np.max(np.abs(whole.E_theta))
        for capacity in (17 * len(box.freqs), 2, 1):
            budget = capacity * n_cells * 16
            _assert_fields_match(whole, fields(data, budget))

        for angles in ((th, ph), (th[:1], ph[:1])):
            traced = jax.make_jaxpr(lambda d: compute_far_field_jax(
                d, box, grid, *angles, max_phase_bytes=2 * n_cells * 16,
            ))(data)
            shapes = [eq.outvars[0].aval.shape for eq in _equations(traced, "exp")]
            assert shapes == [(2, 1, n_cells)]


def test_none_face_is_refused():
    """A face given as None is refused: dropping it would transform an
    open surface and return a far field missing that face's radiation."""

    data, box, grid = _synthetic_ntff()
    th = np.radians(np.linspace(0.0, 180.0, 5))
    ph = np.radians(np.linspace(0.0, 270.0, 4))
    with pytest.raises(ValueError, match="z_hi"):
        compute_far_field_jax(data._replace(z_hi=None), box, grid, th, ph)


@pytest.mark.parametrize("budget", [float("inf"), 1e3])
def test_face_short_of_the_box_bins_is_refused(budget):
    """A face with fewer frequency records than the box declares is refused
    on the single pass and on the bin-batched pass alike, never read from a
    clamped neighbouring bin."""
    data, box, grid = _synthetic_ntff()
    short = data._replace(x_hi=data.x_hi[:-1])
    th = np.radians(np.linspace(0.0, 180.0, 5))
    ph = np.radians(np.linspace(0.0, 350.0, 6))
    with pytest.raises(ValueError, match="frequency records"):
        compute_far_field_jax(short, box, grid, th, ph, max_phase_bytes=budget)


@pytest.mark.parametrize("budget", [float("inf"), 1e3])
def test_face_without_cells_needs_no_records(budget):
    """A face with no cells is skipped by the transform, whatever its record count."""
    data, box, grid = _synthetic_ntff()
    th = np.radians(np.linspace(0.0, 180.0, 5))
    ph = np.radians(np.linspace(0.0, 350.0, 6))
    empty = np.zeros((len(box.freqs), 0, *np.shape(data.x_hi)[2:]), np.complex64)
    fields = [compute_far_field_jax(data._replace(x_hi=face), box, grid, th, ph,
                                    max_phase_bytes=budget)
              for face in (empty, empty[:0])]
    for name in ("E_theta", "E_phi"):
        np.testing.assert_array_equal(getattr(fields[1], name), getattr(fields[0], name))
