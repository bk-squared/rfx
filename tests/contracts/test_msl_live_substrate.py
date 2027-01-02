"""A microstrip port follows a traced substrate permittivity, or refuses it by name."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx._traced_refusal import TracedStructureRefusal

MM, X, H = 1e-3, 2.2, 1e-3
FREQS = np.array([6e9, 9e9, 12e9])
WIDTHS = np.full(32, MM)
WIDTHS[24:28] = np.array([.8, 1.2, .8, 1.2]) * MM
COUNTS = dict(n_probe_offset=6, n_probe_spacing=3)


def _model(eps, *, graded=False, mode="uniform", counts=COUNTS, reference=None, precision="float64"):
    sim = rfx.Simulation(
        domain=(32 * MM, 16 * MM, 8 * MM), dx=MM, freq_max=16e9, boundary="pec", cpml_layers=0,
        precision=precision, snap="declared", **({"dx_profile": WIDTHS} if graded else {}))
    sim.add_material("line", eps_r=eps, sigma=.5)
    sim.add_material("cover", eps_r=1., sigma=.5)
    sim.add(rfx.Box((0, 0, 0), (32 * MM, 16 * MM, 3 * MM)), material="line")
    sim.add(rfx.Box((0, 0, 3 * MM), (32 * MM, 16 * MM, 8 * MM)), material="cover")
    sim.add(rfx.Box((6 * MM, 6 * MM, 3 * MM), (28 * MM, 10 * MM, 3 * MM)), material="pec")
    sim.add_msl_port((6 * MM, 8 * MM, 0.), width=4 * MM, height=3 * MM, direction="+x",
                     impedance=50., n_probes=3, mode=mode, name="launch", eps_r_sub=reference, **counts)
    sim.add_probe((12 * MM, 8 * MM, MM), "ez")
    return sim


def _s11(eps, **kwargs):
    return _model(eps, **kwargs).compute_msl_s_matrix(freqs=FREQS, n_steps=256).S[0, 0]


@pytest.mark.parametrize("graded", [False, True])
def test_reflection_and_slope_follow_the_live_substrate(graded):
    with jax.enable_x64():
        def read(eps):
            return _s11(eps, graded=graded)

        plain = np.asarray(read(X))
        difference = np.asarray(read(X + H) - read(X - H)) / (2 * H)
        value, slope = jax.jvp(read, (X,), (1.,))
        batched = jax.vmap(read)(jnp.array([X, X + H]))
        reverse = jax.grad(lambda eps: jnp.real(read(eps)[1]))(X)
        peak, largest = np.abs(plain).max(), np.abs(difference).max()
        assert largest > 0
        np.testing.assert_allclose(value, plain, atol=1e-4 * peak, rtol=0)
        np.testing.assert_allclose(batched, [plain, read(X + H)], atol=1e-4 * peak, rtol=0)
        np.testing.assert_allclose(slope, difference, atol=.01 * largest, rtol=0)
        np.testing.assert_allclose(reverse, difference[1].real, atol=.01 * largest, rtol=0)


def test_a_compiled_call_reads_the_mode_of_the_line_it_is_given():
    readers = []

    def read(eps):
        result = _model(eps, reference=X).compute_msl_s_matrix(freqs=FREQS, n_steps=256)
        readers.append(result.wave_reader)
        return result.S[0, 0]

    with jax.enable_x64():
        compiled = jax.jit(read)
        for eps in (X, 1.2 * X):
            plain = np.asarray(read(eps))
            np.testing.assert_allclose(compiled(eps), plain, atol=1e-4 * np.abs(plain).max(), rtol=0)
        assert set(readers) == {"mode_overlap"}


def test_a_launch_or_a_count_that_needs_a_plain_number_is_refused_by_name():
    with jax.enable_x64():
        with pytest.raises(TracedStructureRefusal, match="'launch': mode='laplace'.*eps_r_sub="):
            jax.jvp(lambda e: _s11(e, mode="laplace"), (X,), (1.,))
        with pytest.raises(TracedStructureRefusal, match="'launch': automatic probe counts.*'line'"):
            jax.jvp(lambda e: _s11(e, counts={}), (X,), (1.,))
        with pytest.raises(TracedStructureRefusal, match="traced material.*under jax.jit"):
            jax.jit(_s11)(X)


def test_mirror_walls_infer_the_same_substrate_and_slope():
    from rfx.boundaries.spec import Boundary, BoundarySpec

    def read(eps, upper, reference=None):
        y = .008 if upper else 0.
        wall = Boundary(lo="pec", hi="pmc") if upper else Boundary(lo="pmc", hi="pec")
        sim = rfx.Simulation(domain=(.040, .008, .008), dx=MM, freq_max=16e9, precision="float64",
                             boundary=BoundarySpec(x="pec", y=wall, z="pec"), snap="declared")
        sim.add_material("board", eps_r=eps, sigma=.5)
        sim.add(rfx.Box((0., 0., 0.), (.040, .008, .003)), material="board")
        sim.add(rfx.Box((.006, max(0., y - .002), .003), (.036, min(.008, y + .002), .003)), material="pec")
        sim.add_msl_port((.006, y, 0.), width=.004, height=.003, direction="+x", impedance=50.,
                         n_probes=3, mode="uniform", eps_r_sub=reference, **COUNTS)
        return sim.compute_msl_s_matrix(freqs=FREQS, n_steps=160).S[0, 0]

    with jax.enable_x64():
        explicit = read(X, True, X)
        for upper in (False, True):
            np.testing.assert_allclose(read(X, upper), explicit, rtol=0, atol=1e-4 * np.abs(explicit).max())
        lower, upper = [jax.jvp(lambda e: read(e, side), (X,), (1.,)) for side in (False, True)]
        for a, b in zip(lower, upper):
            assert np.abs(a).max() > 0.
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-4 * np.abs(a).max())


def test_each_substrate_has_its_own_beta_fit_and_impedance():
    def fit(eps):
        result = _model(eps).compute_msl_s_matrix(freqs=FREQS, n_steps=160)
        return result.beta, result.Z0

    with jax.enable_x64():
        values = (X, 12.)
        batch = jax.vmap(fit)(jnp.array(values))
        for i, value in enumerate(values):
            for actual, expected in zip(batch, fit(value)):
                np.testing.assert_allclose(actual[i], expected, rtol=0, atol=1e-4 * np.abs(expected).max())


def test_live_material_honours_forward_checkpoints():
    def read(eps, **options):
        return _model(eps).compute_msl_s_matrix(freqs=FREQS, n_steps=50, **options).S[0, 0]

    with jax.enable_x64():
        with pytest.raises(ValueError, match="checkpoint_every and checkpoint_segments"):
            jax.jvp(lambda e: read(e, checkpoint_every=(12, 3), checkpoint_segments=7), (X,), (1.,))
        with pytest.raises(ValueError, match="checkpoint_segments=7 does not divide"):
            jax.jvp(lambda e: read(e, checkpoint_segments=7), (X,), (1.,))
        sim = _model(X)
        with pytest.raises(NotImplementedError, match="report_every"):
            sim.compute_msl_s_matrix(freqs=FREQS, n_steps=50, report_every=10,
                                     eps_override=jnp.full(sim.freeze_mesh().shape, X))
        plain = jax.jvp(read, (X,), (1.,))
        nested = jax.jvp(lambda e: read(e, checkpoint_every=(12, 3)), (X,), (1.,))
        for actual, expected in zip(nested, plain):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4 * np.abs(expected).max())
