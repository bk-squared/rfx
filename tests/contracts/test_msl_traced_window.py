"""Remote graded cell widths move a load under a fixed microstrip launch."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx._traced_refusal import TracedStructureRefusal
from rfx.model import NominalProfile


_NOMINAL = np.full(32, 0.001)
_WINDOW = (24, 26)
_FREQS = np.array([6e9, 9e9, 12e9])
_STEPS = 1024


def _cells(q):
    """Shift the material interface in the fixed two-cell interval, in mm."""
    return jnp.asarray(_NOMINAL).at[24].add(q * 0.001).at[25].add(-q * 0.001)


def _line(cells, *, traced=True, window=_WINDOW, pin=True, mode="uniform", top=0.003):
    """Closed lossy box with the bottom PEC wall as ground."""
    declaration = {"x": NominalProfile(_NOMINAL, traced_cells=window)} if traced else None
    sim = rfx.Simulation(
        domain=(0.032, 0.016, 0.008), dx=0.001, freq_max=16e9,
        boundary="pec", cpml_layers=0, precision="float64", snap="declared",
        dx_profile=cells, nominal_profiles=declaration,
        **({"dt": 1.4e-12, "dt_min_cell": 0.0008} if pin else {}),
    )
    sim.add_material("line", eps_r=2.2, sigma=0.5)
    sim.add_material("load", eps_r=4.0, sigma=0.5)
    sim.add_material("cover", eps_r=1.0, sigma=0.5)
    sim.add(rfx.Box((0., 0., 0.), (0.032, 0.016, 0.003)), material="line")
    sim.add(rfx.Box((0.025, 0., 0.), (0.032, 0.016, 0.003)), material="load")
    sim.add(rfx.Box((0., 0., 0.003), (0.032, 0.016, 0.008)), material="cover")
    sim.add(rfx.Box((0.006, 0.006, 0.003), (0.028, 0.010, top)), material="pec")
    sim.add_msl_port(
        (0.006, 0.008, 0.), width=0.004, height=0.003, direction="+x",
        impedance=50., eps_r_sub=2.2, n_probe_offset=6, n_probe_spacing=3,
        n_probes=3, mode=mode, name="launch",
    )
    sim.add_probe((0.012, 0.008, 0.001), "ez")
    return sim


def _reflection(sim, n_steps):
    result = sim.compute_msl_s_matrix(freqs=_FREQS, n_steps=n_steps, checkpoint_every=32)
    np.testing.assert_allclose(result.reference_plane_offsets_m, [0.006], rtol=1e-6, atol=0.)
    return result.S[0, 0]


def _s11(cells, n_steps=_STEPS, **kwargs):
    return _reflection(_line(cells, **kwargs), n_steps)


def _check_peak(actual, reference, *, per_step=False):
    expected = np.asarray(reference)
    assert np.isfinite(expected).all()
    peak = np.max(np.abs(expected))
    assert peak > 0
    bar = 9 * np.spacing(np.float32(peak)) if per_step else 1.e-4 * peak
    np.testing.assert_allclose(actual, expected, atol=bar, rtol=0, equal_nan=False)


def test_cached_and_batched_msl_keep_plane_positions_and_read_live_cells():
    with jax.enable_x64():
        profiles = jnp.stack([_cells(0.), _cells(0.125)])
        compiled = jax.jit(_s11)
        batched = jax.vmap(_s11)(profiles)
        for cells, lane in zip(profiles, batched, strict=True):
            concrete = _s11(cells, traced=False)
            _check_peak(compiled(cells), concrete)
            _check_peak(lane, concrete)

        changed_sum = profiles[0].at[24].add(0.0001)
        with pytest.raises(jax.errors.JaxRuntimeError, match="total changed"):
            compiled(changed_sum).block_until_ready()

        misplaced = profiles[0].at[21].add(0.0001).at[22].add(-0.0001)
        with pytest.raises(jax.errors.JaxRuntimeError, match="outside declared traced_cells"):
            compiled(misplaced).block_until_ready()


def test_solid_strip_gives_the_plain_result_compiled_and_batched():
    with jax.enable_x64():
        cells = _cells(0.125)
        concrete = _s11(cells, traced=False, top=0.004)

        def read(widths):
            return _s11(widths, top=0.004)

        _check_peak(jax.jvp(read, (cells,), (jnp.zeros_like(cells),))[0], concrete)
        _check_peak(jax.jit(read)(cells), concrete)
        _check_peak(jax.vmap(read)(cells[None])[0], concrete)


@pytest.mark.parametrize("mode", ["uniform", "laplace"])
def test_remote_window_preserves_first_plane_field_record(mode):
    def trace(q):
        return _line(_cells(q), mode=mode).forward(n_steps=128).time_series[:, 0]

    with jax.enable_x64():
        for q in (0., 0.125):
            sim = _line(_cells(q), traced=False, mode=mode)
            concrete = sim.run(n_steps=128, compute_s_params=False).time_series[:, 0]
            value, slope = jax.jvp(trace, (q,), (1.,))
            _check_peak(value, concrete, per_step=True)
            assert np.all(np.isfinite(slope)) and np.any(np.asarray(slope) != 0)


def test_msl_interface_derivative_matches_differences_and_longer_record():
    def read(q):
        return _s11(_cells(q))

    with jax.enable_x64():
        q, h = 0.125, 0.001
        primal, tangent = jax.jvp(read, (q,), (1.,))
        reverse_primal, pullback = jax.vjp(read, q)
        units = jnp.eye(len(_FREQS), dtype=primal.dtype)
        real, imag = jnp.split(jax.vmap(pullback)(jnp.concatenate([units, -1j * units]))[0], 2)
        reverse = real + 1j * imag
        concrete = _s11(_cells(q), traced=False)
        _check_peak(primal, concrete)
        _check_peak(reverse_primal, concrete)
        upper = _s11(_cells(q + h), traced=False)
        lower = _s11(_cells(q - h), traced=False)
        difference = (upper - lower) / (2 * h)
        _, longer = jax.jvp(lambda x: _s11(_cells(x), n_steps=2 * _STEPS), (q,), (1.,))
        assert np.all(np.isfinite(difference)) and np.all(np.abs(difference) > 1e-9)
        for derivative in (tangent, reverse):
            np.testing.assert_allclose(derivative, difference, rtol=0.01, atol=0)
            np.testing.assert_allclose(derivative, longer, rtol=0.01, atol=0)


@pytest.mark.parametrize(("options", "reason"), [
    ({"window": (6, 8)}, "window|traced_cells"),
    ({"window": (9, 11)}, "window|traced_cells"),
    ({"window": (17, 19)}, "window|traced_cells"),
    ({"window": None}, "traced_cells|nominal_profiles"),
    ({"pin": False}, "dt="),
], ids=["feed", "line", "last-plane", "undeclared", "unpinned"])
def test_msl_refuses_unprotected_layout(options, reason):
    def read(cells):
        return _s11(cells, n_steps=32, **options)

    with jax.enable_x64(), pytest.raises(TracedStructureRefusal, match=reason):
        jax.jvp(read, (_cells(0.),), (jnp.zeros_like(_cells(0.)),))
