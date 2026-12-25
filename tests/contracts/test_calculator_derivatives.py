"""Every number an S-parameter calculator returns has the derivative of its value, or is listed.

The comparison is the one of test_reader_derivatives. A row marked with an issue is a known wrong
derivative; the mark is strict, so the repair of the issue removes it.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.sources.coaxial_port import coaxial_line_reflection_from_plane_voltages
from tests.contracts import test_reader_derivatives as readers

MM = 1e-3
VALUE_ONLY = {
    "settling_db": "a report on the record length",
    "settling_witness": "a report on the record length",
    "s21_phase_residual": "a report on the mesh of an empty guide",
    "fit_span_phase": "a report on the probe ladder",
    "fit_amplification": "a report on the probe ladder",
    "cond_a": "a report on the drive matrix",
    "sigma_max_excess": "a report on the passivity of S",
}


def wrong(solve_at, point, **options):
    with jax.enable_x64():
        return readers.wrong_readers(
            solve_at, point, one_sided=False,
            read=lambda result: readers.read(result, VALUE_ONLY), **options)


def guide(t, normalize, *, whole=False):
    """An insert of permittivity 1 + t in an empty guide, or the whole guide filled with it."""
    sim = Simulation(domain=(40 * MM, 20 * MM, 8 * MM), dx=MM, freq_max=12e9, cpml_layers=6,
                     boundary=dict(x="cpml", y="pec", z="pec"), precision="float64")
    for x, direction in ((8 * MM, "+x"), (32 * MM, "-x")):
        sim.add_waveguide_port(x, direction=direction, f0=10.5e9, bandwidth=.4, name=direction,
                               freqs=np.asarray([9e9, 11e9]), ref_offset=3, probe_offset=3)
    fill = jnp.zeros(sim._build_grid().shape)
    fill = fill.at[:].set(1.) if whole else fill.at[6 + 16:6 + 24].set(1.)
    return sim.compute_waveguide_s_matrix(n_steps=700, eps_override=1. + t * fill,
                                          normalize=normalize, skip_preflight=True)


@pytest.mark.parametrize("normalize,t,whole", [
    (False, .3, False), (False, 0., False), ("flux", .3, False),
    pytest.param("flux", 0., False,
                 marks=pytest.mark.xfail(strict=True, reason="bk-squared/rfx#3747")),
    pytest.param(False, 0., True,
                 marks=pytest.mark.xfail(strict=True, reason="bk-squared/rfx#3243")),
], ids=["raw-insert", "raw-empty", "flux-insert", "flux-empty", "raw-filled-guide"])
def test_waveguide(normalize, t, whole):
    def entries(result):
        found = readers.read(result, VALUE_ONLY)
        s = found.pop("s_params")
        return {**found, **{f"S{i + 1}{j + 1}": s[i, j] for i in range(2) for j in range(2)}}

    with jax.enable_x64():
        bad, moving = readers.wrong_readers(
            lambda v: guide(v, normalize, whole=whole), t, one_sided=False, read=entries, h=1e-5)
    assert {"S11", "S21"} <= moving
    assert not bad


def test_waveguide_two_run_normalization_is_refused_by_name():
    with jax.enable_x64(), pytest.raises(NotImplementedError, match="normalize='flux'"):
        jax.jvp(lambda t: guide(t, True).s_params, (.3,), (1.,))


@pytest.mark.parametrize("half_wavelengths", [
    2.3, pytest.param(3., marks=pytest.mark.xfail(strict=True, reason="bk-squared/rfx#3759")),
], ids=["ordinary", "orthogonal-probes"])
def test_coaxial_wave_fit(half_wavelengths):
    """Exact voltages of a slightly lossy 50 ohm line that ends in 75 ohm, permittivity e."""
    z = 2 * MM * np.arange(1, 13)
    beta = half_wavelengths * np.pi / (12 * 2 * MM)

    def power(e):
        gamma = (.5 + 1j * beta) * jnp.sqrt(e)
        load = (75. * jnp.sqrt(e) - 50.) / (75. * jnp.sqrt(e) + 50.)
        voltage = jnp.exp(gamma * z) + load * jnp.exp(-gamma * z)
        return jnp.abs(coaxial_line_reflection_from_plane_voltages(
            z, voltage, reference_plane_m=0., lossy=True).reflection) ** 2

    with jax.enable_x64():
        value, slope = jax.jvp(power, (1.,), (1.,))
    assert abs(value - .04) <= 1e-10
    assert abs(slope - .096) <= 1e-4 * .096


def microstrip(eps_r):
    """A block of permittivity eps_r on a line; the substrate and the air are fixed."""
    sim = Simulation(domain=(20 * MM, 6 * MM, 3 * MM), dx=.25 * MM, freq_max=20e9, cpml_layers=6,
                     snap="declared", precision="float64",
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("substrate", eps_r=3.5)
    sim.add(Box((0., 0., 0.), (20 * MM, 6 * MM, .5 * MM)), material="substrate")
    sim.add_thin_conductor(Box((0., 2.5 * MM, .5 * MM), (20 * MM, 3.5 * MM, .5 * MM)),
                           sigma_bulk=5.8e7, thickness=35e-6)
    for x, direction in ((3 * MM, "+x"), (17 * MM, "-x")):
        sim.add_msl_port(position=(x, 3 * MM, 0.), width=MM, height=.5 * MM,
                         direction=direction, impedance=50.)
    eps = jnp.ones(sim._build_grid().shape).at[:, :, :2].set(3.5)
    eps = eps.at[6 + 36:6 + 44, 6 + 8:6 + 16, 2:4].set(eps_r)
    return sim.compute_msl_s_matrix(eps_override=eps, n_steps=500, freqs=np.asarray([6e9, 9e9]),
                                    enforce_passivity=False)


@pytest.mark.parametrize("eps_r", [2., 1.], ids=["block", "air"])
def test_microstrip(eps_r):
    bad, moving = wrong(microstrip, eps_r, h=5e-3, single=("Z0", "beta"))
    assert "S" in moving
    assert not bad
