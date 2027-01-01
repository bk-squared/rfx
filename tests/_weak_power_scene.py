"""An open box with a dielectric block between two flux planes, lit by an ordinary drive."""
import numpy as np
import jax.numpy as jnp

from rfx import GaussianPulse, Simulation, flux_spectrum

CELL = {5.8: 2.5e-3, 24: .5e-3, 28: .45e-3, 77: .15e-3}


def weak_powers(ghz, drive, precision="float32", graded=False):
    """The powers behind and before the block as a function of its permittivity, for a drive of 1 V or 1 V/m."""
    f0, d = ghz * 1e9, CELL[ghz]
    dz = np.full(18, d)
    dz[8:12] *= .8 if graded else 1
    sim = Simulation(freq_max=1.6 * f0, domain=(11 * d, 11 * d, float(dz.sum())), dx=d, boundary="cpml",
                     cpml_layers=6, precision=precision, **({"dz_profile": dz} if graded else {}))
    pulse = GaussianPulse(f0=f0, bandwidth=.7)
    if drive == "port":
        sim.add_port((5 * d, 5 * d, 4 * d), "ex", impedance=50., waveform=pulse)
    else:
        sim.add_source((5 * d, 5 * d, 4 * d), "ex", waveform=pulse, amplitude_kind="field")
    sim.add_probe((5 * d, 5 * d, 14 * d), "ex")
    for name, node in (("in", 6), ("out", 13)):
        sim.add_flux_monitor(axis="z", coordinate=float(dz[:node].sum()), freqs=np.array([f0]), name=name)
    shape = (sim._build_nonuniform_grid() if graded else sim._build_grid()).shape

    def powers(eps, **options):
        block = jnp.ones(shape, precision).at[8:16, 8:16, 14:18].set(eps)
        planes = sim.forward(eps_override=block, n_steps=260, skip_preflight=True, **options).flux_monitors
        return jnp.stack([flux_spectrum(planes[name])[0] for name in ("out", "in")])

    return powers
