"""Uniform rectangular PEC modes against the continuum dispersion relation."""

import sys

import numpy as np
import pytest

from rfx import solve_waveguide_modes


@pytest.mark.parametrize("mu", [1.0, 2.0])
def test_filled_guide_dispersion(mu):
    """Check both branches of beta and the zero for each scalar family."""
    a, b, c, eps = 0.04, 0.02, 299792458.0, 4.0
    vacuum = c / (2 * a)
    fc10 = vacuum / np.sqrt(eps * mu)
    ratios = np.linspace(0.5, 1.5, 101)
    freqs = np.concatenate((ratios * fc10, ratios * fc10 * np.sqrt(5)))
    previous = {}
    for height in (10, 20, 40):
        shape = (2 * height, height)
        modes = solve_waveguide_modes(
            a, b, b / height, freqs, n_modes=6, eps_cross=np.full(shape, eps),
            mu_cross=None if mu == 1 else np.full(shape, mu),
        )
        for family, n in (("TE", 0), ("TM", 1)):
            mode = next(item for item in modes if item.mode_type == family)
            assert mode.mode_indices == (1, n)
            assert mode.ez_profile.shape == shape
            kc2 = (np.pi / a)**2 + (n * np.pi / b)**2
            fc = c * np.sqrt(kc2 / (eps * mu)) / (2 * np.pi)
            f = np.split(freqs, 2)[n]
            beta = np.split(mode.beta, 2)[n]
            below = f < mode.f_cutoff
            assert np.all(beta[below].imag > 0) and np.all(beta[below].real == 0)
            assert np.all(beta[~below].real > 0) and np.all(beta[~below].imag == 0)
            zero = np.sqrt(np.interp(0, (beta**2).real, f**2))
            assert zero == pytest.approx(mode.f_cutoff, rel=1e-12)
            expected = eps * mu * (2 * np.pi * f / c)**2 - kc2
            errors = np.abs(beta**2 - expected) / kc2
            cutoff_error = abs(mode.f_cutoff / fc - 1)
            old_cutoff, old_errors = previous.get(family, (0.01, 0.02))
            assert cutoff_error < old_cutoff
            assert np.all(errors < old_errors)
            previous[family] = cutoff_error, errors
            print(f"dispersion {shape} {mu=} {family}1{n} "
                  f"fc/vac={mode.f_cutoff/vacuum:.10f} zero/vac={zero/vacuum:.10f} "
                  f"fc_error={cutoff_error:.9g} beta2_error={errors.min():.9g}..{errors.max():.9g}",
                  file=sys.stderr)
