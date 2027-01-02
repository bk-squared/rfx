"""The realized public section agrees with an independent Maxwell pencil."""

import jax
import numpy as np

from rfx.measurement._msl_section_solve import host_reference
from tests.contracts._msl_section_independent import solve
from tests.unit.sparams._section_fixture import FREQUENCIES, referee_section


def test_product_section_matches_independent_operator():
    with jax.enable_x64():
        section = referee_section()
        values = np.stack((section.eps, section.sigma, section.mu, *section.ratios))
        product, _, diagnostics = host_reference(section, FREQUENCIES, values)
        independent = np.stack([solve(section, f, values[0])[0] for f in FREQUENCIES], axis=1)
        np.testing.assert_allclose(product[:2], independent, rtol=1e-6, atol=0)
        assert len(diagnostics[0]['overlaps']) == len(diagnostics[-1]['overlaps']) == 6
        assert all(max(record['overlaps']) > .99 for record in diagnostics)
        for frequency, result, expected in zip(FREQUENCIES, product.T, independent.T):
            print(f'{frequency:.12g} Hz product Z={result[0]} q={result[1]}; independent Z={expected[0]} q={expected[1]}')
