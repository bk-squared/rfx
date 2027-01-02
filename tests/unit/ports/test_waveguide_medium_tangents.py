"""The source table's slope by the fill of its lead against tables built for the changed fill."""

import numpy as np
import pytest

from rfx.model.waveguide_medium import _table_slopes
from rfx.model.waveguide_modes import PortMedium, _incident_table_build, port_light_speed

DT, DX, FC = 5e-12, .003, 4e9
FILL = PortMedium(2., 1.2)
ROWS = {"TE": ((0,), (2, 3)), "TM": ((0, 3), (2,))}


@pytest.mark.parametrize("profile", ["discrete", "analytic"])
@pytest.mark.parametrize("mode,f0", [("TE", 9e9), ("TM", 9e9), ("TE", 5e9)])
def test_source_table(mode, f0, profile):
    """Permittivity and permeability, also for a source whose spectrum covers cutoff."""
    pulse = dict(dt=DT, dx=DX, t0=1.25e-9, tau=np.sqrt(2.) / 4e9, f0=f0, mode_type=mode)

    def table(change):
        fill = PortMedium(*(np.array(FILL) * (1 + change)))
        cutoff = FC * port_light_speed(fill) / port_light_speed(FILL)
        return _incident_table_build(length=1 << 20, f_c=cutoff, medium=fill, waveform="modulated_gaussian",
                                     mode_profile=profile, **pulse)[1][:4000]

    slopes = _table_slopes(tol=None, count=4000, f_c=FC, medium=FILL, mesh=profile == "discrete", **pulse)
    for rows, direction in zip(ROWS[mode], np.eye(2)):
        h = 1e-5
        difference = (table(h * direction) - table(-h * direction)) / (2 * h)
        np.testing.assert_allclose(slopes[list(rows)].sum(axis=0), difference, rtol=0,
                                   atol=5e-3 * np.max(np.abs(difference)))
