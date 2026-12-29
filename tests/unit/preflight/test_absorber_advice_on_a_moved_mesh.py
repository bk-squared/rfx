"""The absorber advice where the geometry check could not place the mesh lines (a design mesh off its nominal one)."""
import numpy as np

from rfx import Simulation
from rfx.preflight import realization


def test_the_absorber_advice_is_given_where_the_mesh_has_no_known_nodes(monkeypatch):
    def refused(context):
        context.error = "nominal_profiles['x'] differs from the realized cell widths used by the geometry check"

    monkeypatch.setattr(realization._CampaignStaticsContext, "_build", refused)
    sim = Simulation(freq_max=10e9, domain=(0.024, 0.024, 0.024), dx=1e-3, cpml_layers=4, dx_profile=np.full(24, 1e-3))
    sim.add_source((0.005, 0.012, 0.006), "ez", amplitude_kind="current")
    sim.add_dft_plane_probe(axis="x", coordinate=0.018, component="ez", freqs=np.array([1e9]))
    assert {"thin_absorber", "absorber_low_frequency"} <= {issue.code for issue in sim.preflight()}
