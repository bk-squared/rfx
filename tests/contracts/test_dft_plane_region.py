"""The same crop must be valid for placement, plan and measurement."""
import jax
import numpy as np
import pytest

from rfx import Simulation
from rfx.measurement.plan import measurement_plan


def _scene(graded=False, region=(1, 99, 1, 5)):
    sim = Simulation(freq_max=20e9, domain=(.030, .020, .012), dx=.001,
                     dz_profile=np.array([.0009, .0011] * 6) if graded else None,
                     boundary="cpml", cpml_layers=4)
    sim.add_source((.011, .009, .0055), "ez", amplitude_kind="current")
    sim.add_probe((.021, .009, .0055), "ez")
    sim.add_dft_plane_probe(axis="x", coordinate=.013, component="ez", region=region, name="p")
    return sim


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("distributed", [False, True])
def test_run_names_the_out_of_bounds_plane_region(graded, distributed):
    devices = jax.devices("cpu")[:2] if distributed else None
    if distributed and len(devices) < 2:
        pytest.skip("needs two CPU devices")
    with pytest.raises(ValueError, match="DFT plane region .*outside transverse shape"):
        _scene(graded).run(n_steps=4, devices=devices, skip_preflight=True)


def test_placement_reports_the_bad_crop_without_looking_up_its_nodes():
    plane = next(p for p in _scene().realized_geometry().probes if p.label == "p")
    assert plane.index_box is None
    assert plane.error and "DFT plane region" in plane.error


def test_plan_does_not_wrap_a_crop_past_the_second_transverse_axis():
    with pytest.raises(ValueError, match="DFT plane region .*outside transverse shape"):
        measurement_plan(_scene(region=(1, 5, 1, 99)), n_steps=4)
