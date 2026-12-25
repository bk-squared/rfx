"""Under ``kottke_pec`` the waveguide S-matrix keeps the sheets and wires in the guide.

Every body here lies on mesh lines in air, so smoothing has nothing to average
and the S-matrix must be the one without smoothing. On these cells the coordinates of the post
round to either side of its nodes, which once left gaps in it.
"""

import numpy as np
import pytest

from rfx import PolylineWire, Simulation

DX, LENGTH, WIDTH, HEIGHT = 2.5e-3, 0.1, 0.03, 0.0125


def _guide(kind=None):
    sim = Simulation(freq_max=12e9, domain=(LENGTH, WIDTH, HEIGHT), dx=DX,
                     cpml_layers=8, boundary={"x": "cpml", "y": "pec", "z": "pec"})
    if kind == "pinned sheet":
        sim.add_pinned_sheet(normal_axis=0, plane_index=round(LENGTH / 2 / DX), i_range=(0, round(WIDTH / DX)),
                             j_range=(0, round(HEIGHT / DX)))
    elif kind == "post":
        sim.add(PolylineWire(((LENGTH / 2, WIDTH / 2, 0.0), (LENGTH / 2, WIDTH / 2, HEIGHT)), radius=0.0), material="pec")
    for x, direction, name in ((LENGTH / 4, "+x", "left"), (3 * LENGTH / 4, "-x", "right")):
        sim.add_waveguide_port(x, direction=direction, name=name, mode=(1, 0), f0=7.2e9,
                               freqs=np.array([6.5e9, 7.2e9, 8e9]))
    return sim


def _s(sim, smoothing, **options):
    return np.asarray(sim.compute_waveguide_s_matrix(
        n_steps=1200, subpixel_smoothing=smoothing, skip_preflight=True, **options).s_params)


@pytest.mark.parametrize("normalize", [False, "flux"])
@pytest.mark.parametrize("kind", ["pinned sheet", "post"])
def test_thin_metal_in_the_guide_is_kept(kind, normalize):
    plain = _s(_guide(kind), False, normalize=normalize)
    smoothed = _s(_guide(kind), "kottke_pec", normalize=normalize)
    empty = _s(_guide(), False, normalize=normalize)
    assert np.max(np.abs(plain - empty)) > 0.3
    np.testing.assert_allclose(smoothed, plain, rtol=0, atol=1e-4)
