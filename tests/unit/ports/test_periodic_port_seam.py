"""A wire or lumped port's S11 in a cell periodic in x and y does not depend on where the
cell's seam falls: ``forward(port_s11_freqs=...)`` reads the same number with the
port's Ampere loop inside the cell and with it wrapped across the seam.

Grounded slab (εr 2.5, 1.5 mm), square 10 mm cell of 20 x 20 cells, PEC under the
slab, CPML above. Translating the dipole by whole cells leaves the realized
mesh a cyclic shift of itself, so the cross-trace bar applies: 1e-4 of the peak
|S11| summed over the bins. The x-directed dipole is also compared with the
image cell (PEC walls normal to the dipole, PMC walls along it), which is the
same infinite in-phase array solved without a periodic axis.
"""

import warnings

import numpy as np
import pytest

from rfx import Box, GaussianPulse, PolylineWire, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

MM = 1e-3
DX = 0.5 * MM
N = 20
P = N * DX
FREQS = np.linspace(4e9, 15e9, 23)
N_STEPS = 3000
BAR = 1e-4


def _runs(a, b):
    cells = [k % N for k in range(round(a / DX), round(b / DX))]
    runs = [[cells[0]]]
    for c in cells[1:]:
        if c == runs[-1][-1] + 1:
            runs[-1].append(c)
        else:
            runs.append([c])
    return [(r[0] * DX, (r[-1] + 1) * DX) for r in runs]


def _cell(lateral_x, lateral_y, extent=(P, P)):
    sim = Simulation(15e9, (*extent, 16 * MM), dx=DX, cpml_layers=10,
                     boundary=BoundarySpec(x=lateral_x, y=lateral_y,
                                           z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("slab", eps_r=2.5)
    sim.add(Box((0, 0, 0), (extent[0] + DX, extent[1] + DX, 1.5 * MM)), material="slab")
    return sim


def _x_dipole(ix, iy):
    periodic = Boundary("periodic", "periodic")
    sim = _cell(periodic, periodic)
    xp, y0, z0 = ix * DX, iy * DX, 1.5 * MM
    for a, b in ((xp - 7 * DX, xp), (xp + 2 * DX, xp + 9 * DX)):
        for lo, hi in _runs(a, b):
            sim.add(PolylineWire(((lo, y0, z0), (hi, y0, z0)), 0.0), material="pec")
    sim.add_port((xp % P, y0, z0), "ex", impedance=50.0, extent=2 * DX,
                 waveform=GaussianPulse(f0=9e9, bandwidth=0.9))
    return sim


def _x_dipole_image_cell():
    sim = _cell(Boundary("pec", "pec"), Boundary("pmc", "pmc"))
    xp, y0, z0 = 9 * DX, 10 * DX, 1.5 * MM
    sim.add(PolylineWire(((xp - 7 * DX, y0, z0), (xp, y0, z0)), 0.0), material="pec")
    sim.add(PolylineWire(((xp + 2 * DX, y0, z0), (xp + 9 * DX, y0, z0)), 0.0), material="pec")
    sim.add_port((xp, y0, z0), "ex", impedance=50.0, extent=2 * DX,
                 waveform=GaussianPulse(f0=9e9, bandwidth=0.9))
    return sim


def _z_dipole(ix, iy, gap=1 * MM):
    periodic = Boundary("periodic", "periodic")
    sim = _cell(periodic, periodic)
    x0, y0 = ix * DX, iy * DX
    sim.add(PolylineWire(((x0, y0, 2 * MM), (x0, y0, 6 * MM)), 0.0), material="pec")
    sim.add(PolylineWire(((x0, y0, 6 * MM + gap), (x0, y0, 10 * MM + gap)), 0.0), material="pec")
    sim.add_port((x0, y0, 6 * MM), "ez", impedance=50.0, extent=gap if gap > DX else None,
                 waveform=GaussianPulse(f0=9e9, bandwidth=0.9))
    return sim


def _s11(sim):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sim.forward(n_steps=N_STEPS, port_s11_freqs=FREQS)
    if result.wire_port_sparams:
        meta = result.wire_port_sparams[0][0]
        return np.asarray(result.s_params)[0, 0], (meta.mid_i, meta.mid_j, meta.mid_k)
    meta = result.lumped_port_sparams[0][0]
    return np.asarray(result.s_params)[0, 0], (meta.i, meta.j, meta.k)


def _spread(s, ref):
    return float(np.abs(s - ref).sum() / np.abs(ref).max())


@pytest.mark.parametrize("ix, iy", [(0, 10), (8, 0), (0, 0)])
def test_ex_wire_port_loop_across_the_y_seam_reads_the_centred_s11(ix, iy):
    ref, ref_mid = _s11(_x_dipole(8, 10))
    s, mid = _s11(_x_dipole(ix, iy))
    assert ref_mid == (9, 10, 3)
    assert mid == (ix + 1, iy, 3)
    assert 0.3 < np.abs(ref).min() < 0.6
    assert _spread(s, ref) < BAR


@pytest.mark.parametrize("gap", [1 * MM, DX], ids=["wire", "lumped"])
@pytest.mark.parametrize("ix, iy", [(1, 10), (0, 10), (0, 0)])
def test_ez_port_loop_across_the_x_and_y_seams_reads_the_centred_s11(ix, iy, gap):
    ref, _ = _s11(_z_dipole(10, 10, gap))
    s, mid = _s11(_z_dipole(ix, iy, gap))
    assert mid[:2] == (ix, iy)
    assert _spread(s, ref) < BAR


def test_periodic_ex_wire_port_s11_equals_the_image_cell():
    image, image_mid = _s11(_x_dipole_image_cell())
    assert image_mid == (10, 10, 3)
    for ix, iy in ((9, 10), (0, 0)):
        s, _ = _s11(_x_dipole(ix, iy))
        assert _spread(s, image) < BAR
