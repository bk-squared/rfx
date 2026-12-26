"""An 8 mm metal box that run(until_decay=) accepts on a uniform and on a graded mesh."""

import numpy as np

import rfx


def closed_box(graded):
    """Return the simulation and the height of the box floor.

    A graded run() takes until_decay only with an absorbing boundary. There the box
    stands inside the absorber and has metal lids of one cell.
    """
    common = dict(dx=.001, freq_max=10e9)
    if not graded:
        return rfx.Simulation(domain=(.008,) * 3, boundary="pec", **common), 0.
    cells = np.repeat([.001, .0009, .0011, .001], [2, 4, 4, 2])
    sim = rfx.Simulation(domain=(.008, .008, .012), dz_profile=cells, cpml_layers=8,
                         boundary=dict(x="pec", y="pec", z="cpml"), **common)
    for low in (.001, .010):
        sim.add(rfx.Box((-.001, -.001, low), (.009, .009, low + .001)), material="pec")
    return sim, .002
