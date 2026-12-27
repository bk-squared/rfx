"""Lossy scenes for the diagonal smoothing and the closed form of a crossed face."""

import jax
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation
from rfx.core.yee import EPS_0
from rfx.geometry.smoothing import smoothed_shape_pairs
from rfx.model.graded_grid import NonUniformGrid
from rfx.model.tensor_operands import dielectric_edges, smoothed_eps

SIDE = 0.008
PROFILE = np.array([1, 1, 1, 1, 1.25, 1, 1, 0.75]) * 1e-3
PULSE = GaussianPulse(f0=9.5e9, bandwidth=0.3)
MESHES = pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
OPTIONS = dict(subpixel_smoothing=True, skip_preflight=True)


def scene(graded, *bodies, precision=None, boundary="pec", pulse=PULSE, at=(0.004, 0.004, 0.003), profile=PROFILE):
    """Place ``(shape, eps_r, sigma)`` bodies in an 8 mm cube of 1 mm cells, z graded or not."""
    options = {"dz_profile": profile} if graded else {}
    if isinstance(profile, jax.core.Tracer):
        options.update(nominal_profiles={"z": PROFILE}, dt=6e-13, dt_min_cell=0.00075)
    if precision:
        options["precision"] = precision
    if boundary != "pec":
        options["cpml_layers"] = 3
    sim = Simulation(freq_max=10e9, domain=(SIDE,) * 3, dx=0.001, boundary=boundary, **options)
    for index, (shape, eps_r, sigma) in enumerate(bodies):
        sim.add_material(f"body{index}", eps_r=eps_r, sigma=sigma)
        sim.add(shape, material=f"body{index}")
    sim.add_source(at, "ez", waveform=pulse, amplitude_kind="current")
    sim.add_probe(at, "ez")
    return sim


def layer(lo, hi):
    return Box((0., 0., lo), (SIDE, SIDE, hi))


def slab(depth, upper=None, *, inside=(4., 0.25)):
    bodies = [(layer(0., depth), *inside)]
    return bodies if upper is None else [*bodies, (layer(depth, SIDE), *upper)]


def rod(sigma=0.25, eps_r=4.):
    return Cylinder((0.0041, 0.0039, 0.004), 0.00263, SIDE), eps_r, sigma


def crossed(*media, freq=5e9):
    """Permittivity and conductivity at freq of (fraction, eps, sigma) layers crossed in series."""
    z = 1 / (2 * np.pi * freq * EPS_0)
    value = 1 / sum(f / (eps - 1j * sigma * z) for f, eps, sigma in media)
    return value.real, -value.imag / z


def assembled(sim):
    grid = sim._build_realized_grid()
    assemble = sim._assemble_materials_nu if isinstance(grid, NonUniformGrid) else sim._assemble_materials
    return assemble(grid)[0]


def cells_of(build):
    """The cells of ``build(sigma)`` as a function of sigma, which the assembly takes only with a known value."""
    low, high = (assembled(build(s)) for s in (0., 1.))
    return lambda sigma: low._replace(sigma=low.sigma + sigma * (high.sigma - low.sigma))


def fixed_dielectrics(sim, grid, cells, smoothing):
    """The supplied cells fix these bodies as dielectrics before the trace."""
    materials = [sim._resolve_material(e.material_name) for e in sim._geometry]
    pairs = [(e.shape, mat.eps_r) for e, mat in zip(sim._geometry, materials, strict=True)]
    return dielectric_edges(sim, grid, cells, pairs, tuple(mat.sigma for mat in materials), smoothing)


def edges(sim, grid=None, cells=None):
    """The smoothed (eps, sigma) of every edge; sigma is None where the cells keep it."""
    grid = sim._build_realized_grid() if grid is None else grid
    if cells is None:
        pairs, _ = smoothed_shape_pairs(sim, grid)
        result = smoothed_eps(sim, grid, assembled(sim), pairs, True)
    else:
        result = fixed_dielectrics(sim, grid, cells, True)
    return (result.diagonal, result.sigma) if hasattr(result, "sigma") else (tuple(result), None)


def host_edges(graded, bodies):
    with jax.enable_x64():
        return tuple(np.asarray(v) for v in edges(scene(graded, *bodies, precision="float64")))
