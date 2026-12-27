"""A metal iris in a waveguide reflects as mode matching says, on a uniform and on a graded mesh.

WR-90 guide, 22.86 mm wide, with two metal fins of 6.35 mm from both side walls, 1.27 mm thick: an
aperture of 10.16 mm. The reference is mode matching between the guide and the aperture
(`_mode_matching`), which keeps the power to rounding.
On uniform meshes of 18, 36 and 54 cells across the guide |S11| lies at most 0.047, 0.020 and 0.012 above it
(8.2 to 12.4 GHz), so the test's 0.05 is the error of its own mesh.

Two older faults of this scene, each of which gave |S11| near 0 or above 1:
- the empty-guide reference run of the graded mesh kept the iris, so the difference of the two runs was 0;
- a record of 20 periods ends while the guide still rings at 8.2 GHz (the cutoff is 6.56 GHz), so |S11|
  read 1.41 there. With 60 periods the power of both ports adds up to 1.
"""
from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.api import Simulation
from rfx.auto_config import smooth_grading
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry.csg import Box
from tests.unit._wall_planes_m import wall_planes_m



_A, _B, _FMAX = 0.02286, 0.01016, 12e9
_FREQS = jnp.linspace(8.2e9, 12.4e9, 5)
_NP = 60
_DX = _A / 18
_FIN = 5 * _DX


def _graded_dy(ratio: float = 2.0, base: float = 0.75e-3):
    """Each span between PEC planes is graded on its own so the fin faces at _FIN and _A - _FIN stay mesh nodes."""
    n = int(round(_A / base))
    x = np.linspace(-1, 1, n)
    w = 1.0 + (ratio - 1.0) * np.abs(x)
    nodes = np.concatenate([[0.0], np.cumsum(w / w.sum() * _A)])
    cells = []
    for lo, hi in ((0.0, _FIN), (_FIN, _A - _FIN), (_A - _FIN, _A)):
        inside = np.diff(nodes[(nodes >= lo) & (nodes <= hi)])
        cells.append(inside / inside.sum() * (hi - lo))
    return np.concatenate(cells)


def _iris_sim(*, nonuniform: bool):
    """WR-90 with a symmetric inductive PEC iris (55.6 % of the width blocked)."""
    dx = _DX
    nx = int(round(0.100 / dx))
    kw = {"dy_profile": _graded_dy()} if nonuniform else {}
    sim = Simulation(
        freq_max=_FMAX, domain=(nx * dx, _A, 7 * dx), dx=dx,
        boundary=BoundarySpec(
            x=Boundary(lo="cpml", hi="cpml"),
            y=Boundary(lo="pec", hi="pec"),
            z=Boundary(lo="pec", hi="pec"),
        ),
        cpml_layers=8, **kw,
    )
    PEC_METAL_CONDUCTIVITY = 1e7
    assert PEC_METAL_CONDUCTIVITY > sim._PEC_SIGMA_THRESHOLD, (
        "The iris metal conductivity must exceed the PEC threshold")
    sim.add_material("metal", eps_r=1.0, sigma=PEC_METAL_CONDUCTIVITY)
    x_lo, x_hi = (nx // 2) * dx, (nx // 2 + 1) * dx
    fin = _FIN
    sim.add(Box((x_lo, 0.0, 0.0), (x_hi, fin, 7 * dx)),
            material="metal")
    sim.add(Box((x_lo, _A - fin, 0.0), (x_hi, _A, 7 * dx)),
            material="metal")
    for x0, d, nm in ((0.015, "+x", "left"), (nx * dx - 0.015, "-x", "right")):
        sim.add_waveguide_port(
            x0, direction=d, mode=(1, 0), mode_type="TE",
            freqs=_FREQS, f0=10.3e9, bandwidth=0.5,
            reference_plane=(0.020 if d == "+x" else nx * dx - 0.020), name=nm,
        )
    return sim


def _mode_matching(freq, n_guide=40):
    """|S11| of the iris: TE_m0 modes odd in number in the guide, in the aperture and decaying through its thickness."""
    d, t = _A - 2 * _FIN, _DX
    n = 2 * np.arange(n_guide) + 1
    m = 2 * np.arange(max(3, round(n_guide * d / _A))) + 1
    k = 2 * np.pi * freq / 299792458.0

    def gamma(kt):
        return np.where(kt < k, 1j, 1.0) * np.sqrt(np.abs(kt**2 - k**2))

    guide, slot = gamma(n * np.pi / _A), gamma(m * np.pi / d)
    x, w = np.polynomial.legendre.leggauss(200)
    y, w = (x + 1) * d / 2, w * d / 2
    overlap = 2 / np.sqrt(_A * d) * np.einsum(
        "ny,my,y->nm", np.sin(np.outer(n * np.pi / _A, y + _FIN)), np.sin(np.outer(m * np.pi / d, y)), w)
    incident = (n == 1).astype(float)
    reflected = []
    for load in (slot * np.tanh(slot * t / 2), slot / np.tanh(slot * t / 2)):
        aperture = np.linalg.solve(overlap.T @ (guide[:, None] * overlap) + np.diag(load),
                                   2 * overlap.T @ (guide * incident))
        reflected.append((overlap @ aperture - incident)[0])
    return abs(sum(reflected) / 2)


@pytest.mark.parametrize("nonuniform", [False, True])
def test_the_iris_realizes_the_fins_where_they_are_drawn(nonuniform):
    """Build-time gate (no solve) on both lanes: the fins realize walls at
    BOTH drawn x planes and nowhere else (#931 §1.2).

    Both meshes hold the same obstacle before either is asked to reflect off it.
    """
    dx = _DX
    nx = int(round(0.100 / dx))
    xc = 0.5 * nx * dx
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = _iris_sim(nonuniform=nonuniform)
        rz, xs = wall_planes_m(sim, 0, nonuniform=nonuniform)
    assert not rz.sheets, "the fins are volumes, not sheets"
    assert len(xs) == 2, f"expected two fin wall planes, got {xs}"
    assert abs(min(xs) - (xc - 0.5 * dx)) < 1e-9
    assert abs(max(xs) - (xc + 0.5 * dx)) < 1e-9


@pytest.mark.slow
@pytest.mark.parametrize("nonuniform", [False, True])
def test_the_iris_reflects_as_mode_matching_says(nonuniform):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _iris_sim(nonuniform=nonuniform).compute_waveguide_s_matrix(
            num_periods=_NP, normalize="flux")
    s = np.abs(np.asarray(res.s_params))
    reference = [_mode_matching(f) for f in np.asarray(_FREQS)]
    print("|S11|", s[0, 0], "mode matching", reference, "power", s[0, 0]**2 + s[1, 0]**2)
    np.testing.assert_allclose(s[0, 0]**2 + s[1, 0]**2, 1.0, atol=1e-2)
    np.testing.assert_allclose(s[0, 0], reference, atol=0.05)
    np.testing.assert_allclose(s[1, 1], s[0, 0], atol=1e-3)
