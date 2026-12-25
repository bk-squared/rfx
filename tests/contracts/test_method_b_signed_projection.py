"""Signed open TF/SF launches on a rectangular vacuum grid."""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import init_state
from rfx.grid import Grid
from rfx.measurement.incident import measure_incident_spectrum
from rfx.measurement.tfsf_reach import tfsf_corner_paths
from rfx.sources.tfsf_oblique_open import init_tfsf_methodB
from rfx.stepping.tfsf_oblique import apply_methodB_e, apply_methodB_h


def launch(grid, angle, margin):
    return init_tfsf_methodB(grid.nx, grid.ny, grid.dx, grid.dt, nz=grid.nz,
                             cpml_layers=grid.cpml_layers, tfsf_margin=margin,
                             f0=4e9, bandwidth=.14, waveform="modulated_gaussian",
                             theta_deg=angle, dtype="float32")


@pytest.mark.parametrize("angle", [11., -11., -12., 30., -30., -60., 89., -89.])
def test_signed_tilt_samples_the_outgoing_wave(angle):
    tall = abs(angle) == 89.
    grid = Grid(freq_max=7e9, domain=(.1125, .6 if tall else .15, .01875),
                cpml_layers=1 if tall else 9, dx=.075/32)
    cfg, state = launch(grid, angle, 1 if tall else 6)
    x, X, y, Y = cfg.x_lo, cfg.x_hi, cfg.y_lo, cfg.y_hi
    cx, cy = (x+X)/2, (y+Y)/2
    ix, iy = np.arange(x, X+1), np.arange(y, Y+1)
    ct, st = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    centre = cx*ct + cy*abs(st)

    def projected(i, j):
        return (centre + (i-cx)*ct + (j-cy)*st)*grid.dx

    assert cfg.n_cpml <= cfg.src_idx
    for face, i, j in (
        ("xlo_e", x, iy), ("xhi_e", X+1, iy), ("ylo_e", ix, y), ("yhi_e", ix, Y+1),
        ("xlo_h", x-.5, iy), ("xhi_h", X+.5, iy), ("ylo_h", ix, y-.5), ("yhi_h", ix, Y+.5),
    ):
        base, w0, w1 = (np.asarray(getattr(cfg, face+"_"+part)) for part in ("base", "w0", "w1"))
        magnetic = face.endswith("_h")
        line = state.h1d if magnetic else state.e1d
        assert np.all(base > cfg.src_idx)
        assert np.all(base + 1 < line.size - cfg.n_cpml)
        assert np.all((w0 >= 0) & (w1 >= 0))
        np.testing.assert_allclose(w0 + w1, 1., atol=1e-7, rtol=0)
        position = base.astype(float) + w1 + .5*magnetic - cfg.src_idx
        np.testing.assert_allclose(position, projected(i, j)/cfg.d_aux, rtol=0, atol=6e-8)

    for inset in (0, 1):
        corners, paths = tfsf_corner_paths(cfg, grid, inset=inset)
        i = (corners[:, 0] - grid.node_of("x", 0)) / grid.dx
        j = (corners[:, 1] - grid.node_of("y", 0)) / grid.dx
        np.testing.assert_allclose(paths, projected(i, j), rtol=0, atol=2e-13)


def test_diagonal_wave_corrects_both_low_faces_with_the_same_sign():
    """Use the imaginary carrier amplitude separately at the E and H time levels."""
    h = .001
    courant = .99/np.sqrt(3.)
    dt = courant*h/299792458.
    q = np.pi/16
    f = np.arcsin(np.sqrt(2.)*courant*np.sin(q/2))/(np.pi*dt)
    cfg, aux = init_tfsf_methodB(49, 49, h, dt, nz=1, cpml_layers=8, tfsf_margin=6,
                                 f0=f, theta_deg=-45., dtype="float32")
    assert (cfg.x_lo, cfg.y_lo, cfg.x_hi, cfg.y_hi) == (14, 14, 34, 34)
    eps, mu = 8.8541878128e-12, 1.25663706212e-6
    z = np.sqrt(mu/eps)
    s = np.arange(aux.e1d.size) - cfg.src_idx
    line = aux._replace(e1d=jnp.asarray(-np.sin(q*np.abs(s)), dtype=aux.e1d.dtype),
                        h1d=jnp.asarray(np.sin(q*(s+.5))/z, dtype=aux.h1d.dtype))
    zero = init_state((49, 49, 1))
    magnetic = apply_methodB_h(zero, cfg, line, h, dt)
    electric = apply_methodB_e(zero, cfg, line, h, dt)
    hm = np.asarray([magnetic.hy[13, 22, 0], magnetic.hx[22, 13, 0]])
    em = np.asarray([electric.ez[14, 22, 0], electric.ez[22, 14, 0]])
    np.testing.assert_allclose(hm, dt/(mu*h), rtol=2.e-6, atol=0.)
    np.testing.assert_allclose(em, -dt*np.cos(q/2)/(eps*h*z*np.sqrt(2.)),
                               rtol=2.e-6, atol=0.)


def test_signed_tilt_incident_replay_preserves_centre_phase():
    grid = Grid(freq_max=7e9, domain=(.1125, .15, .01875), cpml_layers=9, dx=.075/32)
    spectra = []
    for angle in (30., -30.):
        cfg, state = launch(grid, angle, 6)
        spectra.append(measure_incident_spectrum(cfg, state, 1536, [3.9e9, 4e9, 4.1e9], grid.dx))
    assert np.all(np.abs(spectra[0]) > 0)
    np.testing.assert_allclose(spectra[1], spectra[0], rtol=1e-4, atol=0)
