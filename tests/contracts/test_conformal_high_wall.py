"""Air cavity test for physical domain length versus node support."""

import warnings

import numpy as np
import pytest

from rfx import GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxUnsupported

H = .001
C = 299792458.


def cavity(x, *, snap="strict", cut=True, axis=0, auto=False):
    lengths = [.024, .004, .024]
    lengths[axis] = x * H
    bc = dict.fromkeys("xyz", "pec")
    if cut:
        bc["xyz"[axis]] = Boundary("pec", "pec", conformal=True)
    s = Simulation(domain=tuple(lengths), freq_max=C/(20*H) if auto else 12.e9,
                   dx=None if auto else H, boundary=BoundarySpec(**bc), snap=snap)
    p = tuple(round(d/(2*H))*H for d in lengths)
    s.add_source(p, "ey", amplitude_kind="current",
                 waveform=GaussianPulse(f0=7.e9, bandwidth=.3, amplitude=1.e-6))
    s.add_probe((.018, .002, .012) if axis == 0 and x > 40 else p, "ey")
    return s


def recovered(trace, dt):
    """Phase increment of a narrow tone in two translated Hann windows."""
    n = len(trace) // 2
    t = dt*np.arange(n)
    carrier = 6.98e9
    w = np.hanning(n)*np.exp(-2j*np.pi*carrier*t)
    a, b = w @ trace[:n], w @ trace[n:]
    assert min(abs(a), abs(b)) > 1.e-4*n*np.max(abs(trace)) > 0
    freq = carrier + np.angle(b*a.conjugate()*np.exp(-2j*np.pi*carrier*n*dt))/(2*np.pi*n*dt)
    s = C*dt/H
    px = (np.sin(np.pi*freq*dt)/s)**2 - np.sin(np.pi/48)**2
    assert 0 < px < 1
    return np.pi/(2*np.arcsin(np.sqrt(px)))


@pytest.mark.parametrize("x,n", [(47.6,48), (47.8,48), (48.,48), (48.2,49),
                                 (48.4,49), (48.48,49), (48.52,49)])
def test_mode_sees_wall_on_either_side_of_node(x, n):
    s = cavity(x)
    dt = float(s.freeze_mesh().dt)
    result = s.run(n_steps=8192)
    v = np.asarray(result.time_series)[:, 0]
    assert result.grid.shape == (n+1, 5, 25)
    assert np.isfinite(v).all()
    for stop in (6144, 7168, 8192):
        assert abs(recovered(v[2048:stop], dt) - x) < .01
    forward = np.asarray(s.forward(n_steps=8192).time_series)[:, 0]
    np.testing.assert_allclose(forward, v, rtol=2e-5, atol=2e-6*np.max(abs(v)))
    assert abs(recovered(forward[2048:], dt) - x) < .01


@pytest.mark.parametrize("snap", ["strict", "declared"])
@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("x", [12.4, 12.6])
def test_wall_message_and_record_distinguish_support_and_span(axis, snap, x):
    s = cavity(x, snap=snap, axis=axis)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = s.preflight(check_ntff=False, check_resolution=False)
        r = s.run(n_steps=4)
    assert not any(f.code == "wall_axis_off_node" for f in report)
    assert not any(getattr(w.message, "code", "") == "wall_axis_off_node" for w in caught)
    label = "xyz"[axis]
    assert any(f"wall axis '{label}': solved {x} mm" in str(w.message)
               and "grid 13 cells to 13 mm" in str(w.message) for w in caught)
    rec = r.realized_geometry
    d = rec.domain[axis]
    assert d.n_cells == 13 and d.length_m == pytest.approx(.013)
    assert d.solved_length_m == pytest.approx(x*H)
    assert rec.realization_table.row("domain").axes[axis].realized_span_m == pytest.approx(x*H)


def test_nearest_wall_and_automatic_grid_remain_distinct():
    with pytest.raises(ValueError, match="wall axis 'x'.*solved 12 mm"):
        cavity(12.4, cut=False).run(n_steps=4)
    with pytest.warns(UserWarning, match="solved 13 mm"):
        cavity(12.6, cut=False, snap="declared").run(n_steps=4)
    with pytest.raises(RfxUnsupported, match="discard the cut wall"):
        cavity(48.4).run(n_steps=4, conformal_pec=False)
    r = cavity(12.4, auto=True).run(n_steps=4)
    assert r.grid.dx == pytest.approx(H)
    assert r.grid.shape == (14, 5, 25)
    assert cavity(np.nextafter(48., np.inf)).run(n_steps=4).grid.shape[0] == 49


def test_independent_absorber_and_periodic_counts():
    s = Simulation(domain=(.0124,.004,.0124), dx=H, freq_max=12.e9, cpml_layers=8,
                   boundary=BoundarySpec(x=Boundary("pec", "pec", conformal=True),
                                         y="periodic", z="cpml"))
    s.add_source((.006,.002,.006), "ey", amplitude_kind="current",
                 waveform=GaussianPulse(f0=7.e9, bandwidth=.3, amplitude=1.e-6))
    s.add_probe((.007,.002,.006), "ey")
    assert s.run(n_steps=4).grid.shape == (14, 4, 30)
