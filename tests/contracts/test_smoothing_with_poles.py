"""Cut laminate faces on the shared uniform and graded Yee pole update."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import newton

import rfx
from rfx.boundaries.spec import BoundarySpec
from rfx.core.yee import EPS_0
from rfx.grid import C0
from rfx.harminv import matrix_pencil
from rfx.model.tensor_operands import dielectric_edges


_slab_meshes = ((1., 35.4, 44.6), (.5, 35.2, 44.8), (.25, 35.1, 44.9))
_slab_freqs = np.linspace(8e9, 12e9, 11)


def _slab_airy(eps, faces):
    n = np.sqrt(eps)
    phase = 2 * np.pi * _slab_freqs * (faces[1] - faces[0]) / C0
    t = 1 / (np.cos(phase * n) + .5j * (n + 1 / n) * np.sin(phase * n))
    return np.stack([.5j * (1 / n - n) * np.sin(phase * n) * t, t * np.exp(1j * phase)])


def _slab_run(dx, faces, graded, material=None, smooth=False):
    """The uniform TMz and graded 3D meshes share the same air gaps and periodic transverse boundary."""
    options = {}
    if graded:
        air = np.full(round(.020 / (dx * 1.25)), dx * 1.25)
        cells = np.r_[air, np.full(round(.04 / dx), dx), air]
        across = np.full(2, .001)
        options.update(dx_profile=cells, dy_profile=across, dz_profile=across)
        dx = float(cells[0])
    else:
        options.update(mode="2d_tmz")
    domain = (.08, .002, .002)
    sim = rfx.Simulation(freq_max=14e9, domain=domain, dx=dx, cpml_layers=10, **options,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    if material:
        sim.add_material("laminate", **material)
        sim.add(rfx.Box((faces[0], 0., 0.), (faces[1], *domain[1:])), material="laminate")
    sim.add_tfsf_source(f0=10e9, bandwidth=.7, polarization="ez", direction="+x")
    for name, x in (("front", .025), ("back", .055)):
        sim.add_dft_plane_probe(axis="x", coordinate=x, component="ez", freqs=jnp.asarray(_slab_freqs), name=name)
        sim.add_probe((x, .001, 0.), "ez")
    mesh = sim._build_nonuniform_grid() if graded else sim._build_grid()
    return sim.run(n_steps=int(np.ceil(1.5e-9 / float(mesh.dt))), skip_preflight=True, subpixel_smoothing=smooth)


def _slab_fields(run, reference, faces):
    result = rfx.slab_coefficients(run, reference, reflected="front", transmitted="back", faces=faces)
    return np.stack([result.reflection, result.transmission])


@pytest.mark.parametrize("graded", [False, True])
def test_slab_constant_loss_tangent(graded):
    """Both faces lie 0.4 cell inward of 35 and 45 mm. Use each drawing's own thickness in the Airy solution."""
    fit = rfx.constant_loss_tangent(4., .02, f_ref=10e9, band=(8e9, 12e9))
    assert len(fit.poles) >= 3
    eps = rfx.eval_debye(_slab_freqs, fit.eps_inf, fit.poles)
    material = dict(eps_r=fit.eps_inf, debye_poles=fit.poles)
    errors = []
    for spacing, start, end in _slab_meshes:
        dx, faces = spacing * .001, (start * .001, end * .001)
        reference = _slab_run(dx, faces, graded)
        row = []
        for smooth in (False, True):
            run = _slab_run(dx, faces, graded, material, smooth)
            fields = _slab_fields(run, reference, faces)
            row.append(np.max(np.abs(fields - _slab_airy(eps, faces)), axis=1))
        print(graded, spacing, row, flush=True)
        assert np.all(row[1] < row[0]), row
        errors.append(row[1])
    errors = np.asarray(errors)
    assert np.all(errors[1:] < errors[:-1] / 2), errors


def test_slab_weak_loss_matches_conductive_laminate():
    """Bound the difference in probe fields by the Airy spread over the band, matching loss exactly at 10 GHz."""
    fit = rfx.constant_loss_tangent(4., .002, f_ref=10e9, band=(8e9, 12e9))
    eps = rfx.eval_debye(_slab_freqs, fit.eps_inf, fit.poles)
    center = len(eps) // 2
    sigma = -eps[center].imag * 2 * np.pi * _slab_freqs[center] * EPS_0
    cond = eps[center].real - 1j * sigma / (2 * np.pi * _slab_freqs * EPS_0)
    poles = dict(eps_r=fit.eps_inf, debye_poles=fit.poles)
    matched = dict(eps_r=eps[center].real, sigma=sigma)
    faces = (.0352, .0448)
    empty = _slab_run(.0005, faces, False)
    a, b = [_slab_fields(_slab_run(.0005, faces, False, m, True), empty, faces) for m in (poles, matched)]
    spread = np.max(np.abs(_slab_airy(eps, faces) - _slab_airy(cond, faces)), axis=1)
    print("weak", spread, np.max(np.abs(a - b), axis=1), np.abs(a[:, center] - b[:, center]), flush=True)
    assert np.all(np.max(np.abs(a - b), axis=1) < 1.1 * spread)
    assert np.all(np.abs(a[:, center] - b[:, center]) < .1 * spread)


_cav_width, _cav_height, _cav_depth = 16e-3, 8e-3, 14e-3 / 3


def _cav_material(kind):
    if kind == "Debye":
        m = rfx.constant_loss_tangent(4., .02, f_ref=10e9, band=(8e9, 12e9))
        return dict(eps_r=m.eps_inf, debye_poles=m.poles)
    pole = rfx.lorentz_pole(1.5, 2 * np.pi * 20e9, 2 * np.pi * .75e9)
    return dict(eps_r=2., lorentz_poles=[pole])


def _cav_root(material):
    """TM to z. Match H and its normal derivative divided by epsilon at the laminate face."""
    def equation(w):
        s = 1j * w
        eps = material["eps_r"] + sum(p.delta_eps / (1 + s * p.tau) for p in material.get("debye_poles", ()))
        for p in material.get("lorentz_poles", ()):
            eps += p.kappa / (s * s + 2 * p.delta * s + p.omega_0 ** 2)
        kt2 = 2 * (np.pi / _cav_width) ** 2
        k2 = (w / 299792458.) ** 2
        a, b = np.sqrt(eps * k2 - kt2), np.sqrt(k2 - kt2)
        return a * np.tan(a * _cav_depth) / eps + b * np.tan(b * (_cav_height - _cav_depth))

    root = newton(equation, 2 * np.pi * (9e9 + 0.1e9j), rtol=1e-13)
    assert abs(equation(root)) < 1e-8
    return np.array([root.real / (2 * np.pi), root.imag])


def _cav_ring(dx, material):
    sim = rfx.Simulation(freq_max=12.5e9, domain=(_cav_width, _cav_width, _cav_height), dx=dx, boundary="pec")
    sim.add_material("laminate", **material)
    sim.add(rfx.Box((0., 0., 0.), (_cav_width, _cav_width, _cav_depth)), material="laminate")
    pulse = rfx.ModulatedGaussian(f0=9e9, bandwidth=.24)
    sim.add_source((8e-3, 8e-3, 2e-3), "ez", waveform=pulse, amplitude_kind="current")
    sim.add_probe((8e-3, 8e-3, 6e-3), "ez")
    res = sim.run(num_periods=50, subpixel_smoothing=True, skip_preflight=True)
    dt = float(res.grid.dt)
    record = np.asarray(res.time_series[int(np.ceil(2 * pulse.t0 / dt)):, 0], dtype=float)
    modes = matrix_pencil(record, dt, 7.5e9, 10.5e9, sv_threshold=1e-5, max_modes=12)
    assert modes
    return np.array([modes[0].freq, modes[0].decay])


@pytest.mark.parametrize("kind", ["Debye", "Lorentz"])
def test_cavity_normal_field(kind):
    """The TM110 field on the cavity axis is normal to the face on all three meshes."""
    material = _cav_material(kind)
    ref = _cav_root(material)
    print(kind, "TM110 frequency (Hz), decay (/s)", ref)
    errors = []
    for dx in (2e-3, 1e-3, .5e-3):
        found = _cav_ring(dx, material)
        errors.append(np.abs(found / ref - 1))
        print(kind, dx, found, errors[-1], flush=True)
    assert np.all(np.diff(errors, axis=0) < 0)
    assert np.all(errors[-1] < 8e-4)


def _edge_terms(values, lorentz):
    """Sample Ex across a face and Ey along it on the same plane of nodes."""
    f, e, host, sigma, *strengths = values
    sim = rfx.Simulation(freq_max=15e9, domain=(.015625,) * 3, dx=.001953125, boundary="pec")
    if lorentz:
        frequencies = (7e10, 1.6e11, 2e11, 3e11)
        poles = [rfx.LorentzPole(w, 3e10, k*w**2) for k, w in zip(strengths, frequencies)]
        mat = dict(lorentz_poles=poles)
        sigma = 0.
    else:
        times = (6e-10, 4e-11, 8e-12, 4e-12)
        mat = dict(sigma=sigma, debye_poles=[rfx.DebyePole(a, t) for a, t in zip(strengths, times)])
    sim.add_material("host", eps_r=host)
    sim.add_material("board", eps_r=e, **mat)
    face = .0078125 + f * .001953125
    sim.add(rfx.Box((0.,)*3, sim._domain), material="host")
    sim.add(rfx.Box((0.,)*3, (face, .015625, .015625)), material="board")
    grid = sim._build_grid()
    pairs = [(entry.shape, eps) for entry, eps in zip(sim._geometry, (host, e))]
    result = dielectric_edges(sim, grid, None, pairs, (0., sigma), True)
    terms = result.poles[int(lorentz)]

    def pick(c):
        def get(term):
            a = term[c] if isinstance(term, tuple) else term
            return a[..., 4, 4, 4]
        return get(result.diagonal), get(result.sigma), tuple(map(get, terms))

    return grid.dt, pick(0), pick(1)


def _edge_errors(values, lorentz, outputs):
    """Invert the stored float32 ADE factors, evaluating their continuous susceptibility in complex128."""
    f, e, host, sigma, *strengths = np.asarray(values, dtype=float)
    s = 2j * np.pi * np.geomspace(1e8, 14e9, 20)
    if lorentz:
        actual = e + sum(k*w**2 / (s**2 + 6e10*s + w**2)
                         for k, w in zip(strengths, (7e10, 1.6e11, 2e11, 3e11)))
    else:
        actual = e + sigma/(s*EPS_0) + sum(k/(1+s*t) for k, t in zip(strengths, (6e-10, 4e-11, 8e-12, 4e-12)))
    dt, *edges = jax.tree.map(lambda a: np.asarray(a, dtype=float), outputs)
    errors = []
    exact = (1/(f/actual + (1-f)/host), (.5+f)*actual + (.5-f)*host)
    for (base, conductivity, terms), ref in zip(edges, exact):
        z = s * dt
        if lorentz:
            poles = sum(a/EPS_0 / ((1-d/2)*z**2 + d*z + r) for d, r, a in zip(*terms))
        else:
            poles = sum((2*b/EPS_0) / ((1-r/2)*z + r) for r, b in zip(*terms))
        found = base + conductivity/(s*EPS_0) + poles
        errors.append(np.max(np.abs(found/ref - 1)))
    return errors


@pytest.mark.parametrize("lorentz", [False, True])
def test_complex_edge_mean(lorentz):
    rng = np.random.default_rng(17)
    for _ in range(4):
        values = (rng.integers(8, 120)/256, rng.uniform(2, 5), rng.uniform(1, 3),
                  rng.uniform(.005, .09), *rng.uniform(.02, .5, 4))
        plain = _edge_terms(values, lorentz)
        compiled = jax.jit(lambda: _edge_terms(values, lorentz))()
        for a, b in zip(jax.tree.leaves(plain[1:]), jax.tree.leaves(compiled[1:])):
            np.testing.assert_array_equal(a, b)
        assert max(_edge_errors(values, lorentz, plain)) < 1e-6


def test_shifted_response():
    """Direct susceptibility in 60-digit arithmetic across twelve decades of rates."""
    from decimal import Decimal, localcontext
    from rfx.model.edge_relaxation import shifted_poles
    g, a = [1e-12, 1e-8, 1e-4, 1., 1.], [1e-12, 2e-8, 0., 1., 1e-30]
    with localcontext() as ctx:
        ctx.prec = 60
        for c in (.001, .5):
            rows = shifted_poles(g, a, c)
            assert all(q >= 0 and b >= 0 for q, b in rows)
            for z in np.geomspace(1e-14, 1e2, 25):
                chi = sum(Decimal(b)/(Decimal(q)+Decimal(z)) for q, b in zip(g, a))
                ref = float(chi/(1+Decimal(c)*chi))
                assert sum(b/(q+z) for q, b in rows) == pytest.approx(ref, rel=1e-7, abs=0.)


def _layer(material, depth=.00425, eps=2., boundary="pec", **kwargs):
    sim = rfx.Simulation(freq_max=12e9, dx=.001, domain=(.008,)*3, boundary=boundary, **kwargs)
    sim.add_material("board", eps_r=eps, **material)
    sim.add(rfx.Box((0.,)*3, (depth, .008, .008)), material="board")
    return sim


def _edges(sim):
    from rfx.geometry.smoothing import smoothed_shape_pairs
    grid = sim._build_grid() if sim._dx_profile is None else sim._build_nonuniform_grid()
    pairs, _ = smoothed_shape_pairs(sim, grid)
    sigmas = tuple(sim._resolve_material(e.material_name).sigma for e in sim._geometry)
    return dielectric_edges(sim, grid, sim._assemble_materials(grid)[0], pairs, sigmas, True)


def _two(y, tau=1e-11):
    return _layer(dict(debye_poles=[rfx.DebyePole(1., 1e-10), rfx.DebyePole(y, tau)]))


def test_review_tiny_pole():
    with pytest.raises(NotImplementedError, match="traced.*board.*Use subpixel_smoothing=False"):
        jax.jit(lambda y: _edges(_two(y)).poles)(1e-30)
    relax, beta = _edges(_two(1e-30)).poles[0]
    assert np.all((np.asarray(relax) >= 0) & (np.asarray(relax) <= 2)) and np.min(beta) >= 0


def test_review_equal_rates():
    with pytest.raises(NotImplementedError, match="traced.*board.*Use subpixel_smoothing=False"):
        jax.jvp(lambda t: _edges(_two(2., t)).poles, (1e-10,), (1.,))


def test_review_thin_cut():
    def edge(k):
        sim = _layer(dict(debye_poles=[rfx.DebyePole(k, 1e-11)]), (4+2**-22)*.001)
        sim.add_material("cover", debye_poles=[rfx.DebyePole(.1, 3e-11)])
        sim.add(rfx.Box((.004+2**-22*.001, 0., 0.), (.008,)*3), material="cover")
        return _edges(sim).diagonal
    with pytest.raises(NotImplementedError, match="1e-3.*board.*cover"):
        jax.jit(lambda: edge(1e8))()
    with pytest.raises(NotImplementedError, match="traced.*board"):
        jax.jit(edge)(1e8)


def test_review_remote_conductor():
    for covered in (False, True):
        sim = _layer(dict(sigma=50.), depth=.00375)
        sim.add_material("film", debye_poles=[rfx.DebyePole(1., 1e-11)])
        sim.add(rfx.Box((.006, 0., 0.), (.007, .008, .008)), material="film")
        if covered:
            sim.add(rfx.Box((.005, 0., 0.), (.008,)*3), material="vacuum")
        a = _edges(sim)
        assert a.diagonal[0][3, 4, 4] == np.float32(1.6) and a.sigma[0][3, 4, 4] == 50.
        assert (a.poles is None) == covered


def test_review_cell_owner():
    sim = _two(1.)
    sim.add(rfx.Box((0.,)*3, (.004, .008, .008)), material="vacuum")
    with pytest.raises(NotImplementedError, match="board.*no cell"):
        _edges(sim)


def test_review_pad_and_export(monkeypatch, tmp_path):
    from rfx.model import tensor_operands
    sim = _layer(dict(debye_poles=[rfx.DebyePole(1., 1e-11)], sigma=.01), eps=4.,
                 boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=6)
    attach = tensor_operands.attach_run_tensor
    seen = []

    def capture(*args):
        seen.append(attach(*args))
        return seen[-1]

    monkeypatch.setattr(tensor_operands, "attach_run_tensor", capture)
    sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=True)
    m = seen[-1]
    np.testing.assert_array_equal(np.asarray(m.components.eps_update)[:, :7, 4, 4], 4.)
    np.testing.assert_array_equal(np.asarray(m.components.sigma_update)[:, :7, 4, 4], np.float32(.01))
    drive = np.asarray(m.components.debye.on_edges()[-1])[:, :, :, 4, 4]
    assert np.all(drive[:, 0, 6] != 0)
    np.testing.assert_array_equal(drive[:, :, :6], np.repeat(drive[:, :, 6:7], 6, axis=2))
    with pytest.raises(NotImplementedError, match="save_materials"):
        rfx.save_materials(tmp_path / "edges.h5", m)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("material", [dict(debye_poles=[rfx.DebyePole(1., 1e-11), rfx.DebyePole(.5, 4e-11)]),
                                      dict(lorentz_poles=[rfx.lorentz_pole(1.5, 1.2e11, 5e9)])])
def test_cut_edges_hold_their_poles_on_the_box(monkeypatch, material, graded):
    """Every edge keeps the pole terms of the drawing, and only the edges around the block are stored."""
    from rfx.model import smoothed_poles, tensor_operands
    mesh = dict.fromkeys(("dx_profile", "dy_profile", "dz_profile"), np.r_[np.full(4, .00125), np.full(9, .001)])
    sim = rfx.Simulation(freq_max=12e9, dx=.001, domain=(.014,)*3, boundary="pec", **(mesh if graded else {}))
    sim.add_material("block", eps_r=2., **material)
    sim.add(rfx.Box((.0053, .0062, .0064), (.0087, .0091, .0106)), material="block")
    attach, seen = smoothed_poles.attach_poles, []
    monkeypatch.setattr(smoothed_poles, "attach_poles", lambda m, e: seen.append((e.poles, attach(m, e))) or seen[-1][1])
    sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=True)
    drawn, attached = seen[-1]
    family = 0 if "debye_poles" in material else 1
    held = (attached.components.debye, attached.components.lorentz)[family]
    lo, hi = zip(*held.box.bounds)
    assert min(lo) > 0 and np.prod(np.subtract(hi, lo)) < .2 * np.prod(attached.eps_r.shape)
    assert {a.shape[1:] for a in jax.tree.leaves(held.coefficients)} == {held.box.shape}
    for value, reference in zip(held.on_edges(), drawn[family], strict=True):
        for a, b in zip(value, reference, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    beta = jax.tree.leaves(drawn[family][-1])
    assert all(np.any(np.asarray(b)) for b in beta)


def test_review_aligned():
    poles = dict(debye_poles=[rfx.DebyePole(1., 1e-11)], lorentz_poles=[rfx.LorentzPole(1e11, 1e10, 1e22)])
    a, b = (_edges(_layer(poles, .004, eps)) for eps in (float(np.float32(2.3)), jnp.array(2.3)))
    for x, y in zip(jax.tree.leaves(a.poles), jax.tree.leaves(b.poles)):
        np.testing.assert_array_equal(x, y)


def test_source_derivative():
    def record(amplitude):
        sim = _two(1e-30)
        pulse = rfx.GaussianPulse(f0=9e9, amplitude=amplitude)
        sim.add_source((.003, .004, .004), "ex", amplitude_kind="field", waveform=pulse)
        sim.add_probe((.004,)*3, "ex")
        return sim.forward(n_steps=40, skip_preflight=True, subpixel_smoothing=True).time_series

    ref = np.asarray(record(1.))
    assert np.max(abs(ref)) > 0
    _, derivative = jax.jvp(jax.jit(record), (1.,), (1.,))
    assert np.all(abs(derivative - ref) <= 1.2e-7 * np.cumsum(abs(ref), axis=0))


def test_strong_conductivity():
    with pytest.raises(NotImplementedError, match="strong conductivity.*board"):
        _edges(_layer(dict(debye_poles=[rfx.DebyePole(1., 1e-11)], sigma=50.)))


def _pole_scene(mode, depth=.0043, graded=False, **options):
    widths = dict(dx_profile=np.r_[1.1, .9, np.ones(6)] * .001) if graded else {}
    oscillator = rfx.LorentzPole(8e10, 1e10, 3e21)
    debye = [rfx.DebyePole(.4, 1e-11)]
    first = {
        "active": dict(debye_poles=[rfx.DebyePole(-.02, 1e-11)]),
        "unstable": dict(lorentz_poles=[rfx.LorentzPole(1.4e12, 1.e9, 1.e22)]),
        "mixed": dict(debye_poles=debye, lorentz_poles=[oscillator]),
        "damping": dict(lorentz_poles=[oscillator, rfx.LorentzPole(5e10, 2e10, 1e21)]),
        "sigma": dict(sigma=.05, lorentz_poles=[oscillator]),
        "map": dict(lorentz_poles=[rfx.LorentzPoleMap(8e10, 1e10, 3e21)]),
        "weak": dict(debye_poles=[rfx.DebyePole(.01, 1e-11)]),
    }.get(mode, dict(debye_poles=debye))
    sim = _layer(first, depth, 3., **widths, **options)
    if mode in ("shared", "weak"):
        other = rfx.DebyePole(.01 if mode == "weak" else 1., 4e-11)
        sim.add_material("cover", eps_r=2., debye_poles=[other])
        sim.add(rfx.Box((depth, 0., 0.), (.008,)*3), material="cover")
    sim.add_source((.002, .004, .004), "ey", amplitude_kind="field", waveform=rfx.GaussianPulse(f0=8e9))
    sim.add_probe((.004, .004, .004), "ey")
    return sim


@pytest.mark.parametrize("mode,words", [
    ("mixed", "Debye and Lorentz.*board"), ("damping", "equal Lorentz damping.*board"),
    ("sigma", "conductivity and Lorentz.*board"), ("shared", "1e-3.*board.*cover"),
    ("map", "LorentzPoleMap.*board"),
])
@pytest.mark.parametrize("entry", ["forward", "run"])
def test_cut_refusal(mode, words, entry):
    with pytest.raises(NotImplementedError, match=words + ".*subpixel_smoothing=False"):
        getattr(_pole_scene(mode), entry)(n_steps=4, skip_preflight=True, subpixel_smoothing=True)


@pytest.mark.parametrize("mode", ["mixed", "damping", "sigma", "shared", "weak"])
def test_parallel_or_weak_poles(mode):
    sim = _pole_scene(mode, depth=.0043 if mode == "weak" else .004)
    result = sim.forward(n_steps=32, skip_preflight=True, subpixel_smoothing=True)
    assert np.isfinite(result.time_series).all() and np.any(result.time_series)


@pytest.mark.parametrize("graded,option", [(False, "full_tensor"), (False, "kottke_pec"), (True, "full_tensor")])
def test_pole_tensor_refusal(graded, option):
    with pytest.raises(NotImplementedError, match="diagonal"):
        _pole_scene("board", graded=graded).forward(n_steps=4, skip_preflight=True, subpixel_smoothing=option)


def test_wide_poles_refusal():
    with jax.enable_x64(), pytest.raises(NotImplementedError, match="float64.*subpixel_smoothing=False"):
        sim = _pole_scene("board", precision="float64")
        sim.forward(n_steps=4, skip_preflight=True, subpixel_smoothing=True)


def test_conformal_pole_refusal():
    sim = _pole_scene("board")
    sim.add(rfx.Box((.005, .001, .001), (.007, .003, .003)), material="pec")
    with pytest.raises(NotImplementedError, match="conformal_pec=.*Dey-Mittra"):
        sim.run(n_steps=4, skip_preflight=True, subpixel_smoothing=True, conformal_pec=True)


def test_distributed_pole_refusal():
    with pytest.raises(NotImplementedError, match="(?s)distributed.*subpixel_smoothing"):
        _pole_scene("board").forward(n_steps=4, skip_preflight=True, subpixel_smoothing=True, distributed=True)


def test_waveguide_pole_refusal():
    sim = rfx.Simulation(freq_max=10e9, domain=(.06, .024, .012), dx=.003, cpml_layers=6,
                         boundary=BoundarySpec(x="cpml", y="pec", z="pec"))
    sim.add_material("load", eps_r=2., debye_poles=[rfx.DebyePole(.25, 1e-11)])
    sim.add(rfx.Box((.027, 0., 0.), (.034, .024, .012)), material="load")
    sim.add_waveguide_port(.009, direction="+x", mode=(1, 0), mode_type="TE",
                           freqs=np.linspace(7e9, 9e9, 3), f0=8e9, bandwidth=.4, name="left")
    with pytest.raises(NotImplementedError, match="poles.*waveguide ports.*subpixel_smoothing=False"):
        sim.run(n_steps=4, skip_preflight=True, subpixel_smoothing=True, compute_s_params=False)


def test_radius_pole_refusal():
    sim = _pole_scene("board", depth=.008)
    sim.add_port((.004, .004, 0.), "ez", extent=.008, radius=5e-5)
    with pytest.raises(NotImplementedError, match="wire-port radius.*radius=None"):
        sim.forward(n_steps=4, skip_preflight=True, subpixel_smoothing=True)


@pytest.mark.parametrize("graded", [False, True])
def test_lorentz_repeated_frequency(graded):
    """Two equal frequencies contribute the sum of their strengths, including on the normal edges."""
    def solve(strengths, entry):
        widths = dict(dx_profile=np.r_[1.1, .9, np.ones(6)] * .001) if graded else {}
        poles = [rfx.LorentzPole(8e10, 1e10, strength) for strength in strengths]
        sim = _layer(dict(lorentz_poles=poles), .0043, **widths)
        sim.add_source((.002, .004, .004), "ex", amplitude_kind="field", waveform=rfx.GaussianPulse(f0=8e9))
        sim.add_probe((.004, .004, .004), "ex")
        return np.asarray(getattr(sim, entry)(n_steps=64, skip_preflight=True, subpixel_smoothing=True).time_series)
    ref = solve([3e21], "run")
    assert np.max(np.abs(ref)) > 0
    np.testing.assert_array_equal(ref, solve([3e21], "forward"))
    np.testing.assert_allclose(ref, solve([1e21, 2e21], "forward"), atol=1e-5 * np.max(np.abs(ref)), rtol=0.)


def test_edge_passivity_refusal():
    """Check the edge builder independently of the earlier whole-cell stability check."""
    sim = _pole_scene("active")
    grid = sim._build_grid()
    pairs = [(sim._geometry[0].shape, 3.)]
    with pytest.raises(NotImplementedError, match="passive poles.*board.*subpixel_smoothing=False"):
        dielectric_edges(sim, grid, None, pairs, (0.,), True)


@pytest.mark.parametrize("graded", [False, True])
def test_a_traced_face_is_refused(graded):
    """The derivative with respect to a drawn dimension is no part of this rule."""
    with pytest.raises((NotImplementedError, ValueError), match="traced.*board.*Use subpixel_smoothing=False"):
        jax.grad(lambda x: jnp.sum(_pole_scene("plain", depth=x, graded=graded).forward(
            n_steps=4, skip_preflight=True, subpixel_smoothing=True).time_series))(.0043)


@pytest.mark.parametrize("poles", [False, True])
def test_edge_courant(poles):
    sim = _layer(dict(debye_poles=[rfx.DebyePole(1., 1e-11)]) if poles else {})
    sim.add_material("fast", eps_r=.1)
    for x, name in ((.00425, "fast"), (.00449, "vacuum")):
        sim.add(rfx.Box((x, 0., 0.), (.008,)*3), material=name)
    with pytest.raises(ValueError, match="cell Courant limit"):
        sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=True)


@pytest.mark.parametrize("wall", ["pec", "cpml"])
def test_edge_storage_is_not_a_cell(wall):
    sim = _layer(dict(debye_poles=[rfx.DebyePole(1., 1e-11)]), .010,
                 boundary=dict(x=wall, y="pec", z="pec"), cpml_layers=5)
    sim.add(rfx.Box((0.,)*3, (.00775, .008, .008)), material="vacuum")
    with pytest.raises(NotImplementedError, match="board.*no cell"):
        _edges(sim)


def _echo_layer(poles, face, band, smooth=True, **mesh):
    sim = _layer(poles, face, **mesh)
    sim.add_dft_plane_probe(axis="x", coordinate=.004, component="ex", name="read", freqs=jnp.array(band))
    return sim.forward(n_steps=2, skip_preflight=True, subpixel_smoothing=smooth).settling_echo_bound


def test_edge_debye_echo():
    """The normal edge of a layer that ends 0.4 cell short, whose conductivity is a slow Debye row there."""
    bound = _echo_layer(dict(sigma=.1, debye_poles=[rfx.DebyePole(1., 1e-11)]), .0046, [8e9, 12e9])
    w = 2*np.pi*8e9
    layer = 2 + 1/(1 + 1j*w*1e-11) + .1/(1j*w*EPS_0)
    assert abs(layer)**.5 < float(bound["n_max"]) < 1.05*(2 + 1/abs(1 + 1j*w*1e-11) + .1/(w*EPS_0))**.5


@pytest.mark.parametrize("delta", [0., 2*np.pi*5e6])
def test_edge_shifted_resonance(delta):
    w = 2*np.pi*6e9
    mat = dict(lorentz_poles=[rfx.LorentzPole(w, delta, 4*w*w)])

    def run():
        return _echo_layer(mat, .00425, [9e9, 11e9], dx_profile=np.r_[.0011, .0009, np.full(6, .001)])

    if not delta:
        with pytest.raises(ValueError, match="undamped Lorentz resonance"):
            run()
    else:
        resonance = w*np.sqrt(1 + 12/7)
        eps = 2 + 4*w*w/(w*w - resonance**2 + 2j*delta*resonance)
        assert float(run()["n_max"]) >= np.sqrt(abs(1/(.75 + .25/eps)))


@pytest.mark.parametrize("poles", [False, True])
def test_edge_conductivity_echo(poles):
    band = [1e9, 2e9]
    mat = dict(sigma=.5, debye_poles=[rfx.DebyePole(.1, 1e-11)] if poles else [])
    bound = _echo_layer(mat, .004, band)
    assert float(bound["n_max"]) >= np.sqrt(abs(2 + .5/(2j*np.pi*band[0]*EPS_0)))


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("gap", [0., 1e-9, 1e-7, 1e-5])
def test_edge_conductivity_beside_a_mesh_plane(gap, graded):
    """However close a cut face comes to a plane, the delay stays that of the layer without smoothing."""
    mat = dict(sigma=.02, debye_poles=[rfx.DebyePole(1., 1e-11), rfx.DebyePole(.1, 1e-10)])
    mesh = dict(dx_profile=np.r_[.0011, .0009, np.full(6, .001)]) if graded else {}
    cut, whole = (_echo_layer(mat, .007 - gap, [8e9, 10e9], smooth=smooth, **mesh) for smooth in (True, False))
    assert .95 * float(whole["tau_max"]) < float(cut["tau_max"]) < 1.001 * float(whole["tau_max"])


@pytest.mark.parametrize("poles", [dict(debye_poles=[rfx.DebyePole(1., 1e-11)], sigma=.1),
                                   dict(lorentz_poles=[rfx.LorentzPole(1e11, 1e9, 1e22)])])
@pytest.mark.parametrize("graded", [False, True])
def test_a_layer_within_the_face_tolerance_reaches_the_absorber(poles, graded):
    """The last edge before the absorber and the pad are those of a layer drawn to the domain face."""
    mesh = dict(dx_profile=np.r_[.001, .0011, .0009, np.full(5, .001)]) if graded else {}

    def edges(gap):
        found = _edges(_layer(poles, .008 - gap, boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=5, eps=4.,
                              **mesh))
        return jax.tree.leaves((found.diagonal, found.sigma, found.poles))

    for near, drawn in zip(edges(1e-8), edges(0.), strict=True):
        np.testing.assert_array_equal(near, drawn)


def _thin_patch(sim, low, high, cover):
    sim.add_material("film", eps_r=1., debye_poles=[rfx.DebyePole(50., 1e-11)])
    sim.add(rfx.Box(low, high), material="film")
    sim.add(rfx.Box(low, cover), material="vacuum")


def test_edge_current_outside_monitor():
    sim = rfx.Simulation(freq_max=12e9, dx=.001, domain=(.012, .012, .016), boundary="cpml", cpml_layers=5)
    _thin_patch(sim, (.002, .002, .009), (.010, .010, .0114), (.010, .010, .011))
    sim.add(rfx.Box((.003,)*3, (.005,)*3), material="film")
    sim.add_current_moment_monitor((.001,)*3, (.011, .011, .009), .003, [3e9])
    with pytest.raises(NotImplementedError, match="dispersive"):
        sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=True)


def test_edge_wire_reference_plane():
    sim = rfx.Simulation(freq_max=6e9, dx=.001, domain=(.036, .010, .006), boundary="pec", snap="declared")
    sim.add(rfx.Box((.003, .003, .003), (.033, .007, .003)), material="pec")
    _thin_patch(sim, (.006, .003, 0.), (.0084, .007, .002), (.008, .007, .002))
    sim.add(rfx.Box((.016, .003, 0.), (.018, .007, .002)), material="film")
    for x, way in ((.004, "-x"), (.032, "+x")):
        sim.add_port((x, .005, 0.), "ez", extent=.003, direction=way, impedance=75., reference_plane_cells=5,
                     waveform=rfx.GaussianPulse(f0=4e9, bandwidth=.85))
    with pytest.raises(ValueError, match="dispersive medium"):
        sim.run(n_steps=8, skip_preflight=True, subpixel_smoothing=True, s_param_freqs=np.array([4e9]))


@pytest.mark.parametrize("gap,poles,other", [
    (0., [rfx.DebyePole(8., 1e-11)], None), (.0008, [rfx.DebyePole(8., 1e-11)], "dispersive medium that differs"),
    (0., [], None), (.0008, [], "permittivity")])
def test_edge_wire_reference_plane_reads_the_medium(gap, poles, other):
    """A gap under one cell leaves poles on every edge of the line, but weaker ones."""
    sim = rfx.Simulation(freq_max=6e9, dx=.001, domain=(.036, .010, .006), boundary="pec", snap="declared")
    sim.add(rfx.Box((.003, .003, .003), (.033, .007, .003)), material="pec")
    sim.add_material("board", eps_r=1. if poles else 2., debye_poles=poles)
    sim.add(rfx.Box((.001, 0., 0.), (.035, .010, .003)), material="board")
    if gap:
        sim.add(rfx.Box((.0075 - gap/2, 0., 0.), (.0075 + gap/2, .010, .003)), material="vacuum")
    for x, way in ((.004, "-x"), (.032, "+x")):
        sim.add_port((x, .005, 0.), "ez", extent=.003, direction=way, impedance=75., reference_plane_cells=5,
                     waveform=rfx.GaussianPulse(f0=4e9, bandwidth=.85))

    def run():
        return sim.run(n_steps=8 if other else 800, skip_preflight=True, subpixel_smoothing=True,
                       s_param_freqs=np.array([4e9]))

    if other:
        with pytest.raises(ValueError, match=other):
            run()
    else:
        assert run().s_params.shape == (2, 2, 1)


def test_a_sharp_resonance_at_the_end_of_the_band_enters_the_echo_bound():
    """The time step rings a resonance of 10 GHz 0.06 % above it, and the read band starts there."""
    w = 2*np.pi*1e10
    sim = _layer(dict(lorentz_poles=[rfx.LorentzPole(w, 1e6, w*w)]), .004)
    dt = float(sim._build_grid().dt)
    sim.add_dft_plane_probe(axis="x", coordinate=.002, component="ez", name="read",
                            freqs=jnp.array([np.arcsin(dt*w/2)/(np.pi*dt), 1.1e10]))
    bound = sim.forward(n_steps=2, skip_preflight=True, subpixel_smoothing=True).settling_echo_bound
    assert 170. < float(bound["n_max"]) < 185.


def test_two_names_of_one_material_are_one_medium():
    """The top of the layer is cut, and its two halves meet on a mesh plane with their poles split another way."""
    def solve(second):
        sim = rfx.Simulation(freq_max=12e9, dx=.001, domain=(.010, .004, .006), boundary="pec")
        sim.add_material("a", eps_r=2., debye_poles=[rfx.DebyePole(3., 1e-11)])
        sim.add_material("b", eps_r=2., debye_poles=[rfx.DebyePole(1., 1e-11), rfx.DebyePole(2., 1e-11)])
        for lo, hi, name in ((0., .005, "a"), (.005, .010, second)):
            sim.add(rfx.Box((lo, 0., 0.), (hi, .004, .0026)), material=name)
        sim.add_source((.002, .002, .004), "ez", amplitude_kind="current")
        sim.add_probe((.008, .002, .002), "ez")
        return np.asarray(sim.run(n_steps=400, skip_preflight=True, subpixel_smoothing=True).time_series)
    one, two = solve("a"), solve("b")
    np.testing.assert_allclose(two, one, atol=1e-6 * np.max(np.abs(one)), rtol=0.)


def test_edge_oscillator_margin():
    h = 1/1024
    sim = rfx.Simulation(freq_max=12e9, dx=h, domain=(4*h,)*3, boundary=dict.fromkeys("xyz", "periodic"))
    k = 4*(1.25 - .9801)*(1 - 1e-8)/sim._build_grid().dt**2
    sim.add_material("plasma", eps_r=1.25, lorentz_poles=[rfx.LorentzPole(0., 0., k)])
    sim.add(rfx.Box((0.,)*3, (4*h,)*3), material="plasma")
    sim.add_source((0., 0., 0.), "ez", amplitude_kind="current")
    with pytest.raises(NotImplementedError, match="Lorentz time step"):
        sim.run(n_steps=2, skip_preflight=True, subpixel_smoothing=True)


def test_a_low_permeability_elsewhere_leaves_a_lorentz_layer_its_step():
    """The index is 1 in every cell, so the cells need no shorter step, and no face is cut."""
    sim = _stack([(0., 4., 4., .25)])
    sim.add_material("resonant", eps_r=2., lorentz_poles=[rfx.LorentzPole(2e10, 1e9, 5e19)])
    sim.add(rfx.Box((5*H, 0., 0.), (7*H, 4*H, 4*H)), material="resonant")
    plain, smooth = (np.asarray(sim.run(n_steps=400, skip_preflight=True, subpixel_smoothing=on).time_series)
                     for on in (False, True))
    np.testing.assert_allclose(smooth, plain, atol=1e-5 * np.max(np.abs(plain)), rtol=0.)


@pytest.mark.parametrize("d,faces", [(1e-3, (0, 7, 9)), (1e-4, (0, 2, 5))])
def test_a_stack_drawn_on_mesh_planes_is_not_cut(d, faces):
    """These faces miss their mesh planes by the rounding of a double."""
    sim = rfx.Simulation(freq_max=2e10, dx=d, domain=(4*d, 4*d, 12*d), boundary="pec")
    for name, eps, pole, lo, hi in (("core", 4.2, rfx.DebyePole(.3, 1e-11), *faces[:2]),
                                    ("prepreg", 3., rfx.DebyePole(.2, 2e-11), *faces[1:])):
        sim.add_material(name, eps_r=eps, debye_poles=[pole])
        sim.add(rfx.Box((0., 0., lo*d), (4*d, 4*d, hi*d)), material=name)
    sim.add_source((2*d, 2*d, 2*d), "ex", amplitude_kind="current")
    sim.add_probe((2*d, 2*d, 3*d), "ex")
    plain, smooth = (np.asarray(sim.run(n_steps=200, skip_preflight=True, subpixel_smoothing=on).time_series)
                     for on in (False, True))
    np.testing.assert_allclose(smooth, plain, atol=1e-5 * np.max(np.abs(plain)), rtol=0.)


H = 1/1024


def _stack(bodies, transverse=((0., 4.), (0., 4.)), **boundary):
    sim = rfx.Simulation(freq_max=4e10, dx=H, domain=(8*H, 4*H, 4*H),
                         boundary=dict(dict(x="pec", y="periodic", z="periodic"), **boundary))
    for i, (lo, hi, eps, mu) in enumerate(bodies):
        sim.add_material(f"m{i}", eps_r=eps, mu_r=mu)
        (y0, y1), (z0, z1) = transverse
        sim.add(rfx.Box((lo*H, y0*H, z0*H), (hi*H, y1*H, z1*H)), material=f"m{i}")
    sim.add_source((2*H, 2*H, 2*H), "ez", amplitude_kind="current",
                   waveform=rfx.GaussianPulse(f0=2.5e10, bandwidth=1.2))
    sim.add_probe((2*H, 2*H, 2*H), "ez")
    return sim


@pytest.mark.parametrize("compiled", [False, True])
def test_a_cut_magnetic_stack_that_grows_is_refused(compiled):
    """The high H face of the thin layer's cell holds almost no magnetic material. At the ordinary step this grows."""
    sim = _stack([(0., 2.55, .4, 4.), (2.55, 3.55, .75, 1.), (3.55, 8., 4., 1.)])

    def solve(amplitude):
        return sim.forward(n_steps=2, skip_preflight=True, subpixel_smoothing=True).time_series * amplitude
    with pytest.raises(Exception, match="cell Courant limit"):
        jax.block_until_ready((jax.jit(solve) if compiled else solve)(1.))


@pytest.mark.parametrize("bodies,transverse,boundary", [
    ([(1.3, 4.6, 12., 6.), (4.6, 6.2, 1., 3.)], ((0., 4.), (0., 4.)), {}),
    ([(1.3, 4.6, 12., 6.)], ((.7, 2.4), (.4, 4.)), dict(y="pmc", z="pec")),
    ([(0., 3.4, .6, 2.)], ((0., 4.), (0., 4.)), {})])
def test_a_stable_cut_magnetic_model_runs(bodies, transverse, boundary):
    """Without a permittivity or permeability below 1, or with an index a little above 1, the ordinary step does."""
    trace = np.abs(np.asarray(_stack(bodies, transverse, **boundary).run(
        n_steps=2000, skip_preflight=True, subpixel_smoothing=True).time_series))
    assert np.max(trace[-500:]) <= np.max(trace[:1000])


@pytest.mark.parametrize("trace", [lambda f: f, jax.jit, lambda f: lambda a: jax.jit(jax.vmap(f))(jnp.array([a, 1.2]))],
                         ids=["plain", "jit", "jit(vmap)"])
def test_a_traced_permeability_elsewhere_keeps_the_refusal(trace):
    """The compiled check once overflowed on two budgets of 1e23 and let this model run to NaN."""
    def solve(mu):
        return _stack([(1.3, 2.6, .4, 2.), (6., 7., 2., mu)]).forward(
            n_steps=2, skip_preflight=True, subpixel_smoothing=True).time_series
    with pytest.raises(Exception, match="cell Courant limit"):
        jax.block_until_ready(trace(solve)(1.5))
    jax.effects_barrier()


@pytest.mark.parametrize("mode,component", [("2d_tez", "ey"), ("2d_tmz", "ez")])
@pytest.mark.parametrize("sides", [dict(x="pec", y="periodic", z="periodic"), "cpml"], ids=["periodic", "absorbing"])
def test_a_cut_magnetic_layer_runs_in_two_dimensions(mode, component, sides):
    sim = rfx.Simulation(freq_max=2e10, dx=H, domain=(8*H, 4*H, H), boundary=sides, mode=mode)
    sim.add_material("m", eps_r=4., mu_r=2.)
    sim.add(rfx.Box((1.3*H, 0., 0.), (4.6*H, 4*H, H)), material="m")
    sim.add_source((2*H, 2*H, 0.), component, amplitude_kind="current",
                   waveform=rfx.GaussianPulse(f0=1e10, bandwidth=1.2))
    sim.add_probe((3*H, 2*H, 0.), component)
    traces = [np.asarray(call(n_steps=1500, skip_preflight=True, subpixel_smoothing=True).time_series)
              for call in (sim.run, sim.forward)]
    assert 0. < np.max(np.abs(traces[0][-300:])) <= np.max(np.abs(traces[0]))
    np.testing.assert_allclose(traces[1], traces[0], atol=1e-5 * np.max(np.abs(traces[0])), rtol=0.)


@pytest.mark.parametrize("empty_first", [False, True])
def test_a_pole_of_no_strength_makes_no_mixture(empty_first):
    """Two halves of one Debye layer, one of them with a Lorentz pole of strength 0, in either order."""
    debye, empty = [rfx.DebyePole(1., 1e-11)], [rfx.LorentzPole(2*np.pi*1e10, 1e9, 0.)]
    halves = [dict(debye_poles=debye), dict(debye_poles=debye, lorentz_poles=empty)]
    traces = []
    for parts in ([halves[0]] * 2, halves[::-1] if empty_first else halves):
        sim = rfx.Simulation(freq_max=2e10, dx=H, domain=(8*H, 4*H, 4*H),
                             boundary=dict(x="pec", y="periodic", z="periodic"))
        for i, (mat, (lo, hi)) in enumerate(zip(parts, ((1.3, 3.), (3., 4.6)))):
            sim.add_material(f"m{i}", eps_r=4., **mat)
            sim.add(rfx.Box((lo*H, 0., 0.), (hi*H, 4*H, 4*H)), material=f"m{i}")
        sim.add_source((2*H, 2*H, 2*H), "ex", amplitude_kind="current")
        sim.add_probe((5*H, 2*H, 2*H), "ex")
        traces.append(np.asarray(sim.run(n_steps=100, skip_preflight=True, subpixel_smoothing=True).time_series))
    np.testing.assert_allclose(traces[1], traces[0], atol=1e-6 * np.max(np.abs(traces[0])), rtol=0.)


def test_edge_pad_overdraw():
    mat = dict(lorentz_poles=[rfx.LorentzPole(0., 0., (2*np.pi*15e9)**2)])
    sim = _layer(mat, .011, boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=5)
    warning = sim.preflight().by_code("dispersive_pole_at_absorber_face")
    assert "overdraw itself puts pole cells in the pad" in str(warning[0])
    with pytest.raises(NotImplementedError, match="board.*absorbing pad.*domain"):
        _edges(sim)
