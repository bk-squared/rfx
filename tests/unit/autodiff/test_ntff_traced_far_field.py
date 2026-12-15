"""Fixed-topology face-centre NTFF gradients, DESIGN revisions 1--5."""
import itertools
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import GaussianPulse, Simulation
from rfx.antenna import _total_radiated_power
from rfx.core.jax_utils import is_tracer
from rfx.measurement._radiated_power import integrate_radiated_power
from rfx.measurement.farfield import compute_far_field, directivity

DX = .002
FREQS = np.array([2.5e9, 3e9, 3.5e9])
T = 1200
THETA = np.linspace(0., np.pi, 37)
PHI = np.linspace(0., 2*np.pi, 48, endpoint=False)
DIRECTIONS = np.deg2rad([(90, 0), (90, 180), (45, 0), (135, 0), (90, 90), (60, 180)])


def mesh(scale=1.):
    dx = DX / scale
    nominal = np.full(round(32*scale), dx)
    for lo in range(0, len(nominal)-3, 4):
        nominal[lo:lo+4] *= (1., .9, 1.1, 1.)
    return dx, nominal


def deformation(case, scale=1.):
    _dx, nominal = mesh(scale)
    alpha = np.zeros_like(nominal)
    if case == 'b':
        alpha[round(12*scale)] = 1.
    else:
        lo, hi = (16, 20) if case == 'a' else (4, 8)
        region = slice(round(lo*scale), round(hi*scale))
        alpha[region] = nominal[region] / nominal[region].sum()
    return nominal, alpha


def scene(delta, case='a', scale=1., precision='float64', planes=False):
    dx, nominal = mesh(scale)
    _, alpha = deformation(case, scale)
    xp = jnp if is_tracer(delta) else np
    profile = xp.asarray(nominal) + xp.asarray(alpha)*delta
    pad = round(4*scale)
    dt = .85 * (.85*dx) / (299792458.*np.sqrt(3))
    sim = Simulation(freq_max=6e9, domain=(32*DX, 28*DX, 28*DX), dx=dx,
                     dx_profile=profile, nominal_profiles={'x': nominal} if is_tracer(profile) else None,
                     boundary='cpml', cpml_layers=pad, dt=dt, dt_min_cell=.85*dx,
                     precision=precision)
    q = lambda n: round(n*scale)
    for zlo, zhi in ((8, 12), (16, 20)):
        sim.add_pinned_sheet(normal_axis=1, plane_index=q(16),
                             i_range=(q(16), q(20)), j_range=(q(zlo), q(zhi)))
    sim.add_port((16*DX, 16*DX, 12*DX), component='ez', extent=4*DX,
                 waveform=GaussianPulse(f0=3e9, bandwidth=.8))
    sim.add_ntff_box((12*DX, 4*DX, 4*DX), (28*DX, 24*DX, 24*DX), freqs=FREQS)
    for pos in ((12,14,14), (28,14,14), (20,4,14), (20,24,14), (20,14,4), (20,14,24)):
        sim.add_probe(tuple(v*DX for v in pos), 'ez')
    if planes:
        g = sim._build_realized_grid()
        b = __import__('rfx.measurement.farfield', fromlist=['make_ntff_box']).make_ntff_box(g, *sim._ntff)
        for index, label in ((b.i_lo-1, 'lower'), (b.i_lo, 'upper')):
            for comp in ('hy', 'hz'):
                sim.add_dft_plane_probe(axis='x', coordinate=float(g.node_of(0,index)), component=comp,
                                        freqs=FREQS, name=label+'_'+comp,
                                        region=(b.j_lo,b.j_hi+1,b.k_lo,b.k_hi+1))
    return sim


def run(delta=0., case='a', scale=1., steps=T, precision='float64', planes=False):
    sim = scene(delta, case, scale, precision, planes)
    result = sim.forward(n_steps=round(steps*scale), checkpoint=False,
                         skip_preflight=True, port_s11_freqs=FREQS)
    if not is_tracer(delta):
        assert_topology(sim, result, case, scale)
    return result


def assert_topology(sim, result, case, scale):
    g, b = result.grid, result.ntff_box
    _dx, _ = mesh(scale)
    expected = (round(12*scale)+g.pad_x_lo, round(28*scale)+g.pad_x_lo,
                round(4*scale)+g.pad_y_lo, round(24*scale)+g.pad_y_lo,
                round(4*scale)+g.pad_z_lo, round(24*scale)+g.pad_z_lo)
    assert tuple(b[:6]) == expected
    for a, (lo, hi) in enumerate(zip(b[:6:2], b[1:6:2])):
        pad_lo, pad_hi = g._axis_layout(a)[2:]
        assert lo-pad_lo >= 3 and g.shape[a]-1-pad_hi-hi >= 3
    _nominal, alpha = deformation(case, scale)
    assert not np.any(alpha[:1]) and not np.any(alpha[-1:])
    assert float(result.dt) == float(sim._dt_pin)
    for sheet in sim._thin_conductors:
        assert sheet is not None
    meta = result.wire_port_sparams[0][0]
    cells = meta.live_cells if hasattr(meta, 'live_cells') else meta[13]
    wanted = tuple((round(16*scale)+g.pad_x_lo, round(16*scale)+g.pad_y_lo, k)
                   for k in range(round(12*scale)+g.pad_z_lo, round(16*scale)+g.pad_z_lo))
    assert tuple(cells) == wanted
    for i,j,k in cells:
        assert b.i_lo < i < b.i_hi and b.j_lo < j < b.j_hi and b.k_lo < k < b.k_hi


def observables(delta, case='a', scale=1., steps=T, precision='float64', angles=(THETA,PHI)):
    r = run(delta, case, scale, steps, precision)
    ff = compute_far_field(r.ntff_data, r.ntff_box, r.grid, *angles)
    power = _total_radiated_power(ff)
    cuts = compute_far_field(r.ntff_data, r.ntff_box, r.grid,
                             DIRECTIONS[:,0], DIRECTIONS[:,1])
    idx = np.arange(6)
    fields = jnp.stack((cuts.E_theta[:,idx,idx], cuts.E_phi[:,idx,idx]))
    channels = r.wire_port_sparams[0][1]
    delivered = .5*jnp.real(channels[3]*jnp.conj(channels[1]))
    return power, fields, delivered, directivity(ff)


def plateau(differences, floor=.001):
    scale = np.max(np.abs(differences), axis=0)
    peak = float(np.max(scale))
    denominator = np.maximum(scale, floor*peak)
    denominator = np.maximum(denominator, np.finfo(float).tiny)
    errors = [float(np.max(np.abs(a-b)/denominator)) for a,b in itertools.pairwise(differences)]
    pair = next((i for i,e in enumerate(errors) if e <= .002), None)
    assert pair is not None, f'FD plateau failed: {errors}'
    return differences[pair], errors


@lru_cache(None)
def fd_and_jvp(case, scale=1., steps=T):
    with jax.enable_x64(True):
        objective = lambda d: observables(d, case, scale, steps)
        primal, tangent = jax.jvp(objective, (jnp.float64(0),), (jnp.float64(1),))
        nominal, alpha = deformation(case, scale)
        hs = nominal[alpha != 0].min()*np.array([.001,.003,.01])
        differences = []
        for h in hs:
            plus, minus = objective(float(h)), objective(float(-h))
            differences.append(tuple((np.asarray(a)-np.asarray(b))/(2*h) for a,b in zip(plus,minus)))
        refs, errors = zip(*(plateau([d[i] for d in differences]) for i in range(4)))
        return tuple(np.asarray(x) for x in primal), tuple(np.asarray(x) for x in tangent), refs, errors


@pytest.mark.parametrize('case', ['a','b','c'])
def test_ntff_fd_pattern_and_longer_record(case):
    _primal, tangent, refs, _ = fd_and_jvp(case)
    for index in (0,1):
        floor = .001 if index == 0 else 1.
        denominator = np.maximum(np.abs(refs[index]), floor*np.max(np.abs(refs[index])))
        error = np.max(np.abs(tangent[index]-refs[index])/np.maximum(denominator,1e-100))
        assert error <= .01, (case,index,error)
    with jax.enable_x64(True):
        _, longer = jax.jvp(lambda d: observables(d,case,steps=round(1.5*T)),
                            (jnp.float64(0),),(jnp.float64(1),))
    for index in (0,1,2):
        error = np.max(np.abs(tangent[index]-longer[index]))/np.max(np.abs(tangent[index]))
        assert error <= .01, (case,'longer-record',index,error)


def test_ntff_finer_mesh_power_balance_derivative():
    with jax.enable_x64(True):
        _, tangent = jax.jvp(lambda d: observables(d, case='a', scale=1.5),
                             (jnp.float64(0),), (jnp.float64(1),))
        balance = np.max(np.abs(tangent[0]-tangent[2]))/np.max(np.abs(tangent[2]))
        assert balance <= .02, ('finer-mesh power-balance derivative', balance)


def test_ntff_grad_jvp_contraction():
    with jax.enable_x64(True):
        loss = lambda d: jnp.sum(observables(d)[0])
        _, jvp = jax.jvp(loss,(jnp.float64(0),),(jnp.float64(1),))
        grad = jax.grad(loss)(jnp.float64(0))
        np.testing.assert_allclose(grad,jvp,rtol=1e-6,atol=0)


def test_ntff_jvp_cross_trace_plain_jit_vmap_remat():
    with jax.enable_x64(False):
        objective = lambda d: observables(d,precision='float32')[:2]
        tangent = lambda d: jax.jvp(objective,(d,),(jnp.float32(1),))
        values = jnp.asarray([0.,1e-6],dtype=jnp.float32)
        batched = jax.vmap(tangent)(values)
        for i,d in enumerate(values):
            plain = tangent(d)
            for alternate in (jax.jit(tangent)(d),jax.checkpoint(tangent)(d),jax.tree.map(lambda x, i=i:x[i],batched)):
                for a,b in zip(jax.tree.leaves(plain),jax.tree.leaves(alternate)):
                    error = np.max(np.abs(np.asarray(a)-np.asarray(b)))
                    assert error <= 1e-4*np.max(np.abs(a))


def test_ntff_nonuniform_theta_gradient_rule():
    theta = np.array([.015,.08,.3,.8,1.4,1.9,2.4,2.9,3.08,np.pi-.015])
    phi = np.linspace(0,2*np.pi,24,endpoint=False)
    base = np.arange(2*len(theta)*len(phi),dtype=float).reshape(2,len(theta),len(phi))+1
    with jax.enable_x64(True):
        concrete = integrate_radiated_power(base,theta,phi)
        value, derivative = jax.jvp(lambda x:integrate_radiated_power(x*jnp.asarray(base),theta,phi),
                                    (jnp.float64(1),),(jnp.float64(1),))
        np.testing.assert_allclose(value,concrete,rtol=1e-12)
        h=.003
        fd=(integrate_radiated_power((1+h)*base,theta,phi)-integrate_radiated_power((1-h)*base,theta,phi))/(2*h)
        np.testing.assert_allclose(derivative,fd,rtol=.01)


def test_surface_export_refuses_traced_profile_before_host_conversion():
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.measurement.farfield import NTFFBox, init_ntff_data
    from rfx.measurement.ntff_surface import export_ntff_surface
    from rfx.nonuniform import make_nonuniform_grid

    def objective(delta):
        nominal = np.full(16, .001)
        grid = make_nonuniform_grid(
            (.016, .016), dx=.001, cpml_layers=3,
            dx_profile=jnp.asarray(nominal).at[7].add(delta),
            dz_profile=nominal, nominal_profiles={"x": nominal},
            dt=1e-12, dt_min_cell=.0008)
        box = NTFFBox.from_grid(
            grid, i_lo=5, i_hi=10, j_lo=5, j_hi=10, k_lo=5, k_hi=10,
            freqs=np.array([10e9]))
        return export_ntff_surface(init_ntff_data(box), box, grid,
                                   dt=1e-12, n_steps=1).areas.sum()

    with pytest.raises(TracedStructureRefusal,
                       match="ntff-surface:traced-graded-axis:.*concrete profile"):
        jax.jvp(objective, (jnp.float32(0),), (jnp.float32(1),))
