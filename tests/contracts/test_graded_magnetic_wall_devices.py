"""A graded mesh with a magnetic wall gives one device's result on several.

A PMC face is the odd image of the tangential H in the E curl. On x slabs only the
slab that holds the face takes the image, at the face's own row: an alignment pad may
follow that row, and every other slab's end is a seam.

Each scene runs on one device, the reference, and on two and three. Bars: 9 float32 ULP
of the peak for the fields at the last step and the point records (E against E, H against
H); with poles 1.2e-7 of the running sum of the peak field, which the probes beside the
source record; 1e-4 of the peak for sums over the record; 1e-4 of the largest entry for a
gradient.
"""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import (Box, DebyePole, GaussianPulse, PolylineWire, Simulation, SnapshotSpec,
                 lorentz_pole)
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core import yee
from rfx.model.graded_admission import NominalProfile
from tests._multi_device_scene import host_devices

pytestmark = pytest.mark.distributed
MM = 1e-3
WIDTHS = {
    'x': np.array([1., 1., .9, .85, .9, 1., 1.1, 1.15, 1.05, .95, .9, 1., 1.1, 1.05, 1., 1.]) * MM,
    'y': np.array([1., .9, .85, .95, 1.05, 1.1, 1.05, .95, 1., 1.]) * MM,
    'z': np.array([1., 1.1, 1.05, .95, .9, .85, .95, 1.05, 1.]) * MM,
}
FREQS = jnp.asarray([6e9, 12e9])
STEPS = 60
FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')
POLES = {
    'debye': dict(debye_poles=[DebyePole(2., 2e-11)]),
    'lorentz': dict(lorentz_poles=[lorentz_pole(2., 2 * np.pi * 9e9, 1e9)]),
    'both': dict(debye_poles=[DebyePole(1., 2e-11)],
                 lorentz_poles=[lorentz_pole(1.5, 2 * np.pi * 9e9, 1e9)]),
}


def scene(face, content='metal', *, other='pec', graded='xyz'):
    """A lossy dielectric block reaching the magnetic wall ``face`` and crossing the slab seams."""
    size = {a: float(WIDTHS[a].sum()) for a in 'xyz'}
    axis, side = 'xyz'.index(face[0]), face[2:]
    spec = {a: Boundary(other, other) for a in 'xyz'}
    spec[face[0]] = Boundary('pmc', other) if side == 'lo' else Boundary(other, 'pmc')
    sim = Simulation(freq_max=15e9, domain=tuple(size.values()), dx=MM, snap='declared',
                     boundary=BoundarySpec(**spec), cpml_layers=3 if other == 'cpml' else 0,
                     **{f'd{a}_profile': WIDTHS[a] for a in graded})

    def box(lo, hi):
        lo, hi = list(lo), list(hi)
        (lo if side == 'lo' else hi)[axis] = 0. if side == 'lo' else size[face[0]]
        return Box(tuple(lo), tuple(hi))

    sim.add_material('block', eps_r=3., sigma=.05, **POLES.get(content, {}))
    sim.add(box((2 * MM, 2 * MM, 2 * MM), (12 * MM, 7 * MM, 6 * MM)), material='block')
    plate = box((9 * MM, 5 * MM, 3 * MM), (13 * MM, 8 * MM, 3 * MM))
    if content in ('sheet', 'film'):
        sim.add_thin_conductor(plate, sigma_bulk=2e3, thickness=1e-5,
                               **({'surface_impedance_f0': 9e9} if content == 'sheet' else {}))
    else:
        sim.add(plate, material='pec')
    if content == 'wire':
        sim.add(PolylineWire(((6 * MM, 3 * MM, 7 * MM), (10 * MM, 3 * MM, 7 * MM)), radius=.05 * MM),
                material='pec')
    pulse = GaussianPulse(f0=8e9, bandwidth=.8)
    if content == 'port':
        sim.add_port((4 * MM, 4 * MM, 4 * MM), 'ez', impedance=50., waveform=pulse)
    else:
        sim.add_source((4 * MM, 4 * MM, 4 * MM), 'ez', waveform=pulse, amplitude_kind='current')
    wall = [4 * MM, 3 * MM, 5 * MM]
    wall[axis] = 0. if side == 'lo' else size[face[0]]
    tangential = 'xyz'[(axis + 1) % 3]
    for position, component in (((5 * MM, 4 * MM, 4 * MM), 'ez'), (tuple(wall), 'e' + tangential),
                                ((11 * MM, 3 * MM, 6 * MM), 'ey'), ((9 * MM, 6 * MM, 5 * MM), 'hy'),
                                (tuple(wall), 'h' + tangential), ((4 * MM, 4 * MM, 4 * MM), 'hy')):
        sim.add_probe(position, component)
    if content == 'records':
        for normal, at in (('x', 8 * MM), ('y', 6 * MM), ('z', 5 * MM)):
            sim.add_dft_plane_probe(axis=normal, coordinate=at, component='ez', freqs=FREQS)
            sim.add_flux_monitor(axis=normal, coordinate=at, freqs=FREQS)
    return sim


def solve(sim, count, entry='run', **options):
    options = dict(n_steps=STEPS, skip_preflight=True, **options)
    if count > 1:
        options['devices'] = host_devices(count)
        if entry == 'forward':
            options['distributed'] = True
    if entry == 'run':
        options['compute_s_params'] = False
    return jax.block_until_ready(getattr(sim, entry)(**options))


def spread(many, one):
    a, b = np.asarray(many), np.asarray(one)
    assert a.shape == b.shape
    peak = float(np.max(np.abs(b)))
    assert peak > 0 and np.isfinite(a).all()
    return float(np.max(np.abs(a - b))), peak


def differences(sim, many, one, poles=False):
    """Every compared quantity as a share of its bar."""
    kinds = np.array([p.component[0] for p in sim._probes])
    rows = {}
    for kind in 'eh':
        a, b = (np.asarray(r.time_series)[:, kinds == kind] for r in (many, one))
        gap, peak = np.max(np.abs(a - b), axis=1), np.max(np.abs(b), axis=1)
        assert peak.max() > 0 and np.isfinite(a).all()
        law = 1.2e-7 * np.cumsum(peak)
        ulp = 9 * float(np.spacing(np.float32(peak.max())))
        bar = np.maximum(law, np.finfo(np.float32).tiny) if poles else ulp
        rows[f'{kind} record'] = float(np.max(gap / bar))
        rows[f'{kind} record, ULP'] = float(gap.max() / (ulp / 9))
        if one.state is not None and many.state is not None:
            pairs = [spread(getattr(many.state, kind + c), getattr(one.state, kind + c)) for c in 'xyz']
            scale = max(p for _, p in pairs)
            limit = law[-1] if poles else 9 * float(np.spacing(np.float32(scale)))
            rows[f'{kind} field'] = max(g for g, _ in pairs) / limit
    return rows


def sums(many, one):
    rows = {}
    for name in one.dft_planes:
        rows[f'plane {name}'] = spread(many.dft_planes[name].accumulator, one.dft_planes[name].accumulator)
    for name in one.flux_monitors:
        for part in ('e1_dft', 'e2_dft', 'h1_dft', 'h2_dft'):
            rows[f'flux {name} {part}'] = spread(getattr(many.flux_monitors[name], part),
                                                 getattr(one.flux_monitors[name], part))
    return {name: gap / (1e-4 * peak) for name, (gap, peak) in rows.items()}


def judge(rows, **label):
    target = os.environ.get('RFX_MAGNETIC_WALL_REPORT')
    if target:
        with open(target, 'a') as stream:
            stream.write(json.dumps(dict(label, rows=rows), default=float) + '\n')
    late = {k: v for k, v in rows.items() if not k.endswith('ULP') and not v <= 1.}
    assert not late, late


@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('face,graded', [(f, f[0]) for f in FACES] + [('x_lo', 'z'), ('x_hi', 'xyz')])
def test_fields_beside_a_magnetic_wall(face, graded, count):
    sim = scene(face, graded=graded)
    judge(differences(sim, solve(sim, count), solve(sim, 1)), face=face, graded=graded, count=count)


@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('face,content', [('x_lo', 'debye'), ('x_hi', 'lorentz'), ('x_lo', 'both'),
                                          ('y_hi', 'debye'), ('z_lo', 'lorentz')])
def test_poles_beside_a_magnetic_wall(face, content, count):
    sim = scene(face, content)
    judge(differences(sim, solve(sim, count), solve(sim, 1), poles=True),
          face=face, content=content, count=count)


@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('face,content', [('x_lo', 'sheet'), ('x_hi', 'sheet'), ('y_lo', 'sheet'),
                                          ('x_lo', 'film'), ('x_hi', 'port'), ('z_hi', 'port'),
                                          ('x_lo', 'wire')])
def test_sheets_wires_and_ports_beside_a_magnetic_wall(face, content, count):
    sim = scene(face, content)
    judge(differences(sim, solve(sim, count), solve(sim, 1)), face=face, content=content, count=count)


@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('face,content', [('x_lo', 'metal'), ('x_hi', 'debye'), ('y_lo', 'sheet'),
                                          ('z_lo', 'metal')])
def test_an_open_model_with_a_magnetic_wall(face, content, count):
    sim = scene(face, content, other='cpml')
    judge(differences(sim, solve(sim, count), solve(sim, 1), poles=content in POLES),
          face=face, content=content, other='cpml', count=count)


@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('face', ['x_lo', 'x_hi', 'y_lo'])
def test_records_beside_a_magnetic_wall(face, count):
    sim = scene(face, 'records', other='cpml')
    snapshot = SnapshotSpec(interval=20, components=('ez', 'hy'))
    one, many = (solve(sim, n, snapshot=snapshot) for n in (1, count))
    rows = differences(sim, many, one) | sums(many, one)
    for name in one.snapshots:
        gap, peak = spread(many.snapshots[name], one.snapshots[name])
        rows[f'snapshot {name}'] = gap / (9 * float(np.spacing(np.float32(peak))))
    judge(rows, face=face, content='records', count=count)


@pytest.mark.parametrize('face,content', [('x_lo', 'metal'), ('x_hi', 'both')])
def test_forward_steps_as_run_does(face, content):
    sim = scene(face, content)
    np.testing.assert_array_equal(np.asarray(solve(sim, 2, 'forward').time_series),
                                  np.asarray(solve(sim, 2).time_series))


@pytest.mark.parametrize('face,other', [('x_lo', 'pec'), ('x_hi', 'cpml'), ('y_lo', 'pec')])
def test_permittivity_gradient_beside_a_magnetic_wall(face, other):
    sim = scene(face, 'port', other=other)
    grid = sim._build_nonuniform_grid()
    eps = jnp.asarray(sim._assemble_materials_nu(grid, pec_sheets=[], pec_wires=[])[0].eps_r)

    def gradient(count):
        def objective(e):
            return jnp.sum(solve(sim, count, 'forward', eps_override=e, checkpoint=False).time_series[:, 1] ** 2)
        return jax.grad(objective)(eps)

    gap, peak = spread(gradient(2), gradient(1))
    judge({'eps gradient': gap / (1e-4 * peak)}, face=face, other=other)


@pytest.mark.parametrize('face', ['x_lo', 'x_hi'])
def test_width_gradient_beside_a_magnetic_wall(face):
    cells = WIDTHS['x']
    widths = jnp.asarray(cells, jnp.float32)

    def gradient(count):
        def objective(inner):
            sim = Simulation(freq_max=15e9, domain=(float(cells.sum()), .008, .008), dx=MM, dt=1.2e-12,
                             dt_min_cell=.8 * MM, dx_profile=widths.at[4:12].set(inner), cpml_layers=0,
                             nominal_profiles={'x': NominalProfile(cells, (4, 12))},
                             boundary=BoundarySpec(x=Boundary('pmc', 'pec') if face == 'x_lo' else
                                                   Boundary('pec', 'pmc'), y='pec', z='pec'))
            sim.add_source((float(cells[:3].sum()), 4 * MM, 4 * MM), 'ez', amplitude_kind='field',
                           waveform=GaussianPulse(f0=8e9, bandwidth=.8))
            sim.add_probe((float(cells[:13].sum()), 4 * MM, 4 * MM), 'ez')
            return jnp.sum(solve(sim, count, 'forward').time_series ** 2)
        return jax.grad(objective)(widths[4:12])

    gap, peak = spread(gradient(2), gradient(1))
    judge({'width gradient': gap / (1e-4 * peak)}, face=face)


def half_strip():
    """Half of a 1.2 mm strip on a 0.8 mm substrate, cut along its middle by a magnetic wall."""
    sim = Simulation(snap='declared', freq_max=20e9, domain=(.012, .004, .0032), dx=.0002, cpml_layers=8,
                     dz_profile=np.r_[np.full(4, .0002), np.full(4, .00018), np.full(8, .00021)],
                     boundary=BoundarySpec(x='cpml', y=Boundary('pmc', 'cpml'), z='cpml'))
    sim.add_material('sub', eps_r=2.2)
    sim.add(Box((0, 0, 0), (.012, .004, .0008)), material='sub')
    sim.add(Box((0, 0, 0), (.012, .004, 0)), material='pec')
    sim.add(Box((.002, 0, .0008), (.010, .0006, .0008)), material='pec')
    for index, (feed, direction) in enumerate(((.002, '+x'), (.010, '-x'))):
        sim.add_msl_port(position=(feed, 0, 0), width=.0012, height=.0008, direction=direction,
                         impedance=50., eps_r_sub=2.2, name=f'p{index + 1}', excite=index == 0,
                         n_probe_offset=12, n_probe_spacing=3, n_probes=5)
    return sim


def test_half_a_microstrip_on_two_devices():
    results = [half_strip().compute_msl_s_matrix(freqs=np.linspace(4e9, 16e9, 4), n_steps=400,
               **({} if n == 1 else {'devices': host_devices(n)})) for n in (1, 2)]
    gap, peak = spread(results[1].S, results[0].S)
    judge({'S': gap / (1e-4 * peak)}, content='microstrip')


@pytest.mark.parametrize('kind', ['lumped', 'wire'])
@pytest.mark.parametrize('face', ['x_lo', 'x_hi', 'y_lo'])
def test_port_s_beside_a_magnetic_wall(face, kind):
    """run() drives two ports in turn, the first one cell off the wall; forward() drives one port on the wall.

    S comes from the voltage and the known drive, so the port current is compared by itself.
    """
    axis, side = 'xyz'.index(face[0]), face[2:]
    size = [float(WIDTHS[a].sum()) for a in 'xyz']
    spec = {a: 'cpml' for a in 'xyz'}
    spec[face[0]] = Boundary('pmc', 'cpml') if side == 'lo' else Boundary('cpml', 'pmc')

    def model(both):
        sim = Simulation(freq_max=15e9, domain=tuple(size), dx=MM, boundary=BoundarySpec(**spec), cpml_layers=3,
                         **{f'd{a}_profile': WIDTHS[a] for a in 'xyz'})
        near = [4 * MM, 4 * MM, 3 * MM]
        wall = 0. if side == 'lo' else size[axis]
        near[axis] = abs(wall - MM) if both else wall
        extent = {'extent': 2 * MM} if kind == 'wire' else {}
        pulse = GaussianPulse(f0=8e9, bandwidth=.8)
        sim.add_port(tuple(near), 'ez', impedance=50., waveform=pulse, **extent)
        if both:
            sim.add_port((10 * MM, 6 * MM, 3 * MM), 'ez', impedance=50., waveform=pulse, **extent)
        sim.add_probe((8 * MM, 5 * MM, 4 * MM), 'ez')
        return sim

    rows = {}
    for entry in ('run', 'forward'):
        results = []
        for count in (1, 2):
            options = dict(n_steps=400, skip_preflight=True, **({'devices': host_devices(count)} if count > 1 else {}))
            if entry == 'run':
                results.append(model(True).run(compute_s_params=True, s_param_freqs=FREQS, **options))
            else:
                results.append(model(False).forward(port_s11_freqs=FREQS, **options,
                                                    **({'distributed': True} if count > 1 else {})))
        gap, peak = spread(results[1].s_params, results[0].s_params)
        rows[f'{entry} S'] = gap / (1e-4 * peak)
        if entry == 'forward':
            several, one = (getattr(r, f'{kind}_port_sparams')[0][1] for r in results[::-1])
            for name, a, b in zip(('V', 'I'), several, one):
                gap, peak = spread(a, b)
                rows[f'forward {name}'] = gap / (1e-4 * peak)
    judge(rows, face=face, content=kind)


@pytest.mark.parametrize('face,fault', [('x_lo', 'plane'), ('x_hi', 'plane'), ('x_lo', 'slab'), ('x_hi', 'slab')])
@pytest.mark.parametrize('content', ['metal', 'lorentz', 'sheet'])
def test_an_image_on_the_wrong_plane_or_slab_fails(face, fault, content, monkeypatch):
    sim = scene(face, content)
    one = solve(sim, 1)
    image = yee.h_neighbor

    def wrong(h, axis, *, frame=None, owned=None, **options):
        if frame is not None and fault == 'plane':
            frame = (frame[0] + 1, frame[1]) if face == 'x_lo' else (frame[0], frame[1] - 1)
        if owned is not None and fault == 'slab':
            owned = {**owned, face: True}
        return image(h, axis, frame=frame, owned=owned, **options)

    monkeypatch.setattr(yee, 'h_neighbor', wrong)
    with pytest.raises(AssertionError):
        judge(differences(sim, solve(sim, 2), one, poles=content == 'lorentz'), fault=fault, face=face)
