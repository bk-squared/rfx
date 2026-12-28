"""A value that one device refuses inside jax.jit is refused on several, in the same words."""
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation, Sphere
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole
from rfx.materials.relative_strength import RelativeStrength
from tests._multi_device_scene import host_devices

pytestmark = pytest.mark.distributed
WIDTHS = np.array([1., 1., 1.1, 1., .9, 1., 1., 1.1, 1., .9, 1., 1.]) * 1e-3
BLOCK = Box((.004, .002, .002), (.008, .006, .006))


@pytest.fixture(autouse=True)
def drop_failed_tokens():
    """JAX keeps the failure of a several-device program for its next barrier, in any test."""
    yield
    from jax._src import dispatch
    dispatch.runtime_tokens.clear()


def solve(value, case, mesh, count, amplitude=1., ports=False):
    graded = dict(dx_profile=WIDTHS) if mesh == 'graded' else {}
    sim = Simulation(domain=(.012, .008, .008), dx=1e-3, freq_max=10e9, boundary='pec', **graded)
    pulse = GaussianPulse(f0=5e9, bandwidth=.8)
    options = dict(distributed=True, devices=host_devices(count)) if count > 1 else {}
    if ports:
        for x in (.003, .0095):
            sim.add_port((x, .004, .004), 'ez', impedance=50.)
        options['port_s11_freqs'] = jnp.array([4e9, 8e9])
    else:
        sim.add_source((.003, .004, .004), 'ez', waveform=lambda t: amplitude * pulse(t))
    sim.add_probe((.009, .004, .004), 'ez')
    if case == 'override':
        grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
        i = jnp.arange(grid.shape[0])[:, None, None]
        block = jnp.zeros(grid.shape).at[4:8, 2:6, 2:6].set(1.)
        options['eps_override'] = 1. + block * (value * jnp.where(i < 7, 1., .5) - 1.)
    else:
        material = {'sphere': dict(eps_r=2.), 'eps': dict(eps_r=value),
                    'lorentz': dict(eps_r=2., lorentz_poles=[LorentzPole(omega_0=5e10, delta=1e9, kappa=value)]),
                    'relative': dict(eps_r=2., lorentz_poles=[LorentzPole(
                        omega_0=5e10, delta=1e9, kappa=RelativeStrength(1e21, value))]),
                    'debye': dict(eps_r=2., debye_poles=[DebyePole(delta_eps=value, tau=1e-11)])}[case]
        sim.add_material('d', **material)
        sim.add(Sphere((.006, .004, .004), value) if case == 'sphere' else BLOCK, material='d')
    result = sim.forward(n_steps=60, skip_preflight=True, **options)
    return jnp.abs(result.s_params) if ports else result.time_series


def refusal(call, value):
    with pytest.raises(Exception) as caught:
        jax.block_until_ready(call(jnp.float32(value)))
    return [line for line in str(caught.value).splitlines() if 'Refusal: ' in line or 'ValueError: ' in line][-1]


@pytest.mark.parametrize('derivative', [False, True], ids=['value', 'gradient'])
@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('mesh', ['uniform', 'graded'])
@pytest.mark.parametrize('case,valid,bad', [
    ('override', 4., .4), ('eps', 2., .2), ('sphere', 2.5e-3, 1e-5), ('lorentz', 1e21, 1e25),
    ('relative', 1., -1.), ('debye', 1., -1.9)])
def test_bad_value_inside_jit_is_refused_as_on_one_device(case, valid, bad, mesh, count, derivative):
    """The override is worst in the last slab: its cells and time step must reach the user too."""
    if case == 'sphere' and derivative:
        pytest.skip('rfx has no derivative with respect to a sphere radius on any device count')

    def compiled(devices):
        def read(value):
            return solve(value, case, mesh, devices)
        return jax.jit(jax.grad(lambda value: jnp.sum(read(value) ** 2)) if derivative else read)

    several = compiled(count)
    before = np.asarray(several(jnp.float32(valid)))
    assert np.all(np.isfinite(before)) and np.any(before)
    assert refusal(several, bad) == refusal(compiled(1), bad)
    np.testing.assert_array_equal(np.asarray(several(jnp.float32(valid))), before)


@pytest.mark.parametrize('case,valid', [('lorentz', 1e21), ('debye', 1.)])
@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('mesh', ['uniform', 'graded'])
def test_stable_traced_pole_gradient_matches_one_device(case, valid, mesh, count):
    def gradient(devices):
        return float(jax.jit(jax.grad(lambda v: jnp.sum(solve(v, case, mesh, devices) ** 2)))(jnp.float32(valid)))

    one = gradient(1)
    assert one != 0
    np.testing.assert_allclose(gradient(count), one, rtol=1e-4)


@pytest.mark.parametrize('count', [1, 2])
@pytest.mark.parametrize('compiled', [False, True], ids=['eager', 'jit'])
@pytest.mark.parametrize('case,valid,bad,reason', [
    ('override', 4., .4, 'cell Courant limit: 64 cells'), ('sphere', 2.5e-3, 1e-5, 'smaller than one cell'),
    ('lorentz', 1e21, 1e25, "unstable at this model's time step")])
@pytest.mark.parametrize('mesh', ['uniform', 'graded'])
def test_bad_member_of_a_batch_is_refused(mesh, case, valid, bad, reason, compiled, count):
    if case == 'lorentz' and compiled:
        pytest.xfail('#3877: this batch stops on one device too')
    call = jax.vmap(lambda v: jnp.sum(solve(v, case, mesh, count) ** 2))
    call = jax.jit(call) if compiled else call
    assert np.all(np.isfinite(np.asarray(call(jnp.array([valid, 1.1 * valid], jnp.float32)))))
    with pytest.raises(Exception, match=reason):
        jax.block_until_ready(call(jnp.array([valid, bad], jnp.float32)))


@pytest.mark.parametrize('mesh', ['uniform', 'graded'])
def test_bad_value_outside_jit_names_the_cells_of_all_slabs(mesh):
    texts = []
    for count in (1, 2, 3):
        with pytest.raises(Exception, match='cell Courant limit') as caught:
            solve(.4, 'override', mesh, count)
        texts.append(str(caught.value))
    assert texts[1:] == texts[:1] * 2


@pytest.mark.parametrize('count', [2, 3])
def test_traced_pole_is_judged_by_the_values_of_each_cell(count):
    """The smallest eps_r and the smallest mu_r lie in different cells: together they would be refused."""
    step = .9 * 2e-3 / (np.sqrt(3.) * 299792458.)

    def compiled(devices):
        def read(strength):
            sim = Simulation(domain=(.024, .016, .016), dx=2e-3, freq_max=5e9, boundary='pec',
                             dz_profile=np.full(8, 2e-3), dt=step)
            pole = LorentzPole(omega_0=0., delta=np.pi * 1e9, kappa=strength)
            sim.add_material('left', eps_r=1., mu_r=1., lorentz_poles=[pole])
            sim.add_material('right', eps_r=3., mu_r=1 / 3, lorentz_poles=[pole])
            sim.add(Box((0., 0., 0.), (.018, .016, .016)), material='left')
            sim.add(Box((.018, 0., 0.), (.024, .016, .016)), material='right')
            sim.add_source((.008, .008, .008), 'ez')
            sim.add_probe((.02, .008, .008), 'ez')
            options = dict(distributed=True, devices=host_devices(devices)) if devices > 1 else {}
            return sim.forward(n_steps=60, skip_preflight=True, **options).time_series
        return jax.jit(read)

    one, several = np.asarray(compiled(1)(jnp.float32(2.5e22))), np.asarray(compiled(count)(jnp.float32(2.5e22)))
    assert np.any(one)
    np.testing.assert_allclose(several, one, rtol=0, atol=2e-4 * np.abs(one).max())
    assert refusal(compiled(count), 1e25) == refusal(compiled(1), 1e25)


@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('mesh', ['uniform', 'graded'])
@pytest.mark.parametrize('case,bad', [('eps', .2), ('sphere', 1e-5), ('lorentz', 1e25)])
def test_a_derivative_that_never_reads_the_fields_is_refused(case, bad, mesh, count):
    """d(sum of a linear record)/d(source amplitude) leaves the primal fields unused."""
    def compiled(devices):
        gradient = jax.jit(jax.grad(lambda a, v: jnp.sum(solve(v, case, mesh, devices, a))))
        return lambda value: gradient(jnp.float32(1.), value)

    assert refusal(compiled(count), bad) == refusal(compiled(1), bad)


@pytest.mark.parametrize('case,valid,bad', [('eps', 2., .2), ('sphere', 2.5e-3, 1e-5), ('lorentz', 1e21, 1e25)])
def test_every_solve_of_a_graded_port_matrix_is_judged(case, valid, bad):
    """One call solves once per port."""
    def compiled(devices):
        return jax.jit(lambda v: solve(v, case, 'graded', devices, ports=True))

    several, one = compiled(2), compiled(1)
    np.testing.assert_allclose(several(jnp.float32(valid)), one(jnp.float32(valid)), rtol=1e-4)
    assert refusal(several, bad) == refusal(one, bad)


def _two_slabs(values, count):
    sim = Simulation(domain=(.012, .008, .008), dx=1e-3, freq_max=10e9, boundary='pec')
    sim.add_source((.003, .004, .004), 'ez')
    sim.add_probe((.009, .004, .004), 'ez')
    cells = jnp.ones(sim._build_grid().shape).at[3:5, 2:6, 2:6].set(values[0]).at[8:10, 2:6, 2:6].set(values[1])
    options = dict(distributed=True, devices=host_devices(count)) if count > 1 else {}
    return jnp.sum(sim.forward(eps_override=cells, n_steps=20, skip_preflight=True, **options).time_series ** 2)


@pytest.mark.parametrize('form', ['batch', 'checkpoint'])
def test_failures_of_batch_members_and_slabs_do_not_mix(form):
    """Each member fails in both slabs; the second one needs a larger step than the first."""
    def compiled(devices):
        def read(values):
            return _two_slabs(values, devices)
        return jax.jit(jax.vmap(read) if form == 'batch' else jax.grad(jax.checkpoint(lambda v: read(v[0]))))

    members = np.array([[.3, .2], [1., .8]], np.float32)
    assert refusal(compiled(2), members) == refusal(compiled(1), members)


@pytest.mark.parametrize('mesh', ['uniform', 'graded'])
def test_a_check_copies_no_slab_to_another_device(mesh):
    """The largest exchange stays a cut plane."""
    graded = dict(dx_profile=np.full(24, 1e-3)) if mesh == 'graded' else {}
    sim = Simulation(domain=(.024, .02, .02), dx=1e-3, freq_max=10e9, boundary='pec', **graded)
    sim.add_source((.003, .004, .004), 'ez')
    sim.add_probe((.009, .004, .004), 'ez')

    def read(cells):
        return sim.forward(eps_override=cells, n_steps=4, skip_preflight=True, distributed=True,
                           devices=host_devices(2)).time_series

    program = jax.jit(read).lower(jnp.ones((25, 21, 21), jnp.float32)).compile().as_text()
    exchanged = [shape for line in program.splitlines()
                 if re.search(r' (all-gather|all-reduce|collective-permute)(-start)?\(', line)
                 for shape in re.findall(r'f32\[([\d,]+)\]', line.split('(', 1)[0])]
    assert exchanged
    assert max(np.prod([int(n) for n in shape.split(',')]) for shape in exchanged) <= 4 * 21 * 21


@pytest.mark.parametrize('count', [2, 3])
@pytest.mark.parametrize('mesh', ['uniform', 'graded', 'graded with a magnetic wall'])
def test_no_check_of_a_pole_value_stays_inside_the_slab_program(mesh, count):
    """A check that raises there ends the process, but only in some of the calls."""
    graded = {} if mesh == 'uniform' else dict(dx_profile=np.full(24, 1e-3))
    walls = BoundarySpec(x='cpml', y=Boundary('pmc', 'cpml'), z='cpml') if 'wall' in mesh else 'cpml'

    def compiled(devices):
        options = dict(distributed=True, devices=host_devices(devices)) if devices > 1 else {}

        def read(value):
            sim = Simulation(domain=(.024, .016, .016), dx=1e-3, freq_max=10e9, boundary=walls, cpml_layers=4, **graded)
            sim.add_source((.006, .008, .008), 'ez')
            sim.add_probe((.018, .008, .008), 'ez')
            sim.add_material('d', eps_r=2., lorentz_poles=[LorentzPole(
                omega_0=5e10, delta=1e9, kappa=RelativeStrength(1e21, value))])
            sim.add(Box((.009, .004, .004), (.015, .012, .012)), material='d')
            return sim.forward(n_steps=12, skip_preflight=True, **options).time_series
        return jax.jit(read)

    several = compiled(count)
    assert 'debug_callback[' not in str(jax.make_jaxpr(several)(jnp.float32(1.)))
    assert np.all(np.isfinite(several(jnp.float32(1.))))
    assert refusal(several, -1.) == refusal(compiled(1), -1.)
