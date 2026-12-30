"""Pole footprint in forward and transposed steps, before the first step and in the AD planner."""
import gc
import math
import re
import sys

import jax
from jax.extend.core import jaxpr_as_fun
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, GaussianPulse, Simulation, drude_pole, lorentz_pole
from rfx.api._ad_carry import scan_carry_invars
from rfx.model import NominalProfile
from rfx.model.pole_support import full_box


def domain_copies(compiled, cells):
    """Count compiled copies with at least one full field as an output."""
    count = 0
    for line in compiled.splitlines():
        match = re.match(r'\s*(?:ROOT\s+)?%?[\w.-]+\s*=\s*(.*?)\s+copy\(', line)
        if match:
            shapes = re.findall(r'\b(?:[a-z]+\d*|pred)\[([\d,]*)\]', match[1])
            if any(math.prod(int(x) for x in dims.split(',') if x) >= cells for dims in shapes):
                count += 1
    return count


def scene(n, model, widths=None, n_poles=1):
    options = {}
    if widths is not None:
        nominal = {a: NominalProfile(np.full(n, .001), traced_cells=(4, 6))
                   for a, w in zip('xy', widths) if isinstance(w, jax.core.Tracer)}
        options = dict(dx_profile=widths[0], dy_profile=widths[1], nominal_profiles=nominal,
                       dz_profile=np.full(n, .001), dt=1e-12, dt_min_cell=.0008)
    sim = Simulation(freq_max=18e9, domain=(n * .001,) * 3, dx=.001,
                     boundary='cpml', cpml_layers=4, **options)
    poles = {}
    if model in ('debye', 'mixed'):
        poles['debye_poles'] = [DebyePole(2. / (i + 1), 1e-10 / (i + 1)) for i in range(n_poles)]
    if model in ('lorentz', 'mixed'):
        poles['lorentz_poles'] = [lorentz_pole(2. / (i + 1), 1e10 * (i + 1), 1e9) for i in range(n_poles)]
    if model == 'drude':
        poles['lorentz_poles'] = [drude_pole(1e10, 1e9)]
    sim.add_material('insert', eps_r=2., **poles)
    sim.add(Box((.003, .003, .003), (.007, .007, .007)), material='insert')
    sim.add_source((.004, .004, .005), 'ez', amplitude_kind='current',
                   waveform=GaussianPulse(f0=12e9, bandwidth=.9))
    sim.add_probe((.005, .005, .005), 'ez')
    return sim


def loss(x, y, *, n=12, model='debye', steps=8, graded=True, n_poles=1, **options):
    def widths(delta):
        return jnp.full(n, .001).at[4].add(delta).at[5].add(-delta)
    sim = scene(n, model, (widths(x), widths(y)) if graded else None, n_poles)
    kwargs = options if graded else {**options, 'eps_override': jnp.ones(sim._build_grid().shape) * (2. + x)}
    out = sim.forward(n_steps=steps, checkpoint=True, skip_preflight=True, **kwargs)
    return jnp.sum(out.time_series ** 2)


def scans(jaxpr):
    for eq in getattr(jaxpr, 'jaxpr', jaxpr).eqns:
        if eq.primitive.name == 'scan':
            yield eq
        for value in eq.params.values():
            if hasattr(value, 'jaxpr') or hasattr(value, 'eqns'):
                yield from scans(value)


def counts(model, graded, differentiated):
    def objective(x, y):
        return loss(x, y, model=model, graded=graded)
    target = jax.grad(objective, argnums=(0, 1)) if differentiated else objective
    traced = jax.make_jaxpr(target)(.00004, -.00003)
    found = []
    for eq in scans(traced):
        carry = [v.aval for v in scan_carry_invars(eq)]
        domain = [v for v in carry if len(v.shape) == 3 and min(v.shape) >= 20]
        if len(domain) < 6:
            continue
        cells = min(np.prod(v.shape) for v in domain)
        body = eq.params['jaxpr']
        args = [jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in body.jaxpr.invars]
        executable = jax.jit(jaxpr_as_fun(body)).lower(*args).compile()
        copies = domain_copies(executable.as_text(), cells)
        direction = 'reverse' if eq.params['reverse'] else 'forward'
        big = sum(int(np.prod(v.shape) >= cells) for v in carry)
        found.append((direction, big, copies))
    expected = {'forward', 'reverse'} if differentiated else {'forward'}
    assert {entry[0] for entry in found} == expected, found
    return found


@pytest.mark.parametrize('graded', (False, True))
@pytest.mark.parametrize('differentiated', (False, True))
def test_poles_add_no_domain_carry_or_copy(graded, differentiated):
    bare = counts(None, graded, differentiated)
    results = {model: counts(model, graded, differentiated)
               for model in ('debye', 'lorentz', 'drude', 'mixed')}
    for model, pole in results.items():
        print(graded, model, bare, pole, file=sys.stderr)
    for pole in results.values():
        assert len(pole) == len(bare)
        for (direction, leaves, copies), (ref, limit, budget) in zip(pole, bare):
            assert direction == ref
            assert leaves <= limit
            assert copies <= budget


class LoopReached(BaseException):
    pass


def kept_per_cell(monkeypatch, **case):
    """float32 values per cell that a gradient holds when its time loop starts, setup residuals included."""
    cells = np.prod([20] * 3)
    original, kept = jax.lax.scan, []

    def scan(step, init, *args, **kwargs):
        if sum(np.ndim(v) == 3 and np.size(v) >= cells // 2 for v in jax.tree.leaves(init)) < 6:
            return original(step, init, *args, **kwargs)
        gc.collect()
        kept.append(sum(a.nbytes for a in jax.live_arrays()))
        raise LoopReached

    gc.collect()
    before = sum(a.nbytes for a in jax.live_arrays())
    with monkeypatch.context() as patch:
        patch.setattr(jax.lax, 'scan', scan)
        with pytest.raises(LoopReached):
            jax.grad(lambda x, y: loss(x, y, **case), argnums=(0, 1))(.00004, -.00003)
    return (kept[0] - before) / 4 / cells


@pytest.mark.parametrize('graded', (False, True))
@pytest.mark.parametrize('model', ('debye', 'lorentz', 'mixed'))
def test_a_pole_keeps_no_domain_array_for_the_reverse_pass(model, graded, monkeypatch):
    few, many = (kept_per_cell(monkeypatch, model=model, graded=graded, n_poles=n) for n in (2, 8))
    print(model, graded, few, many, file=sys.stderr)
    added = 12 if model == 'mixed' else 6
    assert (many - few) / added < 1


def test_graded_checkpoint_growth_is_only_the_block():
    for n in (12, 16, 20):
        values = []
        for model in (None, 'debye'):
            sim = scene(n, model, (np.full(n, .001), np.full(n, .001)))
            values.append(sim.estimate_ad_memory(n_steps=32).carry_bytes)
        print(n, values, file=sys.stderr)
        assert values[1] - values[0] == 3 * 5**3 * 4


@pytest.mark.parametrize('steps', (8, 16, 32))
@pytest.mark.parametrize('model', ('debye', 'lorentz'))
def test_traced_width_gradient_matches_full_storage(steps, model, monkeypatch):
    def gradients():
        objective = lambda x, y: loss(x, y, steps=steps, model=model)
        return np.asarray(jax.grad(objective, argnums=(0, 1))(.00004, -.00003))
    actual = gradients()
    monkeypatch.setattr('rfx.model.pole_support.mask_support',
                        lambda shape, *args, **kwargs: full_box(shape))
    monkeypatch.setattr('rfx.stepping.absorber.scan_absorber', lambda *args, **kwargs: {})
    reference = gradients()
    print(model, steps, actual, reference, file=sys.stderr)
    assert np.all(np.isfinite(reference)) and np.all(reference != 0)
    np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=0)


def test_traced_width_checkpoint_growth_is_bounded_by_the_cell_floor():
    """Each moving axis reaches at most ceil(7 mm / 0.8 mm) cells plus one edge."""
    @jax.jit
    def estimates(dx, dy):
        return tuple(scene(dx.size, model, (dx, dy)).estimate_ad_memory(n_steps=32).carry_bytes
                     for model in (None, 'debye'))

    added = []
    for n in (12, 16, 20):
        dx, dy = np.full(n, .001), np.full(n, .001)
        dx[4:6] += np.array([.00004, -.00004])
        dy[4:6] += np.array([-.00003, .00003])
        bare, pole = estimates(dx, dy)
        added.append(int(pole) - int(bare))
        print(n, int(bare), int(pole), added[-1], file=sys.stderr)
    assert len(set(added)) == 1
    assert 3 * 5**3 * 4 <= added[0] <= 3 * 10**2 * 5 * 4
