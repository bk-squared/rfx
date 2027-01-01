"""Wrapped slabs share the one-device material-mean placement."""
import inspect
import re
from pathlib import Path

import jax
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.core import yee
from rfx.model import electric_metrics
from rfx.stepping import slab_wrap


def scene(boundary):
    sim = Simulation(freq_max=15e9, domain=(12e-3, 9e-3, 7e-3), dx=1e-3,
                     boundary=boundary, cpml_layers=2)
    sim.add_material('dielectric', eps_r=4, sigma=.01)
    sim.add(Box((3e-3, 2e-3, 2e-3), (8e-3, 6e-3, 5e-3)), material='dielectric')
    sim.add_material('magnetic', mu_r=2)
    sim.add(Box((5e-3, 3e-3, 1e-3), (9e-3, 7e-3, 4e-3)), material='magnetic')
    sim.add_source((4e-3, 4e-3, 3e-3), 'ez', amplitude_kind='field')
    sim.add_probe((9e-3, 5e-3, 4e-3), 'ez')
    return sim


def _mean_sources():
    functions = [electric_metrics.slab_wall_view,
                 electric_metrics.slab_e_component_materials, yee.component_h_materials,
                 yee._material_wall_view, yee._material_bwd_neighbour,
                 yee._edge_mean_component, yee._edge_mean_four]
    return [(Path(inspect.getsourcefile(f)).resolve().relative_to(Path(__file__).resolve().parents[2]).as_posix(), first, first + len(lines), f.__name__)
            for f in functions for lines, first in [inspect.getsourcelines(f)]]


def means_inside_while(hlo):
    files = dict(re.findall(r'^(\d+) "([^"]+)"$', hlo.split('FunctionNames')[0], re.M))
    locations = {key: (files[file], line) for key, file, line in re.findall(
        r'^(\d+) \{file_name_id=(\d+) function_name_id=\d+ line=(\d+)', hlo, re.M)}
    frames = dict(re.findall(r'^(\d+) \{file_location_id=(\d+)', hlo, re.M))

    def source_metadata(match):
        file, line = locations[frames[match[1]]]
        return f'source_file="{file}" source_line={line}'

    hlo = re.sub(r'stack_frame_id=(\d+)', source_metadata, hlo)
    assert 'source_file=' in hlo, 'HLO must retain source metadata'
    computations = {}
    current = None
    for line in hlo.splitlines():
        match = re.match(r'^(?:ENTRY )?%?([\w.-]+)\s.*\{$', line)
        if match:
            current = match[1]
            computations[current] = []
        elif line == '}':
            current = None
        elif current is not None:
            computations[current].append(line)
    bodies = re.findall(r'\bbody=%?([\w.-]+)', hlo)
    assert bodies, 'no time-loop while body found'
    todo, seen, violations = list(bodies), set(), []
    sources = _mean_sources()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        assert name in computations, name
        for line in computations[name]:
            todo.extend(re.findall(r'\b(?:calls|to_apply|body|condition)=%?([\w.-]+)', line))
            source = re.search(r'source_file="([^"]+)" source_line=(\d+)', line)
            for filename, first, end, function in sources:
                if (source and source[1].replace('\\', '/').endswith(filename) and first <= int(source[2]) < end
                        or re.search(r'op_name="[^"]*\b' + function + r'\b', line)):
                    violations.append((name, function, line.strip()))
    return violations


@pytest.mark.parametrize('boundary', ['cpml', 'pec'])
@pytest.mark.slow
def test_uniform_slab_mean_placement(boundary, monkeypatch, tmp_path):
    assert len(jax.devices('cpu')) >= 2, 'requires two CPU devices'
    original = jax.jit
    captured = []

    def jit(fun, *args, **kwargs):
        compiled = original(fun, *args, **kwargs)
        if fun.__module__ != 'rfx.stepping.slab_wrap' or fun.__name__ != 'run_fn':
            return compiled

        def run(*values, **named):
            lowered = compiled.lower(*values, **named)
            executable = lowered.compile()
            captured.append(lowered.compiler_ir('hlo').as_hlo_module().to_string())
            captured.append(executable.runtime_executable().hlo_modules()[0].to_string())
            return executable(*values, **named)
        return run

    original_run = slab_wrap.run_steps

    def run_steps(*args, **kwargs):
        return original_run(*args, **kwargs, compile_loop=jit)

    monkeypatch.setattr(slab_wrap, 'run_steps', run_steps)
    result = scene(boundary).run(n_steps=6, devices=jax.devices('cpu')[:2], skip_preflight=True)
    assert np.isfinite(np.asarray(result.time_series)).all()
    assert len(captured) == 2, 'public run must lower and compile the uniform slab driver'
    for stage, hlo in zip(('lowered', 'compiled'), captured):
        (tmp_path / f'{boundary}-{stage}.hlo').write_text(hlo)
        means = means_inside_while(hlo)
        assert_mean_placement(means, boundary, stage, driver='wrapped')


@pytest.mark.slow
def test_closed_box_tfsf_keeps_wrapped_cpml_means_outside_loop(monkeypatch, tmp_path):
    assert len(jax.devices('cpu')) >= 2, 'requires two CPU devices'
    original = jax.jit
    captured = []

    def jit(fun, *args, **kwargs):
        compiled = original(fun, *args, **kwargs)
        if fun.__module__ != 'rfx.stepping.slab_wrap' or fun.__name__ != 'run_fn':
            return compiled

        def run(*values, **named):
            lowered = compiled.lower(*values, **named)
            executable = lowered.compile()
            captured.append(lowered.compiler_ir('hlo').as_hlo_module().to_string())
            captured.append(executable.runtime_executable().hlo_modules()[0].to_string())
            return executable(*values, **named)
        return run

    original_run = slab_wrap.run_steps

    def run_steps(*args, **kwargs):
        return original_run(*args, **kwargs, compile_loop=jit)

    monkeypatch.setattr(slab_wrap, 'run_steps', run_steps)
    sim = Simulation(freq_max=15e9, domain=(18e-3, 16e-3, 14e-3), dx=1e-3,
                     boundary='cpml', cpml_layers=2)
    sim.add_material('dielectric', eps_r=4, sigma=.01)
    sim.add(Box((7e-3, 6e-3, 5e-3), (10e-3, 9e-3, 8e-3)), material='dielectric')
    sim.add_tfsf_source(f0=8e9, margin=4, direction='+x', polarization='ez',
                        closed_box=True)
    sim.add_probe((9e-3, 8e-3, 7e-3), 'ez')
    result = sim.run(n_steps=6, devices=jax.devices('cpu')[:2], skip_preflight=True)
    assert np.isfinite(np.asarray(result.time_series)).all()
    assert len(captured) == 2, 'public closed-box TF/SF must lower and compile the wrapped driver'
    for stage, hlo in zip(('lowered', 'compiled'), captured):
        (tmp_path / f'tfsf-cpml-{stage}.hlo').write_text(hlo)
        assert_mean_placement(means_inside_while(hlo), 'cpml', stage, driver='wrapped')


def assert_mean_placement(means, boundary, stage, *, driver):
    assert driver in ('wrapped', 'old_loop')
    if driver == 'wrapped' or boundary == 'cpml':
        assert not means, f'material means inside while body: {means}'


def independent_means():
    """Cell-index reference: no rfx material or slab helpers build expected values.
    The high wall uses the last interior material cell.
    """
    shape = nx, ny, nz = 9, 5, 4
    cells = np.arange(nx * ny * nz, dtype=np.float32).reshape(shape)
    whole = (1 + (cells % 13) / np.float32(4),
             (cells % 7) / np.float32(100), 1 + (cells % 5) / np.float32(3))
    electric = np.empty((2, 3, *shape), np.float32)
    magnetic = np.empty((3, *shape), np.float32)

    def at(field, index):
        return whole[field][tuple(min(i, n - 2) for i, n in zip(index, shape))]

    for index in np.ndindex(shape):
        for component in range(3):
            behind = list(index)
            behind[component] = max(0, behind[component] - 1)
            lo, hi = at(2, behind), at(2, index)
            magnetic[(component, *index)] = hi if lo == hi else np.float32(2) / (np.float32(1) / lo + np.float32(1) / hi)
            axes = [a for a in range(3) if a != component]
            a, b, ab = list(index), list(index), list(index)
            a[axes[0]] = ab[axes[0]] = max(0, index[axes[0]] - 1)
            b[axes[1]] = ab[axes[1]] = max(0, index[axes[1]] - 1)
            for field in range(2):
                electric[(field, component, *index)] = (
                    (at(field, index) + at(field, a)) + (at(field, b) + at(field, ab))) * np.float32(.25)
    return whole, electric, magnetic


def measure_means():
    from jax.sharding import Mesh
    from rfx.model.electric_metrics import stage_forward_materials
    from rfx.stepping.slab import Slab
    from rfx.stepping.slab_setup import realize_materials
    whole, electric, magnetic = independent_means()
    grid = Simulation(freq_max=15e9, domain=(8e-3, 4e-3, 3e-3), dx=1e-3, boundary='pec')._build_grid()
    assert grid.shape == whole[0].shape
    layout = Slab(grid.shape[0], 2)
    mesh = Mesh(np.array(jax.devices('cpu')[:2]), ('x',))
    inputs = stage_forward_materials(yee.MaterialArrays(*map(jax.numpy.asarray, whole)), layout, mesh)
    components = realize_materials(inputs, grid, layout, mesh, uniform=True)[0].components
    results = {}
    for name, actual, expected in (('eps', components.eps_update, electric[0]),
                                   ('sigma', components.sigma_update, electric[1]),
                                   ('mu', components.mu_update, magnetic)):
        actual = np.stack([np.concatenate([np.asarray(a)[r * layout.nx_local + 1:][:hi - lo]
                                           for r, (lo, hi) in enumerate(layout.owned)]) for a in actual])
        results[name] = dict(equal=bool(np.array_equal(actual, expected)),
                             max_abs=float(np.max(np.abs(actual - expected))),
                             max_ulp=int(np.max(np.abs(actual.view(np.int32).astype(np.int64) - expected.view(np.int32)))))
    return results


def test_hoisted_means_match_independent_cells():
    results = measure_means()
    assert all(row['max_ulp'] <= 1 for row in results.values()), results
