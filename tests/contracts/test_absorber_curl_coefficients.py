"""Judge 2: observe the coefficients used by one actual E/absorber step."""
import importlib.util
import json
import sys

import jax
import numpy as np
import pytest

from rfx import Box
from rfx.core.yee import EPS_0
from rfx.geometry.rasterize_grid import unpadded_high_walls
from tests.contracts._absorber_curl_scene import build


def edge_mean(cells, component, *, high_wall):
    """Independent numpy four-cell mean, exterior cells replicated."""
    cells = np.array(cells, dtype=np.float64, copy=True)
    for axis, wall in enumerate(high_wall):
        if wall:
            outside = [slice(None)] * 3
            inside = [slice(None)] * 3
            outside[axis], inside[axis] = -1, -2
            cells[tuple(outside)] = cells[tuple(inside)]
    a, b = [axis for axis in range(3) if axis != component]
    prev_a = np.take(cells, np.maximum(np.arange(cells.shape[a]) - 1, 0), axis=a)
    prev_b = np.take(cells, np.maximum(np.arange(cells.shape[b]) - 1, 0), axis=b)
    prev_ab = np.take(prev_a, np.maximum(np.arange(cells.shape[b]) - 1, 0), axis=b)
    return (cells + prev_a + prev_b + prev_ab) / 4


def coefficient_scene(owner, lane='uniform', face='x_lo'):
    sim = build(owner, face, nu='graded' in lane)
    sim.add_material('lossless', eps_r=3.25)
    bounds = ((0., 6e-3, 0.), (24e-3, 8e-3, 12e-3)) if face == 'x_lo' else (
        (6e-3, 0., 0.), (8e-3, 24e-3, 12e-3))
    sim.add(Box(*bounds), material='lossless')
    return sim


def observe(monkeypatch, sim, face):
    import rfx.core.yee as yee
    import rfx.boundaries.cpml as cpml
    import rfx.materials.debye as debye
    import rfx.materials.lorentz as lorentz
    import rfx.stepping.poles as poles
    jax.clear_caches()
    observed = {'absorber': {}, 'update': {}}

    def capture(kind, c, value):
        jax.debug.callback(lambda v: observed[kind].__setitem__(c, np.asarray(v).copy()), value)

    original = yee.e_component_coeffs

    def plain(*args, **kwargs):
        ca, cb = original(*args, **kwargs)
        for c in range(3):
            capture('update', c, cb[c])
        return ca, cb

    monkeypatch.setattr(yee, 'e_component_coeffs', plain)
    import rfx.stepping.yee as stepping_yee
    monkeypatch.setattr(stepping_yee, 'e_component_coeffs', plain)
    import rfx.core.small_loss as small_loss
    original_loss = small_loss._component_loss_coeffs

    def loss(*args, **kwargs):
        a, cb = original_loss(*args, **kwargs)
        for c in range(3):
            capture('update', c, cb[c])
        return a, cb

    monkeypatch.setattr(small_loss, '_component_loss_coeffs', loss)
    for module, name in ((debye, 'debye_e_component'), (lorentz, 'lorentz_e_component')):
        original_component = getattr(module, name)

        def component(coeffs, c, *args, _original=original_component, **kwargs):
            capture('update', c, coeffs.cb[c])
            return _original(coeffs, c, *args, **kwargs)

        monkeypatch.setattr(module, name, component)
        monkeypatch.setattr(poles, name, component)
    original_mixed = lorentz.mixed_e_component_coeffs

    def mixed(db, lr, c, dt):
        out = original_mixed(db, lr, c, dt)
        capture('update', c, out[1])
        return out

    monkeypatch.setattr(lorentz, 'mixed_e_component_coeffs', mixed)
    monkeypatch.setattr('rfx.model.dispersive_poles.mixed_e_component_coeffs', mixed)
    counter = 0
    if importlib.util.find_spec('rfx.boundaries.electric_coefficient') is not None:
        import rfx.boundaries.electric_coefficient as coefficients
        original_absorber = coefficients.corrected_coefficient

        original_step = cpml.apply_cpml_e
        original_inverse = cpml._inverse_curl
        face_inputs = {}
        face_components = {}

        def step(*args, **kwargs):
            curl = kwargs.get('e_curl_coeff')
            if isinstance(curl, cpml.FaceCurl):
                face_inputs.update({id(values[face][0]): c for c, values in enumerate(curl)
                                    if face in values})
            try:
                return original_step(*args, **kwargs)
            finally:
                face_inputs.clear()
                face_components.clear()

        def inverse(inv, *args, **kwargs):
            out = original_inverse(inv, *args, **kwargs)
            if id(inv) in face_inputs:
                face_components[id(out)] = face_inputs[id(inv)]
            return out

        def absorber(today, *args, **kwargs):
            nonlocal counter
            out = original_absorber(today, *args, **kwargs)
            if face_inputs:
                if id(today) in face_components:
                    capture('absorber', face_components.pop(id(today)), out)
            else:
                capture('absorber', counter % 3, out)
                counter += 1
            return out

        monkeypatch.setattr(cpml, 'apply_cpml_e', step)
        monkeypatch.setattr(cpml, '_inverse_curl', inverse)

        monkeypatch.setattr(coefficients, 'corrected_coefficient', absorber)
    else:
        original_absorber = cpml._ce_from_inv_si

        def absorber(*args):
            nonlocal counter
            out = original_absorber(*args)
            capture('absorber', counter % 3, out)
            counter += 1
            return out

        monkeypatch.setattr(cpml, '_ce_from_inv_si', absorber)
    result = sim.run(n_steps=1, skip_preflight=True)
    jax.block_until_ready(result.time_series)
    jax.effects_barrier()
    return observed


def coefficient_ulp_bar(owner):
    """An earlier stand-alone measurement on 200,000 random cells (eps 1-12, sigma 1e-3-1e3) found ce_today/(1+loss) and the update's one-expression Cb differed by at most 6 ULP (0.9 % above 2) from rounding two extra operations."""
    return 2 if owner in ('debye', 'mixed') else 8


def ulps(a, b):
    a = np.asarray(a, np.float32).view(np.uint32).astype(np.int64)
    b = np.asarray(b, np.float32).view(np.uint32).astype(np.int64)
    return np.abs(a - b)


@pytest.mark.parametrize('owner,face', [
    (owner, 'x_lo') for owner in ('plain', 'dielectric', 'debye', 'lorentz', 'mixed')
] + [('lorentz', 'y_lo')])
@pytest.mark.parametrize('lane', ['uniform', 'graded'])
def test_step_uses_owner_curl_coefficient(monkeypatch, owner, lane, face, record_property):
    """Use both x and y pads to test every tangential Lorentz component.

    The lossless cell rounds within one float32 ULP of its float64 coefficient.
    """
    sim = coefficient_scene(owner, lane, face)
    grid = sim._build_realized_grid()
    assemble = sim._assemble_materials_nu if lane == 'graded' else sim._assemble_materials
    mats, ds, _, *_ = assemble(grid)
    observed = observe(monkeypatch, sim, face)
    axis = 'xyz'.index(face[0])
    components = [c for c in range(3) if owner != 'lorentz' or c != axis]
    assert set(observed['update']) == {0, 1, 2}
    assert set(observed['absorber']) == set(components)
    window = np.s_[:6, :, :] if face == 'x_lo' else np.s_[:, :6, :]
    cell = (2, 7, 3) if face == 'x_lo' else (7, 2, 3)
    values = []
    for c in components:
        eps = edge_mean(mats.eps_r, c, high_wall=unpadded_high_walls(grid))
        sigma = edge_mean(mats.sigma, c, high_wall=unpadded_high_walls(grid))
        denominator = eps * EPS_0 + sigma * float(grid.dt) / 2
        if ds is not None:
            mask = ds[1][0] if isinstance(ds[1], (list, tuple)) else ds[1]
            fraction = edge_mean(mask, c, high_wall=unpadded_high_walls(grid))
            denominator += EPS_0 * 50. * float(grid.dt) / (2 * 5e-12 + float(grid.dt)) * fraction
        expected64 = float(grid.dt) / denominator[window]
        expected = expected64.astype(np.float32)
        actual = observed['absorber'][c]
        if owner != 'lorentz':
            actual = actual[window]
        update = observed['update'][c][window]
        assert actual.shape == update.shape == expected.shape
        difference = int(ulps(actual, update).max())
        formula_difference = int(ulps(actual, expected).max())
        c64 = expected64[cell]
        lossless_ulps = abs(np.float64(actual[cell]) - c64) / np.spacing(np.float32(c64))
        values.append(dict(component=c, update_ulps=difference, formula_ulps=formula_difference,
                           lossless_ulps=float(lossless_ulps)))
    record_property('judge2', json.dumps(dict(owner=owner, lane=lane, face=face, components=values)))
    print(lane, face, owner, json.dumps(values), file=sys.stderr)
    for value in values:
        c = value['component']
        assert value['update_ulps'] <= coefficient_ulp_bar(owner), f'{owner} component {c}: absorber/update {value["update_ulps"]} float32 ULP'
        assert value['formula_ulps'] <= coefficient_ulp_bar(owner), f'{owner} component {c}: written Cb formula {value["formula_ulps"]} float32 ULP'
        assert value['lossless_ulps'] <= 1, (owner, lane, value)
