"""Full-tensor setup keeps geometry diagnostics out of the time loop."""

from dataclasses import replace
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation, Sphere
from rfx.boundaries.tfsf import invariant, refuse_injection_plane_operands
from rfx.core.jax_utils import split_loop_invariants
from rfx.core.yee import init_materials
from rfx.model import materials, tensor_operands
from rfx.sources.tfsf import tfsf_from_declaration
from rfx.stepping import graded_loop, prepared, uniform_loop
from tests.contracts.test_tfsf_injection_plane_operands import scene
from tests.unit.preflight.test_waveguide_port_section_thin_elements import _guide
from tests.unit.runners.test_forward_subpixel_smoothing import sphere_sim


def _capture(graded, entry):
    captured = {}
    loop = graded_loop if graded else uniform_loop
    advance = prepared.advance
    kernel = materials.kernel_materials
    scan = loop.recorded_scan

    def record(prefix, tree):
        for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
            if hasattr(leaf, "dtype"):
                captured[prefix + jax.tree_util.keystr(path)] = np.asarray(leaf)

    def observe_model(product, *args, **kwargs):
        record("model", product.materials)
        return advance(product, *args, **kwargs)

    def observe_kernel(*args, **kwargs):
        view = kernel(*args, **kwargs)
        record("kernel", view)
        return view

    def observe_scan(*args, **kwargs):
        carry, outputs = scan(*args, **kwargs)
        for name in ("ex", "ey", "ez", "hx", "hy", "hz"):
            captured[name] = np.asarray(getattr(carry["fdtd"], name))
        return carry, outputs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prepared, "advance", observe_model)
        patch.setattr(materials, "kernel_materials", observe_kernel)
        patch.setattr(loop, "recorded_scan", observe_scan)
        sim = sphere_sim(graded)
        sim.add_probe((.0041, .0042, .0043), "ez")
        options = {"compute_s_params": False} if entry == "run" else {"checkpoint": False}
        result = getattr(sim, entry)(n_steps=20, skip_preflight=True,
                                     subpixel_smoothing="full_tensor", **options)
    captured["probe"] = np.asarray(result.time_series)
    assert np.count_nonzero(captured["probe"][:, -1])
    assert all(name in captured for name in ("ex", "ey", "ez", "hx", "hy", "hz"))
    assert "kernel.components.tensor.node_smoothing.cross[0]" in captured
    return captured


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_full_tensor_operands_and_fields(graded, monkeypatch):
    """Compare both entries with the untrimmed geometry model on this backend."""
    with monkeypatch.context() as patch:
        patch.setattr(tensor_operands, "run_full_tensor_eps", tensor_operands.full_tensor_eps)
        reference = _capture(graded, "run")
    raw = reference.pop("model.components.tensor.node_smoothing.triplets")
    assert raw.shape == (8, *reference["ex"].shape, 3, 3)
    assert raw.dtype == np.float32
    reference["model.components.tensor.node_smoothing.triplet_identity"] = np.all(
        raw == np.eye(3), axis=(0, 4, 5))
    for entry in ("run", "forward"):
        actual = _capture(graded, entry)
        assert actual.keys() == reference.keys()
        for key, expected in reference.items():
            value = actual[key]
            assert (value.dtype, value.shape) == (expected.dtype, expected.shape), key
            assert value.tobytes() == expected.tobytes(), key


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("on_plane", [False, True])
def test_tfsf_checks_each_triplet_before_stepping(monkeypatch, on_plane, graded):
    """Isolate one off-diagonal entry without changing any edge coefficient."""
    sim = scene("eps", interior=True, graded=graded)
    build = tensor_operands.full_tensor_eps
    loop = graded_loop if graded else uniform_loop
    scan = loop.recorded_scan
    matrices = []

    def with_defect(*args, **kwargs):
        eps = build(*args, **kwargs)
        raw = np.array(eps.nodes.triplets)
        raw[7, 14 if on_plane else 16, 2, 3, 1, 2] = np.float32(1e-8)
        matrices.append(weakref.ref(raw))
        return replace(eps, nodes=replace(eps.nodes, triplets=raw))

    def observe_scan(*args, **kwargs):
        assert not on_plane
        assert matrices and all(ref() is None for ref in matrices)
        return scan(*args, **kwargs)

    monkeypatch.setattr(tensor_operands, "full_tensor_eps", with_defect)
    monkeypatch.setattr(loop, "recorded_scan", observe_scan)
    options = dict(n_steps=2, skip_preflight=True, subpixel_smoothing="full_tensor")
    if on_plane:
        with pytest.raises(ValueError, match=r"x_lo: node tensor .*node_smoothing\.triplets"):
            sim.forward(**options)
    else:
        sim.forward(**options)
        assert matrices



@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("traced", [False, True], ids=["concrete", "traced"])
def test_subnormal_triplet_refused_on_every_path(monkeypatch, traced, graded):
    """A subnormal coupling on an injection plane is refused whether or not it is traced.

    A host callback runs on a thread that treats subnormals as zero, so a
    comparison there admitted under ``jax.jit`` what the same comparison
    refused eagerly.
    """
    sim = scene("eps", interior=True, graded=graded)
    build = tensor_operands.full_tensor_eps
    index = (7, 14, 2, 3, 1, 2)

    def drive(value):
        def with_defect(*args, **kwargs):
            eps = build(*args, **kwargs)
            if traced:
                raw = jnp.asarray(eps.nodes.triplets).at[index].set(value)
            else:
                raw = np.array(eps.nodes.triplets)
                raw[index] = value
            return replace(eps, nodes=replace(eps.nodes, triplets=raw))

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tensor_operands, "full_tensor_eps", with_defect)
            return sim.forward(n_steps=2, skip_preflight=True,
                               subpixel_smoothing="full_tensor").time_series

    error = jax.errors.JaxRuntimeError if traced else ValueError
    with pytest.raises(error, match=r"x_lo: node tensor .*node_smoothing\.triplets"):
        (jax.jit(drive) if traced else drive)(np.finfo(np.float32).smallest_subnormal)

def test_late_tfsf_uses_triplets_only_for_injection(monkeypatch):
    sim = Simulation(freq_max=10e9, domain=(.012, .008, .008), dx=.001,
                     boundary="cpml", cpml_layers=2)
    grid = sim._build_grid()
    cells = init_materials(grid.shape)
    raw = tensor_operands.full_tensor_eps(sim, grid, cells, [])
    raw.nodes.triplets[7, 5, 2, 3, 1, 2] = 1e-8
    monkeypatch.setattr(tensor_operands, "full_tensor_eps", lambda *args: raw)
    reduced = tensor_operands.run_full_tensor_eps(sim, grid, cells, [])

    sim.add_tfsf_source(f0=5e9, margin=3)
    cfg = tfsf_from_declaration(sim._tfsf, grid, sim._freq_max, n_steps=1, dtype="float32")[0]
    assert cfg.x_lo == 5
    for eps in (raw, reduced):
        model = materials.with_components(cells, grid, periodic=(False,) * 3,
                                          tensor=tensor_operands.TensorOperands.of(eps))
        assert invariant(model, 1, grid.shape) == (True, "")
        with pytest.raises(ValueError, match=r"x_lo: node tensor .*node_smoothing\.triplets"):
            refuse_injection_plane_operands(cfg, grid, model, {}, ())
        kernel = materials.kernel_materials(model)
        arrays, rebuild = split_loop_invariants(kernel, grid.shape)
        nodes = rebuild(arrays).components.tensor.node_smoothing
        assert nodes.triplets is None and nodes.triplet_identity is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_traced_vacuum_matches_host_at_zero(dtype):
    raw = np.broadcast_to(np.eye(3, dtype=dtype), (8, 4, 1, 1, 3, 3)).copy()
    raw[7, 0, 0, 0, 1, 2] = -0.
    raw[7, 1, 0, 0, 1, 2] = np.finfo(dtype).smallest_subnormal
    raw[0, 2, 0, 0, 0, 0] = -1.
    raw[3, 3, 0, 0, 2, 1] = np.nan
    expected = np.all(raw == np.eye(3), axis=(0, 4, 5))
    with jax.enable_x64():
        actual = jax.jit(tensor_operands._triplet_identity)(raw)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("inside", [False, True])
def test_waveguide_full_tensor_section(inside, graded):
    sim = _guide(None, graded=graded)
    sim.add_material("glass", eps_r=4.)
    sim.add(Sphere((.084 if inside else .036, .021, .009), .005), material="glass")
    options = dict(n_steps=2, skip_preflight=True, subpixel_smoothing="full_tensor")
    if inside:
        with pytest.raises(ValueError, match="section cells .*permittivity"):
            sim.forward(**options)
    else:
        sim.forward(**options)
