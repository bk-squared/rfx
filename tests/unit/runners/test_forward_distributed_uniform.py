"""Uniform distributed forward uses the public run entry's execution pipeline."""

from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.errors import RfxRefusal
from rfx.ringdown import RingdownSpec
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.runners import distributed_v2
from tests._multi_device_scene import host_devices


def scene(lossy=False):
    """CPML vacuum or an asymmetric lossy block with a single PEC wall."""
    boundary = (BoundarySpec(x=Boundary(lo="pec", hi="cpml"), y="cpml", z="cpml")
                if lossy else "cpml")
    sim = Simulation(freq_max=20e9, domain=(.030, .020, .012), dx=.001,
                     cpml_layers=4, boundary=boundary)
    if lossy:
        sim.add_material("lossy", eps_r=3.7, sigma=.02)
        sim.add(Box((.013, .006, .003), (.022, .014, .009)), material="lossy")
    sim.add_source((.009, .008, .005), "ez", amplitude_kind="field")
    sim.add_probe((.024, .012, .007), "ez")
    sim.add_probe((.018, .011, .008), "hy")
    return sim


def devices():
    result = jax.devices("cpu")[:2]
    assert len(result) == 2, "requires two CPU devices configured before Python starts"
    return result


@pytest.mark.parametrize("lossy", [False, True], ids=["vacuum", "lossy"])
def test_run_forward_bit_identical(lossy):
    expected = scene(lossy).run(n_steps=60, devices=devices(),
                                compute_s_params=False, skip_preflight=True)
    original = distributed_v2.run_distributed
    observed = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result)
        return result

    with patch.object(distributed_v2, "run_distributed", capture):
        actual = scene(lossy).forward(n_steps=60, distributed=True,
                                      devices=devices(), skip_preflight=True)
    assert len(observed) == 1
    for component in ("ex", "ey", "ez", "hx", "hy", "hz"):
        assert np.array_equal(getattr(expected.state, component),
                              getattr(observed[0].state, component)), component
    assert np.array_equal(expected.time_series, actual.time_series)
    assert np.any(np.asarray(expected.time_series) != 0)
    assert actual.dt == expected.dt


def test_ntff_records_match_run_bit_identically():
    from tests.contracts.run_forward_census import build_o_ntff

    expected = build_o_ntff("uniform").run(
        n_steps=60, devices=devices(), compute_s_params=False, skip_preflight=True)
    actual = build_o_ntff("uniform").forward(
        n_steps=60, distributed=True, devices=devices(), skip_preflight=True)
    assert expected.ntff_data is not None and actual.ntff_data is not None
    assert expected.ntff_box is not None and actual.ntff_box is not None
    assert actual.ntff_data._fields == expected.ntff_data._fields
    for name in expected.ntff_data._fields:
        assert np.array_equal(getattr(actual.ntff_data, name),
                              getattr(expected.ntff_data, name)), name
    assert any(np.any(np.asarray(a)) for a in expected.ntff_data)


def test_conformal_request_refused_by_both_entries():
    def conformal_scene():
        boundary = BoundarySpec(
            x="cpml", y=Boundary(lo="pec", hi="pec", conformal=True), z="cpml")
        sim = Simulation(freq_max=20e9, domain=(.030, .020, .012), dx=.001,
                         cpml_layers=4, boundary=boundary)
        sim.add(Box((.013, .006, .003), (.022, .014, .009)), material="pec")
        sim.add_source((.009, .008, .005), "ez", amplitude_kind="field")
        sim.add_probe((.024, .012, .007), "ez")
        return sim

    with pytest.raises(NotImplementedError, match="conformal_pec") as expected:
        conformal_scene().run(n_steps=8, devices=devices(),
                              compute_s_params=False, skip_preflight=True)
    with pytest.raises(type(expected.value), match="conformal_pec"):
        conformal_scene().forward(n_steps=8, distributed=True,
                                  devices=devices(), skip_preflight=True)


def assert_probe_records(expected, actual):
    expected, actual = np.asarray(expected), np.asarray(actual)
    assert expected.shape == actual.shape
    peak = np.max(np.abs(expected), axis=0)
    assert np.all(peak > 0)
    assert np.all(np.max(np.abs(actual - expected), axis=0) <= 9 * np.spacing(peak.astype(np.float32)))


def port_in_block():
    """The port sees the new medium and the block extends into both slabs."""
    sim = Simulation(freq_max=20e9, domain=(.016, .012, .010), dx=.001,
                     cpml_layers=4, boundary="cpml")
    sim.add_material("block", eps_r=2.3, sigma=.03)
    sim.add(Box((.005, .003, .002), (.011, .009, .008)), material="block")
    sim.add_port((.006, .006, .005), "ez", impedance=50.,
                 waveform=GaussianPulse(f0=12e9, bandwidth=.9))
    sim.add_probe((.007, .006, .005), "ez")
    sim.add_probe((.010, .006, .005), "ez")
    grid = sim._build_grid()
    block = sim._assemble_materials(grid)[0].eps_r > 1
    return sim, block


@pytest.mark.parametrize("jvp", [False, True], ids=["plain", "jvp"])
def test_eps_probe_records(jvp):
    sim, block = port_in_block()
    eps = jnp.where(block, 3.1, 1.)

    def record(**lane):
        def trace(x):
            return sim.forward(eps_override=x, n_steps=128, skip_preflight=True,
                               **lane).time_series

        if jvp:
            return jax.jvp(trace, (eps,), (jnp.ones_like(eps),))[0]
        return trace(eps)

    assert_probe_records(record(checkpoint=False), record(distributed=True, devices=devices()))


@pytest.mark.parametrize("count", [2, 3])
def test_plain_gradient_equals_one_device(count):
    """``jax.grad`` outside ``jax.jit``: only then does a slab on CPU divide by a whole array of cell widths."""
    def energy(eps_r, **lane):
        sim = Simulation(freq_max=15e9, domain=(8e-3,) * 3, dx=1e-3, boundary="pec")
        sim.add_material("block", eps_r=eps_r)
        sim.add(Box((3e-3,) * 3, (5e-3,) * 3), material="block")
        sim.add_source((2e-3,) * 3, "ez", waveform=GaussianPulse(f0=7.5e9, bandwidth=.8))
        sim.add_probe((6e-3,) * 3, "ez")
        return jnp.sum(sim.forward(n_steps=20, checkpoint=False, skip_preflight=True, **lane).time_series ** 2)

    one = jax.grad(energy)(jnp.float32(2.))
    several = jax.grad(partial(energy, distributed=True, devices=host_devices(count)))(jnp.float32(2.))
    assert one != 0
    np.testing.assert_allclose(several, one, rtol=1e-5)


@pytest.mark.parametrize("combined", [False, True], ids=["eps", "eps-sigma-occupancy"])
def test_port_in_overridden_block(combined):
    sim, block = port_in_block()
    values = dict(eps_override=jnp.where(block, 3.1, 1.))
    if combined:
        values.update(sigma_override=jnp.where(block, .17, 0.),
                      pec_occupancy_override=jnp.where(block, .037, 0.))
    options = dict(n_steps=128, skip_preflight=True)

    def energy(inputs, **lane):
        result = sim.forward(**inputs, **options, **lane)
        return jnp.sum(result.time_series ** 2), result.time_series

    evaluate = jax.value_and_grad(energy, has_aux=True)
    (_, expected), one = evaluate(values, checkpoint=False)
    (_, actual), two = evaluate(values, distributed=True, devices=devices())
    assert_probe_records(expected, actual)
    original = sim.forward(**options).time_series
    assert not np.array_equal(actual, original)
    for name, reference in one.items():
        peak = np.max(np.abs(np.asarray(reference)))
        assert np.isfinite(peak) and peak > 0, name
        error = np.max(np.abs(np.asarray(two[name]) - np.asarray(reference)))
        assert error <= 1e-4 * peak, (name, error, peak)


def test_pec_override_keeps_drawn_metal_and_releases_port():
    sim = Simulation(freq_max=20e9, domain=(.016, .012, .010), dx=.001,
                     cpml_layers=4, boundary="cpml")
    sim.add(Box((.009, .004, .003), (.011, .008, .007)), material="pec")
    port = (.006, .006, .005)
    sim.add_port(port, "ez", impedance=50.)
    for pos in (port, (.010, .006, .005), (.008, .006, .005)):
        sim.add_probe(pos, "ez")
    grid = sim._build_grid()
    mask = jnp.zeros(grid.shape, dtype=bool)
    for pos in (port, (.008, .006, .005)):
        mask = mask.at[grid.position_to_index(pos)].set(True)
    options = dict(n_steps=32, skip_preflight=True)
    plain = np.asarray(sim.forward(**options).time_series)
    expected = np.asarray(sim.forward(pec_mask_override=mask, **options).time_series)
    actual = sim.forward(pec_mask_override=mask, distributed=True, devices=devices(), **options)
    assert np.any(plain[:, 2])
    assert_probe_records(expected[:, :1], actual.time_series[:, :1])
    assert not np.any(expected[:, 1:])
    assert not np.any(np.asarray(actual.time_series[:, 1:]))


def test_partial_metal_weights_soft_source_at_seam():
    sim = Simulation(freq_max=20e9, domain=(.016, .012, .010), dx=.001,
                     cpml_layers=4, boundary="cpml")
    point = (.009, .006, .005)
    sim.add_source(point, "ez", amplitude_kind="field")
    sim.add_probe(point, "ez")
    grid = sim._build_grid()
    i, j, k = grid.position_to_index(point)
    assert i == (grid.shape[0] + 1) // 2
    occupancy = jnp.zeros(grid.shape).at[i - 1, j, k].set(.35)
    options = dict(n_steps=24, pec_occupancy_override=occupancy, skip_preflight=True)
    one = sim.forward(**options)
    two = sim.forward(distributed=True, devices=devices(), **options)
    assert_probe_records(one.time_series, two.time_series)
    assert any(d.code == "source_under_design_occupancy" for d in two.diagnostics)


REFUSED = {
    "mu_r_override": jnp.asarray(1.5),
    "design_box": ((.013, .006, .003), (.020, .012, .008)),
    "design_eps_override": jnp.asarray(3.7),
    "design_sigma_override": jnp.asarray(.02),
    "design_occupancy_override": jnp.asarray(.5),
    "design_box_holds_ports": True,
    "rlc_values_override": {0: {"R": 50.0}},
    "checkpoint": True,
    "checkpoint_every": (8, 4),
    "checkpoint_segments": 4,
    "n_warmup": 4,
    "emit_time_series": False,
}


def test_ringdown_without_a_wire_names_the_missing_drive():
    with pytest.raises(RfxRefusal, match=r"needs a wire port .*this model has none"):
        scene().forward(n_steps=8, distributed=True, devices=devices(),
                        skip_preflight=True, ringdown=RingdownSpec())


@pytest.mark.parametrize("keyword", REFUSED)
def test_unsupported_keyword_refused(keyword):
    with pytest.raises(NotImplementedError, match=keyword):
        scene().forward(n_steps=8, distributed=True, devices=devices(),
                        skip_preflight=True, **{keyword: REFUSED[keyword]})


@pytest.mark.parametrize("keyword,works_today", [
    ("design_box", "omit distributed=True"), ("mu_r_override", "omit distributed=True"),
    ("checkpoint_segments", "pass checkpoint_every=n")])
def test_refusal_says_what_works_today(keyword, works_today):
    with pytest.raises(NotImplementedError) as caught:
        scene().forward(n_steps=8, distributed=True, devices=devices(),
                        skip_preflight=True, **{keyword: REFUSED[keyword]})
    message = str(caught.value)
    assert works_today in message and "omit distributed=True" in message
    assert "run_distributed" not in message and "#" not in message


@pytest.mark.parametrize("n_devices", [2, 3])
def test_checkpoint_every_keeps_record_and_gradient_and_saves_memory(n_devices):
    lane = dict(distributed=True, devices=host_devices(n_devices))
    eps = jnp.full(scene(True)._build_grid().shape, 2., jnp.float32)

    def solve(eps, **options):
        return scene(True).forward(n_steps=80, eps_override=eps, skip_preflight=True, **options).time_series

    def loss(eps, **options):
        return jnp.sum(solve(eps, **options) ** 2)

    def evaluate(**options):
        return np.asarray(solve(eps, **options)), np.asarray(jax.grad(partial(loss, **options))(eps))

    def temporary_bytes(**options):
        gradient = jax.jit(jax.grad(partial(loss, **lane, **options)))
        return gradient.lower(eps).compile().memory_analysis().temp_size_in_bytes

    record, gradient = evaluate(**lane, checkpoint_every=9)
    for other in (evaluate(**lane), evaluate(checkpoint_every=9)):
        assert np.max(np.abs(other[1])) > 0
        peaks = np.max(np.abs(other[0]), axis=0)
        assert np.all(peaks > 0)
        assert np.all(np.max(np.abs(record - other[0]), axis=0) <= 9 * np.spacing(peaks))
        assert np.max(np.abs(gradient - other[1])) <= 1e-4 * np.max(np.abs(other[1]))
    assert temporary_bytes(checkpoint_every=9) <= .4 * temporary_bytes()


@pytest.mark.parametrize("family", ["lumped", "wire"])
def test_requested_port_fields_match_one_device_forward(family):
    """Forward reads S from its main record."""
    from tests.contracts.run_forward_census import build_p_lumped, build_p_wire
    from rfx.probes import sparam_driver
    from rfx.optimize_objectives import minimize_s11_at_freq_wave_decomp

    def port_scene():
        """Run's S driver admits an impedance port without a plain source."""
        sim = (build_p_wire if family == "wire" else build_p_lumped)("uniform")
        if family == "wire":
            sim._ports = [pe for pe in sim._ports if pe.impedance != 0]
        return sim

    freqs = np.array([4., 8., 12., 16., 20.]) * 1e9
    expected = port_scene().forward(n_steps=150, port_s11_freqs=freqs,
                                   checkpoint=False, skip_preflight=True)
    observed = []
    steps = []
    original = sparam_driver._distributed_lumped_accumulators
    original_run = distributed_v2.run_distributed

    def capture(*args, **kwargs):
        raw = original(*args, **kwargs)
        if kwargs.get("_main_options") is None:
            observed.append(raw)
        return raw

    def count_steps(*args, **kwargs):
        steps.append(kwargs.get("_source_port_indices"))
        return original_run(*args, **kwargs)

    with patch.object(sparam_driver, "_distributed_lumped_accumulators", capture), \
            patch.object(distributed_v2, "run_distributed", count_steps):
        actual = port_scene().forward(n_steps=150, distributed=True, devices=devices(),
                                     port_s11_freqs=freqs, skip_preflight=True)
    assert len(observed) == 0
    assert len(steps) == 1, steps

    def compare_field(name, value, reference):
        value, reference = np.asarray(value), np.asarray(reference)
        assert value.shape == reference.shape, name
        peak = np.max(np.abs(reference), initial=0)
        error = np.max(np.abs(value.astype(np.complex128) - reference), initial=0)
        assert error <= 1e-4 * peak, (name, error, peak)
        print(f"{family}/{name}: max_relative_difference={error / peak if peak else 0:.12g}")

    compare_field("s_params", actual.s_params, expected.s_params)
    compare_field("freqs", actual.freqs, expected.freqs)
    field = f"{family}_port_sparams"
    native_accs = getattr(expected, field)[0][1]
    driver_accs = getattr(actual, field)[0][1]
    for index, name in ((0, "v_dft"), (1, "i_dft")):
        compare_field(name, driver_accs[index], native_accs[index])
    if family == "wire":
        compare_field("v_port_dft", driver_accs[3], native_accs[3])
    assert getattr(expected, field) is not None
    assert getattr(actual, field) is not None
    reference = port_scene().run(n_steps=150, devices=devices(), compute_s_params=False,
                                 skip_preflight=True).sparam_time_records
    records = actual.sparam_time_records
    assert reference and len(records) == len(reference)
    for record, ref in zip(records, reference, strict=True):
        assert (record.id, record.kind, record.channels) == (ref.id, ref.kind, ref.channels)
        value, ref_samples = np.asarray(record.samples), np.asarray(ref.samples)
        assert value.shape == ref_samples.shape
        for channel in range(ref_samples.shape[1]):
            ulp = float(np.spacing(np.float32(np.max(np.abs(ref_samples[:, channel])))))
            error = float(np.max(np.abs(value[:, channel].astype(np.float64)
                                        - ref_samples[:, channel])))
            assert error <= 9 * ulp, (record.channels[channel], error / ulp)
    other = "lumped_port_sparams" if family == "wire" else "wire_port_sparams"
    assert getattr(actual, other) is None and getattr(expected, other) is None
    objective = minimize_s11_at_freq_wave_decomp(12e9)
    assert np.isfinite(np.asarray(objective(actual)))
    compare_field("objective", objective(actual), objective(expected))
    assert isinstance(actual.settling_witness, dict)


def test_multi_port_forward_requires_one_drive():
    """Several devices read one driven column and leave the others unmeasured; one device measures all."""
    from tests.contracts.run_forward_census import build_p_lumped

    def port_scene(excite_second):
        return build_p_lumped("uniform").add_port(
            (.022, .009, .0055), "ez", impedance=50., excite=excite_second)

    freqs = np.array([4., 8., 12., 16., 20.]) * 1e9
    with pytest.raises(ValueError, match="isolated drive"):
        port_scene(True).forward(n_steps=150, port_s11_freqs=freqs, skip_preflight=True,
                                 distributed=True, devices=devices())

    actual = port_scene(False).forward(n_steps=150, distributed=True, devices=devices(),
                                       port_s11_freqs=freqs, skip_preflight=True)
    reference = port_scene(False).forward(n_steps=150, checkpoint=False,
                                          port_s11_freqs=freqs, skip_preflight=True)
    assert np.isfinite(actual.s_params[:, 0]).all() and np.isnan(actual.s_params[:, 1]).all()
    both = port_scene(True).forward(n_steps=150, checkpoint=False, port_s11_freqs=freqs, skip_preflight=True)
    assert np.isfinite(reference.s_params).all()
    np.testing.assert_allclose(both.s_params, reference.s_params, rtol=0, atol=1e-6)
    peak = np.max(np.abs(reference.s_params[:, 0]))
    np.testing.assert_allclose(actual.s_params[:, 0], reference.s_params[:, 0], rtol=0, atol=1e-4 * peak)


def test_gradient_of_port_s_refused_in_plain_words():
    """jax.grad through port_s11_freqs on this path used to fail inside the S driver
    with a JAX tracer error; it is refused with a reason instead."""
    from tests.contracts.run_forward_census import build_p_lumped
    from rfx.optimize_objectives import minimize_s11_at_freq_wave_decomp

    def loss(eps):
        sim = build_p_lumped("uniform")
        sim.add_material("design", eps_r=eps)
        sim.add(Box((.013, .006, .003), (.020, .012, .008)), material="design")
        result = sim.forward(n_steps=60, distributed=True, devices=devices(),
                             port_s11_freqs=np.array([8e9, 12e9]), skip_preflight=True)
        return minimize_s11_at_freq_wave_decomp(12e9)(result)

    with pytest.raises(NotImplementedError, match="cannot trace this request") as failure:
        jax.grad(loss)(2.0)
    assert isinstance(failure.value.__cause__, (
        jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError))


@pytest.mark.parametrize("options", [{}, {"checkpoint_every": 7}], ids=["default", "segments"])
def test_optimize_runs_on_several_devices_like_on_one(options):
    from rfx.optimize import DesignRegion, optimize
    region = DesignRegion(corner_lo=(.013, .006, .003), corner_hi=(.018, .012, .007), eps_range=(1., 4.))

    def losses(**lane):
        return np.asarray(optimize(scene(), region, lambda r: 1e6 * jnp.sum(r.time_series ** 2), n_iters=3, n_steps=60,
                                   verbose=False, skip_preflight=True, **lane, **options).loss_history)

    one, two = losses(), losses(distributed=True)
    assert one[0] > 0 and one[-1] != one[0]
    np.testing.assert_allclose(two, one, rtol=1e-4)
