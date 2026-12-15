"""The uniform Yee loop refuses a non-uniform grid on every public low-level route.

rfx.run, rfx.run_until_decay, the waveguide extractors in
rfx.measurement.waveguide_s and the eager wire/lumped S extractors used to step a
NonUniformGrid with the scalar dx:
with a conductor stamp on a z-graded grid rfx.run reached max |E| 2.6e23 after
800 steps where the flat profile gave 3.1e-5, and run_until_decay's default
monitor failed with an AttributeError (rfx-archive census, bk-squared/rfx#3475).
extract_s_matrix_wire read |S21| 0.0116 on the graded profile and 0.0030 on the
flat one.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
import rfx.measurement.waveguide_s as waveguide_s
from rfx.measurement.probes import extract_s_matrix
from rfx.core.yee import init_materials
from rfx.errors import RfxUnsupported
from rfx.model.graded_grid import make_nonuniform_grid
from rfx.sources.sources import GaussianPulse, LumpedPort, WirePort

H = 0.002
MESSAGE = "uniform Yee loop .* steps a uniform Grid only; it was given a NonUniformGrid"


def graded(domain, cpml_axes="xyz", layers=6):
    dz = np.array([0.0012] * 4 + [0.0024] * 8) * (domain[2] / 0.024)
    return make_nonuniform_grid(domain[:2], dz, H, layers, domain=domain, cpml_axes=cpml_axes)


def pulse(t):
    x = (t - 45e-12) / 12e-12
    return x * jnp.exp(-x * x)


@pytest.mark.parametrize("route", ["run", "run_until_decay_monitor", "run_until_decay_default"])
def test_direct_loops_refuse_a_graded_grid(route):
    grid = graded((0.024, 0.024, 0.024))
    materials = init_materials(grid.shape)
    source = rfx.make_source(grid, (0.006, 0.012, 0.003), "ez", pulse, 40)
    probe = rfx.make_probe(grid, (0.018, 0.012, 0.003), "ez")
    kwargs = dict(boundary="cpml", sources=[source], probes=[probe])
    with pytest.raises(RfxUnsupported, match=MESSAGE):
        if route == "run":
            rfx.run(grid, materials, 40, **kwargs)
        else:
            rfx.run_until_decay(
                grid, materials, max_steps=40, min_steps=40, check_interval=20,
                monitor_position=(0.018, 0.012, 0.003) if route.endswith("monitor") else None,
                **kwargs)


@pytest.mark.parametrize("name", [
    "extract_waveguide_s_matrix", "extract_multimode_s_matrix",
    "extract_waveguide_s_matrix_flux", "extract_waveguide_s_params_normalized",
    "extract_multimode_s_matrix_flux"])
def test_waveguide_extractors_refuse_a_graded_grid(name):
    grid = graded((0.064, 0.032, 0.024), cpml_axes="x", layers=8)
    materials = init_materials(grid.shape)
    configs = [
        rfx.init_waveguide_port(
            rfx.WaveguidePort(x_index=index, y_slice=(0, 16), z_slice=(0, 12), a=0.032, b=0.024,
                              direction=direction, x_position=position),
            grid, jnp.array([6e9]), f0=6e9, bandwidth=0.8, probe_offset=6, ref_offset=3,
            dft_total_steps=40, dt=grid.dt)
        for index, direction, position in ((12, "+x", 0.008), (36, "-x", 0.056))]
    multimode = "multimode" in name
    args = [grid, materials] + ([materials] if name.endswith(("flux", "normalized")) else [])
    ports = [[config] for config in configs] if multimode else configs
    with pytest.raises(RfxUnsupported, match=MESSAGE):
        getattr(waveguide_s, name)(*args, ports, 40, cpml_axes="x")


@pytest.mark.parametrize("n_steps", [40, None])
@pytest.mark.parametrize("kind", ["wire", "lumped"])
def test_eager_s_extractors_refuse_a_graded_grid(kind, n_steps):
    grid = graded((0.024, 0.024, 0.024))
    materials = init_materials(grid.shape)
    pulse_5ghz = GaussianPulse(f0=5e9, bandwidth=0.8)
    if kind == "wire":
        ports = [WirePort(start=(x, 0.012, 0.0048), end=(x, 0.012, 0.0096), component="ez",
                          impedance=50.0, excitation=pulse_5ghz) for x in (0.008, 0.016)]
        call = rfx.extract_s_matrix_wire
    else:
        ports = [LumpedPort(position=(x, 0.012, 0.0072), component="ez", impedance=50.0,
                            excitation=pulse_5ghz) for x in (0.008, 0.016)]
        call = extract_s_matrix
    with pytest.raises(RfxUnsupported, match="eager S-parameter loop .* steps a uniform Grid only"):
        call(grid, materials, ports, jnp.array([5e9]), n_steps, boundary="cpml")
