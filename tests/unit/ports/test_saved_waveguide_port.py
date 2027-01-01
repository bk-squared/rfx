"""A saved waveguide port is judged the same on another machine, and a retimed one is refused."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.model import waveguide_modes as wm

A, B = 0.02286, 0.01016
FREQS = np.linspace(8e9, 12e9, 5)


@pytest.fixture(scope="module")
def port():
    sim = Simulation(freq_max=12e9, domain=(0.08, A, B), dx=A / 12, cpml_layers=8, snap="declared",
                     boundary=dict(x="cpml", y="pec", z="pec"))
    sim.add_waveguide_port(0.02, direction="+x", y_range=(0.0, A), z_range=(0.0, B),
                           freqs=FREQS, f0=10e9, bandwidth=0.4, name="p")
    return sim._build_waveguide_port_config(sim._waveguide_ports[0], sim._build_grid(),
                                            jnp.asarray(FREQS), 2000)


@pytest.mark.parametrize("seed", range(3))
def test_a_table_built_on_another_cpu_path_is_accepted(port, seed):
    e, h = wm.incident_tables_uncut(port)
    rng = np.random.default_rng(seed)
    saved = {}
    for name, table in (("e_inc_table", e), ("h_inc_table", h)):
        dtype = np.asarray(getattr(port, name)).dtype
        other = table[:2000] + rng.integers(-2, 3, 2000) * 2.2e-16 * np.max(np.abs(table))
        saved[name] = other.astype(dtype)
    assert not np.array_equal(saved["e_inc_table"], port.e_inc_table)
    assert wm.incident_tables_uncut(port._replace(**saved))


@pytest.mark.parametrize("change", [1e-6, 1e-2])
@pytest.mark.parametrize("field", ["src_t0", "src_tau", "src_fcen"])
def test_a_port_whose_timing_changed_without_its_tables_is_refused(port, field, change):
    with pytest.raises(ValueError, match="cannot be judged"):
        wm.incident_tables_uncut(port._replace(**{field: getattr(port, field) * (1 + change)}))


def test_drive_left_after_the_rebuilt_table_is_refused(port):
    _, h = wm.incident_tables_uncut(port)
    longer = np.zeros(len(h) + 8, np.asarray(port.h_inc_table).dtype)
    longer[:len(h)] = h
    assert wm.incident_tables_uncut(port._replace(h_inc_table=longer))
    longer[-1] = 1e-20
    with pytest.raises(ValueError, match="cannot be judged"):
        wm.incident_tables_uncut(port._replace(h_inc_table=longer))
