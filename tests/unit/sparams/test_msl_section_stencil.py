"""Fourth-order runs retain the voltage and current reader."""

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxUnsupported
from rfx.measurement.msl_section_reference import require_section_boundaries


@pytest.mark.parametrize("calculator", ["compute_msl_s_matrix", "compute_mixed_s_matrix"])
def test_section_stencil_refusal(calculator):
    sim = Simulation(domain=(0.02, 0.01, 0.005), dx=0.001,
                     freq_max=1e9, boundary="pec", snap="declared", stencil_order=4)
    sim.add_msl_port((0.002, 0.005, 0.0), width=0.002, height=0.001,
                     n_probe_offset=3, n_probe_spacing=2, n_probes=3)
    if calculator == "compute_mixed_s_matrix":
        sim.add_port((0.015, 0.005, 0.001), component="ez", impedance=50.0)
    with pytest.raises(RfxUnsupported, match="msl_section_stencil_order") as caught:
        require_section_boundaries(sim)
    message = str(caught.value)
    assert "stencil_order=2" in message
    assert "raw run()/forward()" in message
    assert sim._stencil_order == 4
    if calculator == "compute_msl_s_matrix":
        sim.add(Box((0., .004, .001), (.02, .006, .001)), material="pec")
        result = sim.compute_msl_s_matrix(n_steps=32, freqs=[1e8])
        assert result.wave_reader == "voltage_current"
        assert "msl_section_stencil_order" in result.wave_reader_reason
        assert np.isfinite(result.S).all()
