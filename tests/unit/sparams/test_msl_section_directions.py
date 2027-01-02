"""Directional device capture takes mirrored sections on the port side of the first probe."""

import jax
import numpy as np
import pytest

from rfx import Simulation, Box
from rfx.measurement._msl_section_model import captured_call
from rfx.measurement._msl_section_masks import electric_keep
from rfx.measurement.msl_section_reference import section_reference
from rfx.sources.msl_port import (msl_port_from_entry, msl_probe_x_coords_n,
                                  msl_h_plane_stencil, msl_physical_point)


def _line(direction, *, thick=False):
    length, width, height, cell = .01, .006, .003, .00025
    domain = (length, width, height) if direction.endswith('x') else (width, length, height)
    sim = Simulation(freq_max=5e9, domain=domain, dx=cell, boundary='pec',
                     cpml_layers=0, precision='float64', snap='declared')
    h = .00075 if thick else .0005
    sim.add_material('substrate', eps_r=2.2)
    sim.add(Box((0, 0, 0), (*domain[:2], h)), material='substrate')
    positive = direction.startswith('+')
    feed = .002 if positive else .008
    lower, upper = (feed, length) if positive else (0., feed)
    half_width = .001 if thick else .0005
    sim.add(Box(msl_physical_point(direction, lower, .003 - half_width, h),
                msl_physical_point(direction, upper, .003 + half_width, h + (.00075 if thick else 0.))),
            material='pec')
    sim.add_msl_port(msl_physical_point(direction, feed, .003, 0.),
                     width=2 * half_width, height=h, direction=direction,
                     n_probe_offset=3, n_probe_spacing=2, n_probes=3)
    return sim


def _capture(sim):
    grid = sim._build_realized_grid()
    entries = sim._resolve_msl_probe_entries(grid)
    ports = [msl_port_from_entry(entry) for entry in entries]
    probes = [msl_probe_x_coords_n(grid, port, entry.n_probes, entry.n_probe_offset,
                                   entry.n_probe_spacing) for entry, port in zip(entries, ports)]
    stencils = [msl_h_plane_stencil(grid, port, coordinates[0]) for port, coordinates in zip(ports, probes)]
    _, sections = captured_call(sim, sim.run, section_request=(entries, probes, stencils),
                                n_steps=1, compute_s_params=False, skip_preflight=True)
    return sections[0], stencils[0]


def test_mirrored_device_sections_match_for_all_propagation_directions():
    with jax.enable_x64():
        sections = []
        references = []
        for direction in ('+x', '-x', '+y', '-y'):
            section, _ = _capture(_line(direction))
            sign = 1 if direction.startswith('+') else -1
            feed = section.span['i_feed']
            last = feed + sign * 3
            assert section.sample_index == last - sign
            z, q, _ = section_reference(section, [1e9], dtype=np.complex128)
            sections.append(section)
            references.append(np.stack((z, q)))
        for actual, value in zip(sections[1:], references[1:]):
            for name in ('eps', 'sigma', 'mu', 'pec'):
                np.testing.assert_array_equal(getattr(actual, name), getattr(sections[0], name))
            for a, b in zip(actual.ratios, sections[0].ratios):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(actual.widths, sections[0].widths):
                np.testing.assert_array_equal(a, b)
            assert (actual.ds, actual.dt) == (sections[0].ds, sections[0].dt)
            np.testing.assert_allclose(value, references[0], rtol=1e-12, atol=0)


@pytest.mark.parametrize('direction', ['+x', '-x', '+y', '-y'])
def test_only_the_line_at_the_first_probe_enters_the_section(direction):
    with jax.enable_x64():
        sim = _line(direction)
        low, high = (.0035, .004) if direction.startswith('+') else (.006, .0065)
        sim.add_material('changed_end', eps_r=3.)
        sim.add(Box(msl_physical_point(direction, low, 0., 0.),
                    msl_physical_point(direction, high, .006, .0005)), material='changed_end')
        section, _ = _capture(sim)
        baseline, _ = _capture(_line(direction))
        np.testing.assert_array_equal(section.eps, baseline.eps)
        low, high = (.00175, .00225) if direction.startswith('+') else (.00775, .00825)
        sim.add(Box(msl_physical_point(direction, low, 0., 0.),
                    msl_physical_point(direction, high, .006, .0005)), material='changed_end')
        np.testing.assert_array_equal(_capture(sim)[0].eps, baseline.eps)


def test_conductivity_inside_the_realized_strip_is_no_loss_of_the_line():
    with jax.enable_x64():
        sim = _line('+x', thick=True)
        sim.add_material('buried_conductor', sigma=.01)
        sim.add(Box((.00225, .00275, .001), (.00325, .00325, .00125)), material='buried_conductor')
        section, _ = _capture(sim)
        sigma = np.asarray(section.sigma)
        assert np.any(sigma != 0)
        np.testing.assert_array_equal(sigma[electric_keep(section.pec)], 0.)
