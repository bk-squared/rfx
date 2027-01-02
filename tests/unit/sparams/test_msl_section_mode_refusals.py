"""Named mode refusals and conductor connectivity on the section's PEC graph."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from rfx.errors import RfxUnsupported
from rfx.measurement import _msl_section_solve as section_solve
from rfx.measurement import _msl_section_condition as section_condition
from scipy import sparse
from tests.unit.sparams._section_fixture import referee_section


@pytest.fixture(scope='module')
def section():
    with jax.enable_x64():
        return referee_section()


def _values(section):
    return np.stack((section.eps, section.sigma, section.mu, *section.ratios))


def test_corner_only_touch_is_one_conductor_and_gap_is_two(section):
    masks = section.pec.copy()
    z = section.trace[0]
    y = np.flatnonzero(masks[1, :, z])[-1] + 1
    masks[2, y, z] = True
    joined = replace(section, pec=masks)
    section_solve._Operator(joined, 2e9, _values(joined))
    separated = masks.copy()
    separated[2, y, z] = False
    separated[2, y, z + 2] = True
    with pytest.raises(RfxUnsupported, match='msl_section_multiconductor'):
        section_solve._Operator(replace(section, pec=separated), 2e9, _values(section))


@pytest.mark.parametrize('squared,spacing', [(-1 + 0j, .001), (0j, .001), (4 + 0j, 1.)])
def test_b2_principal_branch_refusal(squared, spacing):
    with pytest.raises(RfxUnsupported, match='msl_reference_singular'):
        section_solve._propagation_root(squared, spacing)


def test_b2_missing_mode_refusal(section, monkeypatch):
    def missing(*args, **kwargs):
        raise RuntimeError('no converged candidate')
    monkeypatch.setattr(section_solve, 'eigs', missing)
    with pytest.raises(RfxUnsupported, match='msl_mode_unresolved'):
        section_solve.host_reference(section, [2e9], _values(section))


def test_b2_ambiguous_mode_refusal(section, monkeypatch):
    original = section_solve.eigs
    def tied(*args, **kwargs):
        roots, vectors = original(*args, **kwargs)
        operator = section_solve._Operator(section, 2e9, _values(section))
        winner = np.argmax(operator._overlap(vectors))
        runner = (winner + 1) % 6
        vectors[:, runner], roots[runner] = vectors[:, winner], roots[winner]
        return roots, vectors
    monkeypatch.setattr(section_solve, 'eigs', tied)
    with pytest.raises(RfxUnsupported, match='msl_mode_ambiguous'):
        section_solve.host_reference(section, [2e9], _values(section))


@pytest.mark.parametrize('kind', ['singular', 'undecided'])
def test_b2_condition_refusal(section, monkeypatch, kind):
    def condition(matrix, **kwargs):
        if kind == 'undecided':
            raise MemoryError('condition decision unavailable')
        return np.array([1. if sparse.issparse(matrix) else 1e12])
    monkeypatch.setattr(section_condition, 'svds', condition)
    name = 'msl_mode_derivative_singular' if kind == 'singular' else 'msl_section_condition_undecided'
    with pytest.raises(RfxUnsupported, match=name):
        section_solve.host_reference(section, [2e9], _values(section), direction=np.ones_like(_values(section)))
