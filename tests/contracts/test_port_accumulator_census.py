"""Answer-7 named source exception census and its synthetic widening mutation."""
import pytest

from tests.contracts.port_accumulator_census import census


@pytest.mark.source_scan
def test_only_named_direct_accumulation_exceptions():
    census()


@pytest.mark.source_scan
@pytest.mark.parametrize('source', [
    'def unlisted(acc, term):\n    return acc + term\n',
    'def unlisted(acc, term):\n    return term + acc\n',
    'def unlisted(acc, term):\n    acc += term\n    return acc\n',
    'def unlisted(probe, term):\n    return probe.v_dft + term\n',
    'def unlisted(carry, term):\n    return carry["port_sparam_accs"].at[0].add(term)\n',
    'def unlisted(carry, term):\n    return carry["lumped_sparam_v"].at[0].add(term)\n',
])
def test_synthetic_unlisted_direct_addition_fails_census(source):
    with pytest.raises(AssertionError):
        census({'rfx/measurement/synthetic_port.py': source})
