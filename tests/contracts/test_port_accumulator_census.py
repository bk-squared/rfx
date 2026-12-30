"""Answer-7 named source exception census."""
import pytest

from tests.contracts.port_accumulator_census import census


@pytest.mark.source_scan
def test_only_named_direct_accumulation_exceptions():
    census()
