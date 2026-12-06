"""The shared delivery sink retains the standard warning interface."""

import inspect
import warnings
from pathlib import Path

import pytest

from rfx.errors import AccuracyWarning
from rfx.preflight import _live


@pytest.mark.parametrize("bound", (False, True))
@pytest.mark.parametrize("message, category, expected", (
    ("default advisory", None, UserWarning),
    ("accuracy advisory", AccuracyWarning, AccuracyWarning),
    ("runtime advisory", RuntimeWarning, RuntimeWarning),
    (UserWarning("existing advisory"), AccuracyWarning, UserWarning),
    (AccuracyWarning("existing accuracy"), None, AccuracyWarning),
    (AccuracyWarning("ignored category"), object(), AccuracyWarning),
))
def test_forwarding_preserves_category_source_and_origin(bound, message, category, expected):
    """A warning instance sets its class; plain text uses the requested category."""
    sink = _live.for_call() if bound else _live
    source = object()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        sink.warn(message, category, 1, source)
    item, = caught
    assert item.category is expected
    assert str(item.message) == str(message)
    if isinstance(message, Warning):
        assert item.message is message
    assert Path(item.filename) == Path(__file__)
    assert item.lineno == line
    assert item.source is source


@pytest.mark.parametrize("bound", (False, True))
@pytest.mark.parametrize("category", (object(), 1, object, int))
def test_invalid_category_matches_standard_warning_refusal(bound, category):
    """The standard library defines the invalid-category exception and text."""
    sink = _live.for_call() if bound else _live
    with pytest.raises(TypeError) as expected:
        warnings.warn("invalid category", category)
    with pytest.raises(TypeError) as actual:
        sink.warn("invalid category", category)
    assert type(actual.value) is type(expected.value)
    assert str(actual.value) == str(expected.value)
