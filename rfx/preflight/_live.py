"""Deliver calculator findings with the report's advisory policy."""

import warnings

from rfx.errors import RfxWarning
from rfx.preflight import _common


def warn(message, category=None, stacklevel=1, source=None):
    """Print info once; forward other messages with their category and source."""
    if (not hasattr(message, "severity") or _common.is_preflight_warning(message)
            or message.severity == "error"):
        if not isinstance(message, Warning):
            category = UserWarning if category is None else category
            if not (isinstance(category, type) and issubclass(category, Warning)):
                raise TypeError(f"category must be a Warning subclass, not '{type(category).__name__}'")
            message = category(message)
        warnings.warn(message, RfxWarning, stacklevel=stacklevel + 1, source=source)
    elif message.severity == "info":
        print(f"  [PREFLIGHT] {message}")


class _CallSink:
    """Retain audit warnings and errors while optionally suppressing info prints."""

    def __init__(self, skip_info):
        self.skip_info = skip_info

    def warn(self, message, category=None, stacklevel=1, source=None):
        """Apply the call's info preference without changing warning delivery."""
        if self.skip_info and getattr(message, "severity", None) == "info":
            return
        warn(message, category, stacklevel=stacklevel + 1, source=source)


def for_call(*, skip_info=False):
    """Bind the calculator's skip preference to this invocation's sink."""
    return _CallSink(skip_info)
