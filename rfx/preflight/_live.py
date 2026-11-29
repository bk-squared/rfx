"""Deliver calculator findings with the report's advisory policy."""

import warnings

from rfx.preflight import _common


def warn(item, *, stacklevel=1):
    """Print info once; retain error delivery and warn for report advisories."""
    if _common.is_preflight_warning(item) or getattr(item, "severity", None) == "error":
        warnings.warn(item, stacklevel=stacklevel + 1)
    elif getattr(item, "severity", None) == "info":
        print(f"  [PREFLIGHT] {item}")
