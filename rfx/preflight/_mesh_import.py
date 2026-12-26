"""Preflight check of the walls and slots of an imported solid."""

import warnings

from rfx.preflight._common import PreflightWarning, _fmt_len
from rfx.preflight._subjects import finding_subjects


def warn_lost_mesh_features(sim, entry, centres) -> None:
    """Name each wall or slot of a ``MeshShape`` that lies between two cell centres of the domain."""
    interior = tuple(line[(line > 0) & (line < extent)] for line, extent in zip(centres[:3], sim._domain))
    for index, kind, where, left, right in entry.shape._unsampled_intervals(interior):
        name = "xyz"[index]
        point = ", ".join(_fmt_len(value) for value in where)
        warnings.warn(PreflightWarning(
            f"MeshShape '{entry.material_name}' misses a {kind} along {name} at ({point}). "
            f"Both neighbouring cell centres ({name}={_fmt_len(left)} and "
            f"{_fmt_len(right)}, spacing {_fmt_len(right - left)}) have "
            f"the opposite occupancy. "
            f"Refine the {name} spacing to resolve the wall or slot.",
            **finding_subjects(sim, objects=(entry,)),
            code="mesh_import_underresolved", source="_validate_mesh_quality"),
            stacklevel=4)
