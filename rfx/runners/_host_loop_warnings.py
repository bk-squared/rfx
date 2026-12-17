"""Warnings shared by the uniform and graded host loops."""

import warnings

from rfx._warning_origin import user_stacklevel
from rfx.errors import ConfigurationWarning


def warn_unused_checkpoint(path: str) -> None:
    warnings.warn(
        f"Simulation.run ignores checkpoint=True on the {path} path. "
        "This forward-only host loop runs without gradient checkpointing.",
        ConfigurationWarning, stacklevel=user_stacklevel(),
    )
