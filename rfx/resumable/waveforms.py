"""Content-bound source recipes."""

from dataclasses import dataclass
import math
from typing import Any

import jax.numpy as jnp
from rfx.sources.sources import GaussianPulse


@dataclass(frozen=True, eq=False)
class TableWaveform:
    """Sample at the nearest index, rounding ties to even.

    Both ordinary and resumable calls return zero when the rounded index
    is outside [0, len(values) - 1].
    """

    values: Any
    dt: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", jnp.asarray(self.values, dtype=jnp.float32))
        object.__setattr__(self, "dt", jnp.float32(self.dt))

    def __call__(self, t: Any) -> Any:
        index = jnp.rint(t / self.dt).astype(jnp.int32)
        if not len(self.values):
            return jnp.zeros_like(index, dtype=self.values.dtype)
        return jnp.where((index >= 0) & (index < len(self.values)), self.values[index], 0.0)


@dataclass(frozen=True)
class DelayedGaussianPulse:
    """Zero-pad a GaussianPulse by a fixed delay in seconds."""

    pulse: GaussianPulse
    delay: float

    def __post_init__(self) -> None:
        if type(self.pulse) is not GaussianPulse:
            raise TypeError("expected an rfx GaussianPulse")
        delay = float(self.delay)
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("delay must be finite and nonnegative")
        object.__setattr__(self, "delay", delay)

    def __call__(self, t: Any) -> Any:
        return jnp.where(t >= self.delay, self.pulse(jnp.maximum(t - self.delay, 0.0)),
                         jnp.asarray(0.0, dtype=float))
