"""Follow the strongest resonance on the finest mesh through a mesh study."""

from __future__ import annotations

import math


class ResonanceMetric:
    """Extract each spectrum immediately and select the mode after the last run."""

    def __init__(self, band):
        self.band = None
        if band is not None:
            try:
                lo, hi = map(float, band)
                if isinstance(band, str) or not 0 <= lo < hi < math.inf:
                    raise ValueError
            except (TypeError, ValueError) as error:
                raise ValueError("resonance_band needs two finite frequencies in Hz with 0 <= low < high.") from error
            self.band = (lo, hi)

    def __call__(self, result):
        return [float(mode.freq) for mode in result.find_resonances()]

    def track(self, spacings, spectra):
        """Pair modes that are nearest to each other on a mesh and on the finest one."""
        description = "strongest resonance on the finest mesh"
        lo, hi = self.band or (0, math.inf)
        if self.band is not None:
            description += f" in [{lo:g}, {hi:g}] Hz"

        def refuse(i, reason):
            raise ValueError(
                f"Cannot track the {description} at dx={spacings[i]:g} m. "
                f"{reason} Found frequencies (Hz): {spectra[i]}. "
                "Check the probe, run length and resonance_band."
            )

        def candidates(i):
            modes = [f for f in spectra[i] if 0 < f < math.inf and lo <= f <= hi]
            if not modes:
                refuse(i, "No resonance in range.")
            return modes

        target = candidates(-1)[0]
        description += f" ({target:.9g} Hz)"
        matches = []
        for i in range(len(spacings) - 1):
            freq = min(candidates(i), key=lambda f: abs(f - target))
            partner = min(spectra[-1], key=lambda f: abs(f - freq))
            if partner != target:
                refuse(i, f"The nearest one, {freq:.9g} Hz, belongs to the resonance at "
                          f"{partner:.9g} Hz on the finest mesh.")
            matches.append(freq)
        return [*matches, target], f"Tracking the {description} by nearest frequency."
