"""Select the voltage and current reader of the microstrip calculator."""


def read_by_voltage_and_current(monkeypatch):
    import numpy as np
    from rfx.measurement import msl_mode_reader

    monkeypatch.setattr(msl_mode_reader, "resolved_frequencies",
                        lambda sections, frequencies: np.zeros(len(frequencies), dtype=bool))


def record_voltage_and_current_only(monkeypatch):
    """As above, and without the whole planes that the mode overlap records."""
    from rfx.errors import RfxUnsupported
    from rfx.measurement import msl_mode_reader

    def refused(sim):
        raise RfxUnsupported("msl_section_refused: this test records voltage and current")

    monkeypatch.setattr(msl_mode_reader, "require_section_boundaries", refused)
