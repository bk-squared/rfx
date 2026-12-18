"""Runtime ring-down settings supplied to NTFF measurement admission."""


def identification_settings():
    """Read public settings at admission time without a reverse layer import."""
    from rfx import ringdown

    return dict(identify_memory_bound_bytes=ringdown.IDENTIFY_MEMORY_BOUND_BYTES,
                pencil_parameter=ringdown.PENCIL_PARAMETER)
