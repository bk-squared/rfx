"""Named selection and aligned storage of per-step DFT plane samples."""

import jax
import jax.numpy as jnp


def dft_plane_shape(grid_shape, axis, region):
    """Validate a half-open crop on the padded grid before indexing the plane."""
    if axis == 0:
        plane_shape = (grid_shape[1], grid_shape[2])
    elif axis == 1:
        plane_shape = (grid_shape[0], grid_shape[2])
    else:
        plane_shape = (grid_shape[0], grid_shape[1])

    if region is not None:
        lo1, hi1, lo2, hi2 = region
        if not (0 <= lo1 < hi1 <= plane_shape[0]
                and 0 <= lo2 < hi2 <= plane_shape[1]):
            raise ValueError(
                f"DFT plane region {region} is outside transverse shape "
                f"{plane_shape}."
            )
        plane_shape = (hi1 - lo1, hi2 - lo2)
    return plane_shape


def time_recorded_dft_selection(sim):
    """Select only plane names declared by the measurement's time witness."""
    names = getattr(sim, "_time_recorded_dft_planes", set())
    missing = names - {entry.name for entry in sim._dft_planes}
    if missing:
        raise ValueError(f"Time-recorded DFT planes are not registered: {sorted(missing)}")
    return tuple(entry.name in names for entry in sim._dft_planes)


def init_plane_records(carry, planes, record_dft, n_steps):
    """Keep plane slots explicit; an unselected slot has no array allocation."""
    planes = planes or ()
    selection = ((record_dft,) * len(planes) if isinstance(record_dft, bool)
                 else tuple(record_dft))
    if len(selection) != len(planes):
        raise ValueError("record_dft must have one selection per DFT plane")
    if any(selection):
        from rfx.model.host_assembly import commit_to_device, target_device_scope
        with target_device_scope(carry) as target:
            carry["dft_time_records"] = commit_to_device(tuple(
                jnp.zeros((n_steps,) + plane.accumulator.shape[1:], dtype=carry["fdtd"].ex.dtype)
                if selection[i] else None for i, plane in enumerate(planes)), target)


def update_plane_records(records, samples, step):
    """Write each retained record from its corresponding plane sample."""
    if len(records) != len(samples):
        raise ValueError("DFT time record slots do not match plane samples")
    return tuple(record.at[step].set(samples[i])
                 if record is not None else None for i, record in enumerate(records))


def named_plane_records(sim, records):
    """Package the selected arrays without truncating or shifting plane names."""
    entries = [entry for entry, selected in zip(
        sim._dft_planes, time_recorded_dft_selection(sim), strict=True) if selected]
    return {entry.name: record for entry, record in zip(entries, records or (), strict=True)}
