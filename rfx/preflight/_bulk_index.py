"""Index bound and skin depth of one drawn body, for the mesh check."""
from rfx.errors import RfxRefusal
from rfx.preflight._common import PreflightWarning, _fmt_freq, _fmt_len
from rfx.preflight._subjects import finding_subjects


def bulk_index(sim, mat, entry, dims, cell_sizes, _w):
    """Largest phase index of the body's material up to ``freq_max``, or None when it cannot be judged."""
    from rfx.model.phase_resolution import bulk_skin_depth, phase_bound

    index = None
    try:
        index = max(1., phase_bound(mat, sim._freq_max))
        depth = bulk_skin_depth(mat, sim._freq_max)
    except RfxRefusal as exc:
        depth = None
        _w.warn(PreflightWarning(
            f"Material resolution for {entry.material_name!r} cannot be judged. {exc}",
            **finding_subjects(sim, objects=(entry,)), code="mesh_resolution",
            source="_validate_mesh_quality"), stacklevel=4)
    if depth is not None and min(dims) > 0 and depth < max(cell_sizes):
        i = cell_sizes.index(max(cell_sizes))
        pitch = cell_sizes[i]
        _w.warn(PreflightWarning(
            f"Bulk '{entry.material_name}' skin depth at {_fmt_freq(sim._freq_max)} "
            f"is {_fmt_len(depth)} ({depth/pitch:.3g} cells on {'xyz'[i]}, "
            f"pitch {_fmt_len(pitch)}). Absorbed power may be unreliable. "
            "Refine across the penetrating field. For an opaque PEC wall "
            "consider add_wall_loss. For a sheet consider "
            "add_thin_conductor(..., surface_impedance_f0=...).",
            **finding_subjects(sim, objects=(entry,)), code="mesh_resolution",
            source="_validate_mesh_quality"), stacklevel=4)
    return index
