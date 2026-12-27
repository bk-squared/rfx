"""Declared-span validation of the masks collected by the shared builder."""
from rfx.core.jax_utils import is_tracer
from rfx.geometry.rasterize_grid import assert_declared_span_is_filled, drawn_high_faces


def check_pad_fill(sim, grid, geometry_masks, *, record=None, conductors=None):
    """Use the same projected hi-face rule on uniform and graded grids."""
    from rfx.preflight._not_judged import not_judged
    if sim._boundary != "cpml" or sim._cpml_layers <= 0:
        return
    from rfx.geometry.cross_section import section_entries
    sections = section_entries(sim, grid)
    masks = dict(geometry_masks)
    from rfx.geometry.composite import entry_labels
    labels = entry_labels(sim)
    for i, entry in enumerate(sim._geometry):
        mask = masks.get(id(entry))
        if is_tracer(mask):
            not_judged(None, "report_pad_fill")
        if mask is not None and not is_tracer(mask):
            before = len(record) if record is not None else 0
            assert_declared_span_is_filled(
                entry.material_name, sections[i].shape, mask, grid,
                drawn_high_faces(grid, sim._unresolved_domain), record=record)
            for row in (() if record is None else record[before:]):
                row["subject"] = labels[i]
    for entity in getattr(conductors, 'stamped_entities', ()):
        if entity.kind == 'material':
            before = len(record) if record is not None else 0
            assert_declared_span_is_filled(entity.entity_id, entity.shape,
                entity.cells, grid, drawn_high_faces(grid, sim._unresolved_domain), record=record)
            for row in (() if record is None else record[before:]):
                row["subject"] = entity.entity_id


def report_pad_fill(sim, issues):
    """Expose the audit object's findings without assembling a second model."""
    from rfx.preflight._common import PreflightIssue
    from rfx.preflight._subjects import finding_subjects
    ctx = sim._campaign_ctx()
    realized = None if ctx.error else ctx.realized()
    for row in getattr(realized, "pad_fill_findings", ()):
        issues.append(PreflightIssue(
            f"{row['entity']!r} is declared out to the {row['face']} face but "
            f"its rasterized mask stops {row['empty_interior_nodes']} interior "
            "nodes short; the absorber pad would hold vacuum.",
            **finding_subjects(sim, objects=(row["subject"],)),
            severity="error", code="declared-span-short-of-padded-face"))
