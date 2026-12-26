"""Preserve whether the caller declared a boundary when rebuilding a model."""
from rfx.boundaries.spec import Boundary, BoundarySpec, declared_name


def with_declared_names(document):
    """``document`` with the names in its boundary section read as the declaration reads them.

    The exporters project a design document without building a ``BoundarySpec`` from it.
    """
    def read(value):
        return {key: read(item) for key, item in value.items()} if isinstance(value, dict) else declared_name(value)

    if not isinstance(document, dict) or "boundary" not in document:
        return document
    return {**document, "boundary": read(document["boundary"])}


def constructor_boundary(sim):
    from rfx.boundaries.features import boundary_was_explicit
    from rfx.boundaries.model import DEFAULT_BOUNDARY, refresh_boundary_model
    refresh_boundary_model(sim)
    if sim._boundary_explicit is None:
        return resolved_guide_spec(sim)
    open_tfsf = sim._tfsf is not None and not sim._tfsf.closed_box
    if (sim._floquet_ports or open_tfsf) and sim._boundary_spec is scalar_spec(sim):
        return str(sim._boundary) if boundary_was_explicit(sim) else DEFAULT_BOUNDARY
    return sim._boundary_spec if boundary_was_explicit(sim) else DEFAULT_BOUNDARY


def resolved_guide_spec(sim):
    """Resolve only main's zero-pad full-guide faces, preserving port depths."""
    if sim._uses_nonuniform_mesh or not sim._waveguide_ports:
        return sim._boundary_spec
    payload = sim._boundary_spec.to_dict()
    for face in sim._build_grid()._waveguide_admission[0]:
        axis, side = face.split("_")
        if payload[axis][side] == "cpml":
            payload[axis][side] = "pec"
            payload[axis].pop(side + "_thickness", None)
    return BoundarySpec.from_dict(payload)


def export_spec(sim):
    return resolved_guide_spec(sim) if sim._boundary_explicit is False else sim._boundary_spec


def face_label(sim):
    """The kind that all faces share, else ``"mixed"``, and the kind of each face, as the run solves them.

    A plane wave or a Floquet port turns undeclared side faces periodic, and an undeclared
    waveguide wall is metal. A 2-D model has no z faces: they read ``"invariant"``.
    """
    from rfx.boundaries.depths import Kind, simulation_face_depths
    absorber = {f"{axis}_{side}": kind for axis, side, kind in sim._boundary_spec.faces()}
    faces = {face.name: absorber[face.name] if face.kind is Kind.ABSORBER else face.kind.value.lower()
             for face in simulation_face_depths(sim)}
    if sim._mode != "3d":
        faces.update(z_lo="invariant", z_hi="invariant")
    kinds = set(faces.values()) - {"invariant"}
    return (kinds.pop() if len(kinds) == 1 else "mixed"), faces


def restore_legacy_boundary(sim):
    """Main's documents cannot say whether cpml was explicitly passed.

    None records that unknown provenance internally, without a format field.
    Keep the historical document on re-export, and its zero-depth walls on
    execution. Rebuilds receive the equivalent resolved PEC declaration.
    """
    if resolved_guide_spec(sim) != sim._boundary_spec:
        sim._boundary_explicit = None
    return sim


def predict_legacy_spec(boundary, pec_faces, periodic_axes):
    """Reproduce the legacy scalar/PEC/periodic constructor declaration."""
    axes = {}
    for axis in "xyz":
        if axis in periodic_axes:
            axes[axis] = Boundary(lo="periodic", hi="periodic")
        else:
            lo = "pec" if f"{axis}_lo" in pec_faces else boundary
            hi = "pec" if f"{axis}_hi" in pec_faces else boundary
            axes[axis] = Boundary(lo=lo, hi=hi)
    return BoundarySpec(x=axes["x"], y=axes["y"], z=axes["z"])


def declared_side_faces(sim) -> dict:
    """The design entry that tells absorbing faces declared one by one from ``boundary="cpml"``.

    An open plane wave solves its side faces periodic only where none is declared. The two
    declarations give one face spec, so the document names the first; it is empty otherwise.
    """
    open_tfsf = sim._tfsf is not None and not sim._tfsf.closed_box
    ambiguous = (open_tfsf and sim._boundary_spec is not scalar_spec(sim) and sim._boundary == "cpml"
                 and predict_legacy_spec("cpml", (), "") == sim._boundary_spec)
    return {"faces_declared": True} if ambiguous else {}


def design_constructor_boundary(spec, scalar, pec_faces, *, keeps_shorthand):
    """Preserve absorber shorthand for Floquet and open TF/SF design documents.

    Both replace the shorthand's lateral faces (Floquet registration adds
    periodic axes later). Rebuilding this scalar as an explicit spec would
    invent a declaration of absorbing lateral faces.
    """
    if (keeps_shorthand and scalar == "cpml" and not pec_faces
            and predict_legacy_spec(scalar, pec_faces, "") == spec):
        return scalar
    return spec


def legacy_spec(sim):
    """Expand the constructor's scalar and remember its original face spec.

    ``sim._boundary`` stays a plain ``str``: writers such as h5py refuse a
    ``str`` subclass. The expansion is kept beside it, keyed to the
    scalar it came from; deepcopy keeps both and their shared spec reference.
    """
    sim._boundary = str(sim._boundary)
    spec = predict_legacy_spec(sim._boundary, sim._pec_faces, sim._periodic_axes)
    sim._boundary_scalar_spec = (sim._boundary, spec) if sim._boundary == "cpml" else None
    return spec


def scalar_spec(sim):
    """The face spec the current absorber scalar expanded to, or None.

    None once ``sim._boundary`` no longer holds the scalar that was expanded.
    """
    entry = getattr(sim, "_boundary_scalar_spec", None)
    return entry[1] if entry is not None and entry[0] == sim._boundary else None
