"""Admission of per-component cell overrides on forward() and the calculators."""
from rfx.errors import RfxUnsupported


def refuse_component_calculator(entry, *overrides):
    """Scalar section and line models require scalar cell overrides."""
    if any(isinstance(v, (tuple, list)) for v in overrides):
        raise RfxUnsupported(
            f"{entry} cannot take CellComponents or a sequence. Use one grid array per override.")


def admit_component_cells(sim, args):
    """Refuse CellComponents where forward() cannot carry it, before preflight."""
    from rfx.core.yee import CellComponents
    from rfx.runners._admission import _differs, _placed

    for key in ("design_sigma_override", "design_eps_override", "mu_r_override"):
        if isinstance(args.get(key), CellComponents):
            raise RfxUnsupported(f"{key} cannot take CellComponents. Use eps_override or "
                                 "sigma_override for per-component cells.")
    inputs = [(name, args.get(name)) for name in ("eps_override", "sigma_override")]
    if not any(isinstance(v, (tuple, list)) for _, v in inputs):
        return
    for name, v in inputs:
        if isinstance(v, (tuple, list)) and not isinstance(v, CellComponents):
            raise ValueError(f"{name} requires one grid array or rfx.CellComponents(x, y, z), "
                             "not a bare tuple or list.")
    conflicts = (
        (args.get("distributed"), "distributed=True"),
        (sim._refinement is not None, "subgridding"),
        (sim._boundary == "upml", "UPML"),
        (args.get("subpixel_smoothing"), "subpixel_smoothing"),
        (sim._boundary_spec.conformal_faces(), "conformal PEC"),
        (any(args.get(key) is not None for key in (
            "design_box", "design_eps_override", "design_sigma_override",
            "design_occupancy_override")), "design_box"),
        (sim._pec_occupancy_model == "kottke" and args.get("pec_occupancy_override") is not None,
         "Kottke occupancy"),
        (sim._interface_eps == "dual_average", "interface_eps='dual_average'"),
        (sim._tfsf is not None, "TF/SF plane wave (including closed_box)"),
        (sim._floquet_ports, "Floquet plane wave"),
        (sim._coaxial_ports, "coaxial port"),
        (sim._waveguide_ports, "waveguide port"),
        (sim._msl_ports, "microstrip port (add_msl_port)"),
        (sim._current_moments is not None, "current-moment monitor"),
        (getattr(sim, "_wall_losses", ()), "wall loss (add_wall_loss)"),
        (any(c.surface_impedance_f0 is not None for c in (*sim._thin_conductors, *sim._pinned_sheets)),
         "surface-impedance sheet"),
        (any(_differs(m.chi3, 0.) for m in _placed(sim)), "Kerr"),
    )
    for active, feature in conflicts:
        if active:
            raise RfxUnsupported(f"CellComponents cannot be used with {feature}. "
                                 "Omit this feature or remove the component overrides.")
    shape = tuple(sim._build_realized_grid().shape)
    for name, value in inputs:
        if value is None:
            continue
        entries = zip("xyz", value, strict=True) if isinstance(value, CellComponents) else [("", value)]
        for axis, leaf in entries:
            if getattr(leaf, "shape", None) != shape:
                label = f"{name}.{axis}" if axis else name
                raise ValueError(f"{label} must have grid.shape {shape}. "
                                 "Use one grid array or rfx.CellComponents of three grid arrays.")
