"""Build an rfx :class:`~rfx.api.Simulation` from a config dict / YAML file.

This is a thin declarative front-end over the public builder API. It calls
``Simulation(...)``, ``add_material``, ``add`` (geometry), ``add_port`` /
``add_source``, and ``add_probe`` in that order, converting host-side
values (lists -> tuples, freq ranges -> arrays) before they reach the
builder. No physics lives here.

MVP scope: uniform-grid 3D microstrip / patch. Everything outside that
(waveguide / coaxial / Floquet ports, nonuniform / subgridding, DFT planes,
non-box shapes) raises a clear :class:`NotImplementedError` at the relevant
key so the boundary is obvious.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from rfx.api import Simulation
from rfx.api._validators import _require_flag
from rfx.errors import ConfigurationWarning

from ._shapes import _SUPPORTED_SHAPES, shape_from_config
from ._values import as_count, as_number
from ._waveforms import waveform_from_config

_KNOWN_TOP_KEYS = {
    "frequency",
    "domain",
    "boundary",
    "cpml_layers",
    "dx",
    "mode",
    "precision",
    "snap",
    "materials",
    "geometry",
    "thin_conductors",
    "sources",
    "probes",
    "execution",
}

_DEFERRED_SOURCE_TYPES = {
    "waveguide": "add_waveguide_port",
    "coaxial": "add_coaxial_port",
    "floquet": "add_floquet_port",
    "msl": "add_msl_port",
    "tfsf": "add_tfsf_source",
}


def _require(cfg: dict, key: str, ctx: str):
    if key not in cfg:
        raise KeyError(f"{ctx} is missing required key {key!r}")
    return cfg[key]


def _as_xyz(value, ctx: str) -> tuple[float, float, float]:
    """Coerce a 3-element list/tuple to a float ``(x, y, z)`` tuple."""
    try:
        seq = tuple(as_number(v, ctx) for v in (() if isinstance(value, str) else value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{ctx} must be a 3-number list, got {value!r}") from exc
    if len(seq) != 3:
        raise ValueError(f"{ctx} must have exactly 3 numbers, got {value!r}")
    return seq


def _build_simulation_kwargs(cfg: dict) -> dict:
    """Translate the top-level config block into ``Simulation(...)`` kwargs."""
    unknown = set(cfg) - _KNOWN_TOP_KEYS
    if unknown:
        raise KeyError(
            f"Unknown top-level config key(s) {sorted(unknown)}; "
            f"supported: {sorted(_KNOWN_TOP_KEYS)}"
        )

    frequency = _require(cfg, "frequency", "config")
    if not isinstance(frequency, dict) or "freq_max" not in frequency:
        raise KeyError("config 'frequency' must be a mapping with key 'freq_max'")
    _freq_unknown = set(frequency) - {"freq_max"}
    if _freq_unknown:
        raise KeyError(
            f"frequency: unknown key(s) {sorted(_freq_unknown)}; "
            f"only 'freq_max' is accepted here"
        )
    freq_max = as_number(frequency["freq_max"], "frequency 'freq_max'")

    domain_cfg = _require(cfg, "domain", "config")
    if isinstance(domain_cfg, dict):
        _dom_unknown = set(domain_cfg) - {"x", "y", "z"}
        if _dom_unknown:
            raise KeyError(
                f"domain: unknown key(s) {sorted(_dom_unknown)}; "
                f"allowed: 'x', 'y', 'z'"
            )
        for _axis in ("x", "y", "z"):
            if _axis not in domain_cfg:
                raise KeyError(
                    f"domain: missing required axis {_axis!r}; "
                    f"got keys {sorted(domain_cfg)}"
                )
        domain = _as_xyz(
            [domain_cfg["x"], domain_cfg["y"], domain_cfg["z"]],
            "config 'domain'",
        )
    else:
        domain = _as_xyz(domain_cfg, "config 'domain'")

    kwargs: dict = {"freq_max": freq_max, "domain": domain}

    if "boundary" in cfg:
        boundary = cfg["boundary"]
        if not isinstance(boundary, str):
            raise NotImplementedError(
                "config 'boundary' supports only the scalar strings "
                "'pec' or 'cpml'; BoundarySpec / per-face boundaries "
                "must be built via the Python API."
            )
        kwargs["boundary"] = boundary
    if "cpml_layers" in cfg:
        kwargs["cpml_layers"] = as_count(cfg["cpml_layers"], "config 'cpml_layers'")
    if "dx" in cfg and cfg["dx"] is not None:
        kwargs["dx"] = as_number(cfg["dx"], "config 'dx'")
    if "mode" in cfg:
        kwargs["mode"] = str(cfg["mode"])
    if "precision" in cfg:
        kwargs["precision"] = str(cfg["precision"])

    if "snap" in cfg:
        kwargs["snap"] = cfg["snap"]

    return kwargs


def _add_materials(sim: Simulation, materials_cfg) -> None:
    if materials_cfg is None:
        return
    if not isinstance(materials_cfg, dict):
        raise TypeError(
            f"config 'materials' must be a mapping name->props, got "
            f"{type(materials_cfg).__name__}"
        )
    allowed = {"eps_r", "sigma", "mu_r", "chi3"}
    for name, props in materials_cfg.items():
        props = props or {}
        if not isinstance(props, dict):
            raise TypeError(
                f"material {name!r} props must be a mapping, got "
                f"{type(props).__name__}"
            )
        unknown = set(props) - allowed
        if unknown:
            raise KeyError(
                f"material {name!r} has unsupported key(s) {sorted(unknown)}; "
                f"allowed: {sorted(allowed)}"
            )
        sim.add_material(str(name), **{k: as_number(v, f"material {name!r} {k!r}") for k, v in props.items()})


def _entry_shape(entry, ctx: str, properties: tuple[str, ...]):
    """Validate declaration keys while preserving unsupported-shape diagnostics."""
    if not isinstance(entry, dict):
        raise TypeError(f"{ctx} must be a mapping, got {type(entry).__name__}")
    allowed = {"shape", "bounds", *properties}
    unknown = set(entry) - allowed
    if unknown and ("shape" not in entry or entry["shape"] in _SUPPORTED_SHAPES):
        raise KeyError(
            f"{ctx} has unsupported key(s) {sorted(unknown, key=repr)}. "
            f"Allowed keys are {sorted(allowed)}"
        )
    return shape_from_config(entry)


def _add_geometry(sim: Simulation, geometry_cfg) -> None:
    if geometry_cfg is None:
        return
    if not isinstance(geometry_cfg, list):
        raise TypeError(
            f"config 'geometry' must be a list of shapes, got "
            f"{type(geometry_cfg).__name__}"
        )
    for i, entry in enumerate(geometry_cfg):
        ctx = f"geometry[{i}]"
        shape = _entry_shape(entry, ctx, ("material",))
        material = _require(entry, "material", ctx)
        sim.add(shape, material=str(material))


def _add_thin_conductors(sim: Simulation, tc_cfg) -> None:
    """``thin_conductors:`` — sheet declarations.

    A sheet is a footprint on ONE node plane with zero thickness, so the
    front end needs a way to say it: a Box drawn with ``lo == hi`` on its
    normal axis, plus either ``sigma_bulk`` (a PEC or DC-fold sheet) or
    ``surface_impedance_f0`` (a Leontovich lossy sheet). For DC films,
    ``thickness`` sets the sheet resistance independently of the footprint.

    Example::

        thin_conductors:
          - shape: box
            bounds: [[0.0, 0.0, 0.0016], [0.02, 0.02, 0.0016]]
            sigma_bulk: 5.8e7
    """
    if tc_cfg is None:
        return
    if not isinstance(tc_cfg, list):
        raise TypeError(
            f"config 'thin_conductors' must be a list of sheets, got "
            f"{type(tc_cfg).__name__}")
    properties = ("sigma_bulk", "thickness", "eps_r", "surface_impedance_f0")
    for i, entry in enumerate(tc_cfg):
        ctx = f"thin_conductors[{i}]"
        shape = _entry_shape(entry, ctx, properties)
        kwargs = {}
        for key in properties:
            if key in entry and entry[key] is not None:
                kwargs[key] = as_number(entry[key], f"{ctx} {key!r}")
        if "sigma_bulk" not in kwargs and "surface_impedance_f0" not in kwargs:
            raise ValueError(
                f"{ctx}: a thin conductor needs either sigma_bulk (a PEC or "
                "DC-fold sheet) or surface_impedance_f0 (a Leontovich lossy "
                "sheet); neither was given.")
        sim.add_thin_conductor(shape, **kwargs)
        _name_default_thickness(ctx, kwargs, sim._thin_conductors[-1])


def _name_default_thickness(ctx, given, film) -> None:
    """Say which thickness sets the resistance of a DC film whose entry gives none."""
    from rfx.materials.thin_conductor import _PEC_SIGMA_THRESHOLD
    if "thickness" in given or "surface_impedance_f0" in given or not (
            given["sigma_bulk"] * film.thickness > 0 and given["sigma_bulk"] < _PEC_SIGMA_THRESHOLD):
        return
    warnings.warn(
        f"{ctx}: no thickness given, so the default of {film.thickness * 1e6:.3g} um (1 oz copper) is used and the "
        f"film has {film.sheet_resistance:.4g} ohm per square. Give thickness for another film.",
        ConfigurationWarning, stacklevel=2)


def _add_sources(sim: Simulation, sources_cfg) -> None:
    if sources_cfg is None:
        return
    if not isinstance(sources_cfg, list):
        raise TypeError(
            f"config 'sources' must be a list, got {type(sources_cfg).__name__}"
        )
    for i, entry in enumerate(sources_cfg):
        ctx = f"sources[{i}]"
        if not isinstance(entry, dict):
            raise TypeError(f"{ctx} must be a mapping, got {type(entry).__name__}")
        stype = entry.get("type", "port")
        if stype in _DEFERRED_SOURCE_TYPES:
            raise NotImplementedError(
                f"{ctx}: source type {stype!r} is not supported by the config "
                f"CLI v1. Use the Python API "
                f"({_DEFERRED_SOURCE_TYPES[stype]}) for it."
            )
        if stype not in ("port", "source"):
            raise NotImplementedError(
                f"{ctx}: unknown source type {stype!r}. Supported: "
                f"'port' (lumped) and 'source' (soft point source)."
            )

        position = _as_xyz(_require(entry, "position", ctx), f"{ctx} 'position'")
        component = str(entry.get("component", "ez"))
        waveform_cfg = entry.get("waveform")
        waveform = waveform_from_config(waveform_cfg) if waveform_cfg else None

        if stype == "source":
            extra = set(entry) - {
                "type", "position", "component", "waveform", "amplitude_kind",
            }
            if extra:
                raise KeyError(
                    f"{ctx}: soft source got unsupported key(s) {sorted(extra)}"
                )
            amplitude_kind = entry.get("amplitude_kind")
            if amplitude_kind is not None:
                amplitude_kind = str(amplitude_kind)
            sim.add_source(
                position, component, waveform=waveform,
                amplitude_kind=amplitude_kind,
            )
            continue

        extra = set(entry) - {
            "type", "position", "component", "waveform",
            "impedance", "extent", "radius", "excite", "direction",
        }
        if extra:
            raise KeyError(
                f"{ctx}: lumped port got unsupported key(s) {sorted(extra)}"
            )
        port_kwargs: dict = {"impedance": as_number(entry.get("impedance", 50.0), f"{ctx} 'impedance'")}
        if "extent" in entry and entry["extent"] is not None:
            port_kwargs["extent"] = as_number(entry["extent"], f"{ctx} 'extent'")
        if "radius" in entry and entry["radius"] is not None:
            port_kwargs["radius"] = as_number(entry["radius"], f"{ctx} 'radius'")
        if "excite" in entry:
            port_kwargs["excite"] = _require_flag(f"{ctx} 'excite'", entry["excite"])
        if "direction" in entry and entry["direction"] is not None:
            port_kwargs["direction"] = str(entry["direction"])
        if waveform is not None:
            port_kwargs["waveform"] = waveform
        sim.add_port(position, component, **port_kwargs)


def _add_probes(sim: Simulation, probes_cfg) -> None:
    if probes_cfg is None:
        return
    if not isinstance(probes_cfg, list):
        raise TypeError(
            f"config 'probes' must be a list, got {type(probes_cfg).__name__}"
        )
    for i, entry in enumerate(probes_cfg):
        ctx = f"probes[{i}]"
        if not isinstance(entry, dict):
            raise TypeError(f"{ctx} must be a mapping, got {type(entry).__name__}")
        extra = set(entry) - {"position", "component"}
        if extra:
            raise KeyError(f"{ctx}: probe got unsupported key(s) {sorted(extra)}")
        position = _as_xyz(_require(entry, "position", ctx), f"{ctx} 'position'")
        component = str(entry.get("component", "ez"))
        sim.add_probe(position, component)


def execution_to_run_kwargs(execution_cfg) -> dict:
    """Translate the ``execution`` block into ``Simulation.run`` kwargs.

    The runner uses ``s_param_freqs`` (an explicit frequency array), not the
    ``s_param_freq_start/end/n_freqs`` triple from the config sketch, so the
    range is materialised into a numpy array host-side here.

    ``n_steps`` and ``num_periods`` are mutually exclusive override levers in
    :meth:`~rfx.api.Simulation.run`: when ``n_steps`` is given it wins and
    ``num_periods`` is ignored by the runner; when only ``num_periods`` is
    given the runner auto-computes the step count.  If the YAML provides
    both, both flow through and the runner's precedence (``n_steps`` first)
    governs.
    """
    if execution_cfg is None:
        return {}
    if not isinstance(execution_cfg, dict):
        raise TypeError(
            f"config 'execution' must be a mapping, got "
            f"{type(execution_cfg).__name__}"
        )
    allowed = {
        "n_steps", "num_periods", "compute_s_params",
        "s_param_freq_start", "s_param_freq_end", "s_param_n_freqs",
        "s_param_n_steps",
    }
    unknown = set(execution_cfg) - allowed
    if unknown:
        raise KeyError(
            f"config 'execution' has unsupported key(s) {sorted(unknown)}; "
            f"allowed: {sorted(allowed)}"
        )

    run_kwargs: dict = {}
    if "n_steps" in execution_cfg and execution_cfg["n_steps"] is not None:
        run_kwargs["n_steps"] = as_count(execution_cfg["n_steps"], "execution 'n_steps'")
    if "num_periods" in execution_cfg:
        run_kwargs["num_periods"] = as_number(execution_cfg["num_periods"], "execution 'num_periods'")
    if execution_cfg.get("compute_s_params") is not None:
        run_kwargs["compute_s_params"] = _require_flag(
            "execution 'compute_s_params'", execution_cfg["compute_s_params"])
    if "s_param_n_steps" in execution_cfg and execution_cfg["s_param_n_steps"] is not None:
        run_kwargs["s_param_n_steps"] = as_count(
            execution_cfg["s_param_n_steps"], "execution 's_param_n_steps'")

    start = execution_cfg.get("s_param_freq_start")
    end = execution_cfg.get("s_param_freq_end")
    n_freqs = execution_cfg.get("s_param_n_freqs")
    has_any = any(v is not None for v in (start, end, n_freqs))
    if has_any:
        missing = [
            k for k, v in (
                ("s_param_freq_start", start),
                ("s_param_freq_end", end),
                ("s_param_n_freqs", n_freqs),
            ) if v is None
        ]
        if missing:
            raise KeyError(
                "execution S-parameter frequency sweep requires all of "
                "s_param_freq_start / s_param_freq_end / s_param_n_freqs; "
                f"missing {missing}"
            )
        run_kwargs["s_param_freqs"] = np.linspace(
            as_number(start, "execution 's_param_freq_start'"), as_number(end, "execution 's_param_freq_end'"),
            as_count(n_freqs, "execution 's_param_n_freqs'")
        )
    return run_kwargs


def simulation_from_dict(cfg: dict) -> Simulation:
    """Build a :class:`~rfx.api.Simulation` from a config ``dict``.

    A ``geometry`` box takes ``shape``, ``bounds`` and ``material``. Put
    ``sigma`` in the named material. A ``thin_conductors`` box takes
    ``shape``, ``bounds``, ``sigma_bulk``, ``thickness``, ``eps_r`` and
    ``surface_impedance_f0``. Unknown keys raise ``KeyError`` with the
    entry index. The same rules apply to :func:`simulation_from_yaml`.

    The ``execution`` block is ignored here (it only affects ``run``); use
    :func:`execution_to_run_kwargs` or :func:`~rfx.config.runner.run_and_save`
    to consume it.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f"config must be a mapping, got {type(cfg).__name__}")

    sim = Simulation(**_build_simulation_kwargs(cfg))
    _add_materials(sim, cfg.get("materials"))
    _add_geometry(sim, cfg.get("geometry"))
    _add_thin_conductors(sim, cfg.get("thin_conductors"))
    _add_sources(sim, cfg.get("sources"))
    _add_probes(sim, cfg.get("probes"))
    return sim


def simulation_from_yaml(path) -> Simulation:
    """Load a YAML file and build a :class:`~rfx.api.Simulation` from it."""
    import yaml

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"config file {path} is empty")
    if not isinstance(cfg, dict):
        raise ValueError(
            f"config file {path} must contain a top-level mapping, got "
            f"{type(cfg).__name__}"
        )
    return simulation_from_dict(cfg)
