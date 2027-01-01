"""Ordinary-request preparation and staged parameter-to-kernel bindings."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from operator import index
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jax_core

from rfx import _declarations
from rfx.backend import backend_class
from rfx.boundaries.spec import BoundarySpec
from rfx.core.jax_utils import declaration_setup
from rfx.geometry.csg import Box
from rfx.materials.debye import DebyePole
from rfx.materials.library import MATERIAL_LIBRARY
from rfx.materials.lorentz import LorentzPole
from rfx.measurement.accumulators import stored
from rfx.stepping import graded_loop, uniform_loop
from rfx.stepping.segments import make_segment_scan
from rfx.stepping.staging import capture_request, package_request

from .digest import digest, normalize_parameters, runtime_binding, structure
from .errors import UnsupportedDynamicLeafError, UnsupportedLaneError, BindingMismatchError
from .inventory import split, validate_owners
from .objects import array_template

OVERRIDES = frozenset(("eps_override", "sigma_override", "mu_r_override", "pec_mask_override",
                       "pec_occupancy_override", "design_eps_override",
                       "design_occupancy_override"))


_MODEL_DATA = frozenset((
    "_geometry", "_thin_conductors", "_ports", "_probes", "_dft_planes", "_flux_monitors",
    "_materials", "_ntff", "_time_recorded_dft_planes", "_dz_profile", "_dx", "_domain",
    "_freq_max", "_boundary_spec", "_boundary_scalar_spec", "_boundary_explicit", "_pec_faces",
    "_cpml_layers", "_periodic_axes",
))
_CHOICES = {
    "_boundary": ("pec", "cpml"),
    "_cpml_kappa_max": (1.0,), "_mode": ("3d",), "_solver": ("yee",),
    "_precision": ("float32", "float64"), "_stencil_order": (2,),
    "_interface_eps": ("sampled",), "_pec_occupancy_model": ("edge_keep",),
    "_snap": ("strict", "declared"),
}
_METHODS = {
    "_pinned_sheets": "add_pinned_sheet", "_wall_losses": "add_wall_loss",
    "_waveguide_ports": "add_waveguide_port (waveguide ports)",
    "_msl_ports": "add_msl_port", "_coaxial_ports": "add_coaxial_port",
    "_floquet_ports": "add_floquet_port", "_lumped_rlc": "add_lumped_rlc",
    "_refinement": "add_refinement", "_subgrids": "add_refinement",
    "_refinement_regions": "add_refinement", "_tfsf": "add_tfsf_source",
    "_current_moments": "add_current_moment_monitor",
    "_dft_plane_regions": "add_dft_plane_probe(region)",
    "_internal_probe_indices": "add_probe", "_msl_auto_offset_min": "add_msl_port",
    "_msl_auto_probe_spacing": "add_msl_port", "_msl_auto_probe_lengths": "add_msl_port",
    "_dt_pin": "dt",
}
_DEFAULT_ONLY = {
    "forward": {
        "tfsf_angle_override", "design_box_holds_ports", "pinned_sheet_layout", "gradient",
        "checkpoint_segments", "emit_time_series", "checkpoint_every", "distributed",
        "rlc_values_override",
    },
    "run": {
        "until_decay", "decay_check_interval", "decay_min_steps", "decay_max_steps",
        "decay_energy_consecutive", "radiated_flux_box", "flux_env_checks",
        "decay_monitor_component", "decay_monitor_position", "s_param_freqs",
        "s_param_n_steps", "conformal_pec", "conformal_min_weight", "report_every",
        "until_identified",
    },
}
_COMMON_DEFAULTS = {"subpixel_smoothing", "exchange_interval", "ringdown", "snapshot"}
_REQUEST_DATA = {
    "forward": OVERRIDES | {"design_box", "n_warmup", "port_s11_freqs"},
    "run": {"compute_s_params", "report_label"},
}


def _admit_registry(sim):
    names = dict(_declarations.DECLARATIONS)
    for name in sorted(_declarations.DEVICE_DECLARATIONS | {"_subgrids", "_refinement_regions"}):
        names.setdefault(name, "value")
    for name, form in names.items():
        if name in _MODEL_DATA or name in _CHOICES:
            continue
        value = getattr(sim, name, None)
        if value is None:
            continue
        if form != "array" and isinstance(value, (list, tuple, dict, set, frozenset, str)) and not value:
            continue
        public = name.lstrip("_")
        method = _METHODS.get(name, f"add_{public.removesuffix('s')}" if form == "entries" else public)
        raise UnsupportedLaneError(f"{method} is unsupported ({name})")


def _admit_grid(sim):
    if sim._declared_mesh["_dx"] is None:
        raise UnsupportedLaneError("dx=None (automatic mesh) is unsupported. Set dx")
    for name, choices in _CHOICES.items():
        value = getattr(sim, name)
        if value not in choices:
            raise UnsupportedLaneError(f"unsupported {name[1:]}={value!r}")
    if sim._cpml_layers not in ((4, 16) if sim._boundary == "cpml" else (0,)):
        raise UnsupportedLaneError("unsupported cpml_layers")
    spec = sim._boundary_spec
    uniform = BoundarySpec.uniform(sim._boundary)
    periodic = BoundarySpec(x="pec", y="pec", z="periodic")
    if sim._periodic_axes != spec.periodic_axes() or sim._periodic_axes not in ("", "z"):
        raise UnsupportedLaneError(f"unsupported boundary periodic_axes={sim._periodic_axes!r}")
    scalar = sim._boundary_scalar_spec
    if ((spec != uniform and not (sim._boundary == "pec" and spec == periodic))
            or (sim._pec_faces != spec.pec_faces() and not (spec == uniform and not sim._pec_faces))
            or (scalar is not None and (sim._boundary != "cpml" or scalar != ("cpml", uniform)))):
        raise UnsupportedLaneError(f"unsupported boundary={spec!r} or PEC faces")


def _real_scalar(value):
    return isinstance(value, (int, float, np.integer, np.floating)) or (
        isinstance(value, (np.ndarray, jax.Array)) and value.ndim == 0 and value.dtype.kind in "iuf")


def _admit_material(name, properties):
    for key, value in properties.items():
        if key in ("eps_r", "sigma", "mu_r") and _real_scalar(value):
            continue
        if key == "chi3" and _real_scalar(value) and value == 0:
            continue
        if key == "chi3_zero_given":
            continue
        if key in ("debye_poles", "lorentz_poles"):
            pole_type = DebyePole if key == "debye_poles" else LorentzPole
            if value is None or (isinstance(value, (list, tuple)) and all(
                    type(pole) is pole_type and all(_real_scalar(x) for x in pole) for pole in value)):
                continue
        raise UnsupportedLaneError(f"add_material({name!r}) has unsupported {key}")


def _admit_materials(sim):
    for name, material in sim._materials.items():
        _admit_material(name, vars(material))
    for item in sim._geometry:
        name = item.material_name
        if name not in sim._materials:
            _admit_material(name, MATERIAL_LIBRARY[name])
        if not isinstance(item.shape, Box):
            raise UnsupportedLaneError("add requires a Box")
    for sheet in sim._thin_conductors:
        if sheet.surface_impedance_f0 is not None:
            raise UnsupportedLaneError("add_thin_conductor with surface_impedance_f0 is unsupported")
        if not _real_scalar(sheet.sigma_bulk) or not sheet.is_pec:
            raise UnsupportedLaneError("add_thin_conductor requires PEC sigma_bulk")
        shape = sheet.shape
        if not isinstance(shape, Box) or sum(a == b for a, b in zip(shape.corner_lo, shape.corner_hi)) != 1:
            raise UnsupportedLaneError("add_thin_conductor requires a planar Box")


def _admit_measurements(sim):
    for port in sim._ports:
        if getattr(port, "ref_plane", None) is not None or port.reference_plane_cells is not None:
            raise UnsupportedLaneError("add_port wire reference planes are unsupported")
        if port.component != "ez":
            raise UnsupportedLaneError(
                f"add_source/add_polarized_source/add_port component={port.component!r} is unsupported")
        if port.allow_in_absorber or port.radius is not None or port.terminates or not port.excite:
            raise UnsupportedLaneError("add_source/add_port requires allow_in_absorber=False, radius=None, "
                                       "no terminates and excite=True")
        if port.direction not in (None, "-x"):
            raise UnsupportedLaneError("add_port direction must be None or -x")
        if port.is_soft_source and port.amplitude_kind not in ("field", "current"):
            raise UnsupportedLaneError("add_source requires field or current amplitude_kind")
    for probe in sim._probes:
        if probe.component != "ez" or probe.allow_in_absorber:
            raise UnsupportedLaneError("add_probe/add_vector_probe requires ez and allow_in_absorber=False")
    for plane in sim._dft_planes:
        if plane.axis != "x" or plane.component != "ez":
            raise UnsupportedLaneError("add_dft_plane_probe requires axis=x and component=ez")
    for flux in sim._flux_monitors:
        if flux.axis != "x" or flux.size is not None or flux.center is not None:
            raise UnsupportedLaneError("add_flux_monitor requires axis=x, size=None and center=None")
        if flux.dft_window != "rect" or flux.dft_window_alpha != 0.25:
            raise UnsupportedLaneError("add_flux_monitor requires dft_window=rect and dft_window_alpha=0.25")


def _admit(sim, total_steps, entry, kwargs):
    if entry not in ("run", "forward"):
        raise UnsupportedLaneError(f"unsupported entry {entry}")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError("total_steps must be a positive Python integer")
    if "n_steps" in kwargs:
        raise UnsupportedLaneError("n_steps is unsupported. Specify the fixed duration with total_steps")
    _admit_registry(sim)
    _admit_grid(sim)
    _admit_materials(sim)
    _admit_measurements(sim)
    signature = inspect.signature(getattr(sim, entry))
    for name, value in kwargs.items():
        if name in _REQUEST_DATA[entry] or name in ("checkpoint", "num_periods", "skip_preflight"):
            continue
        if name == "devices" and (value is None or isinstance(value, (list, tuple)) and len(value) == 1):
            continue
        if name in _COMMON_DEFAULTS or name in _DEFAULT_ONLY[entry]:
            default = signature.parameters[name].default
            if value is default or (default is not None and type(value) is type(default) and value == default):
                continue
        if name == "snapshot":
            raise UnsupportedLaneError("snapshots are unsupported")
        raise UnsupportedLaneError(f"unsupported {entry} keyword or value for {name}")
    _admit_backend(kwargs.get("devices"))
    if kwargs.get("n_warmup", 0) and sim._dz_profile is None:
        raise UnsupportedLaneError("uniform stepping does not admit n_warmup")
    if entry == "run" and kwargs.get("compute_s_params") is not False and any(p.is_port for p in sim._ports):
        raise UnsupportedLaneError("multi-drive runs are unsupported. Use compute_s_params=False")


def _admit_backend(devices):
    """Admit the CPU alone: a one-device list places nothing, so the process default is judged too."""
    listed = getattr(devices[0], "platform", None) if devices else None
    for platform in filter(None, (listed, runtime_binding()["backend"])):
        backend = backend_class(platform)
        if backend.name != "cpu":
            raise UnsupportedLaneError(
                f"the {backend.name} backend is unsupported. Interval execution equals the uninterrupted "
                "solve bit for bit only on the CPU backend")


def _request_kwargs(options, parameters):
    result = dict(options)
    for key, value in parameters.items():
        if key not in OVERRIDES:
            raise UnsupportedDynamicLeafError(
                f"unsupported parameter {key}: dynamic ctx/dt and compiled-operand overrides "
                "such as DFT frequencies and probe weights are unsupported")
        result[key] = value
    return result


def _stage(sim, entry, options, parameters):
    with declaration_setup():
        lane, args, kwargs = capture_request(sim, entry, _request_kwargs(options, parameters))
        module = uniform_loop if lane == "uniform" else graded_loop
        bound = inspect.signature(module.prepare_loop).bind(*args, **kwargs)
        bound.apply_defaults()
        if isinstance(bound.arguments.get("materials"), list):
            bound.arguments["materials"] = bound.arguments["materials"][0]
        validate_owners(bound.arguments.get("measurement"))
        loop = module.prepare_loop(*bound.args, **bound.kwargs)
        return lane, bound.arguments, loop._replace(carry_init=stored(loop.carry_init))


def _check_loop_options(lane, arguments):
    """Reject captured loop controls that interval execution cannot honor."""
    if arguments["waveguide_ports"]:
        raise UnsupportedLaneError("waveguide_ports are unsupported")
    for name in ("mag_sources", "aniso_eps", "aniso_inv_eps", "kerr_chi3", "sheet_impedance", "energy_plan"):
        if arguments.get(name) is not None and (name != "mag_sources" or arguments[name]):
            raise UnsupportedLaneError(f"{lane} segments do not support {name}")
    controls: tuple[str, ...]
    if lane == "uniform":
        controls = ("snapshot", "stop_fn", "report_every", "checkpoint_segments", "gradient")
        signature = inspect.signature(uniform_loop.prepare_loop)
    else:
        controls = ("snapshot", "checkpoint_every")
        signature = inspect.signature(graded_loop.prepare_loop)
    for name in controls:
        if arguments[name] != signature.parameters[name].default:
            raise UnsupportedLaneError(f"{lane} segments do not support {name}")


def _step_program(jaxpr):
    """The operand shapes and operations of a step, without its operand values."""
    return ([(v.aval.shape, v.aval.dtype) for v in jaxpr.constvars], [e.primitive.name for e in jaxpr.eqns])


@dataclass(frozen=True)
class PreparedSegment:
    """Static model identity and pretraced, pure operand recipes."""
    total_steps: int
    entry: str
    lane: str
    n_warmup: int
    checkpoint: bool
    binding: str
    default_parameters: dict
    parameter_structure: object
    carry_structure: object
    record_template: object
    output_template: object
    initial_carry: object
    bind_operands: Callable
    bind_step: Callable
    step_jaxpr: object
    step_output_tree: object
    pack_result: Callable
    pad: object
    measurement: object
    opaque_sources: tuple
    descriptor: dict

    @cached_property
    def segment_scan(self) -> Callable:
        return make_segment_scan(self.step_jaxpr, self.step_output_tree, self.output_template)


def prepare(
    sim: Any, *, total_steps: int, entry: str = "forward",
    parameters: dict | None = None, **kwargs: Any,
) -> PreparedSegment:
    """Prepare a fixed ordinary request without executing any time steps.

    Without an explicit parameter tree, override keywords become parameters.
    With an explicit tree, put all overrides in parameters. Only ordinary
    material and geometry overrides are differentiable parameters.
    """
    design_sigma = kwargs.pop("design_sigma_override", None)
    if parameters is not None:
        sigma_parameter = parameters.get("design_sigma_override") is not None
        detail = ". design_sigma_override is unsupported in parameters" if sigma_parameter else ""
        fixed = sorted(OVERRIDES.intersection(kwargs))
        if design_sigma is not None:
            fixed.append("design_sigma_override")
        if fixed:
            raise UnsupportedDynamicLeafError(
                f"fixed overrides {', '.join(fixed)} are unsupported. Put supported overrides in parameters{detail}")
        if sigma_parameter:
            raise UnsupportedDynamicLeafError("design_sigma_override is unsupported in parameters")
    if design_sigma is not None:
        raise UnsupportedDynamicLeafError("design_sigma_override is unsupported")
    if entry == "run" and (parameters is not None or OVERRIDES.intersection(kwargs)):
        raise UnsupportedDynamicLeafError("run does not accept parameters or forward overrides")
    _admit(sim, total_steps, entry, kwargs)
    if parameters is None:
        defaults = {key: kwargs.pop(key) for key in tuple(kwargs) if key in OVERRIDES}
    else:
        defaults = dict(parameters)
    defaults = normalize_parameters(defaults)
    _request_kwargs({}, defaults)
    if sim._dz_profile is not None:
        for key in ("mu_r_override", "design_occupancy_override"):
            if key in defaults:
                raise UnsupportedDynamicLeafError(f"{key} is unsupported on graded grids")
    if defaults and any(getattr(port, "is_port", False) and getattr(port, "extent", None) is None
                        for port in getattr(sim, "_ports", ())):
        raise UnsupportedLaneError("lumped port differentiable parameters (JVP) are unsupported")
    options = {**kwargs, "n_steps": total_steps}
    with jax.ensure_compile_time_eval():
        sim = deepcopy(sim)
    declared_ports = sim._ports
    if sim._dz_profile is not None and declared_ports:
        from rfx._internal._precision import resolve_coefficient_dtype, resolve_field_dtype
        from rfx.sources._sampling import field_time_step
        from rfx.sources.port_drive import PreparedDrive, drive_samples
        dt = field_time_step(sim._build_nonuniform_grid().dt, resolve_field_dtype(sim._precision))
        dtype = resolve_coefficient_dtype(sim._precision)
        sim._ports = [
            replace(port, waveform=PreparedDrive(port.waveform, drive_samples(port.waveform, dt, total_steps, dtype)))
            for port in declared_ports]
    lane, arguments, loop = _stage(sim, entry, options, defaults)
    _check_loop_options(lane, arguments)
    if lane == "uniform" and defaults and (arguments["debye"] is not None or arguments["lorentz"] is not None):
        raise UnsupportedLaneError("uniform grids with Debye or Lorentz media do not support nonempty parameters")
    n_warmup = index(arguments.get("n_warmup", 0))
    if lane == "uniform" and n_warmup:
        raise UnsupportedLaneError("uniform stepping does not admit n_warmup")
    if not 0 <= n_warmup < total_steps:
        raise ValueError("n_warmup must lie in [0, total_steps)")
    split(loop.carry_init)
    descriptor_parameters = {
        key: jax.tree_util.tree_map(
            jnp.ones_like if key == "design_eps_override" else jnp.zeros_like, value)
        for key, value in defaults.items()
        if key in ("design_eps_override", "design_occupancy_override")}
    if defaults:
        _, descriptor_arguments, descriptor_loop = _stage(sim, entry, options, descriptor_parameters)
    else:
        descriptor_arguments, descriptor_loop = arguments, loop
    opaque: list[str] = []
    descriptor = {"runtime": runtime_binding(), "lane": lane, "entry": entry,
                  "singleton_step": "counted-v1", "total_steps": total_steps, "n_warmup": n_warmup,
                  "arguments": descriptor_arguments, "pad": descriptor_loop.pad,
                  "parameter_structure": structure(defaults),
                  "model_declarations": {"materials": getattr(sim, "_materials", {}),
                                         "geometry": getattr(sim, "_geometry", ())},
                  "port_declarations": declared_ports,
                  "coaxial_port_declarations": getattr(sim, "_coaxial_ports", ()),
                  "msl_port_declarations": getattr(sim, "_msl_ports", ()),
                  "waveguide_port_declarations": getattr(sim, "_waveguide_ports", ())}
    binding = digest(descriptor, opaque=opaque)
    kernels: list[tuple] = []

    def stage_operands(params):
        actual_lane, _, local = _stage(sim, entry, options, params)
        if actual_lane != lane:
            raise UnsupportedLaneError("dynamic parameters changed lane")
        x0 = jax.tree_util.tree_map(lambda a: a[0], local.xs)
        kernel, shapes = jax.make_jaxpr(local.step_fn, return_shape=True)(local.carry_init, x0)
        return kernel, shapes, (tuple(kernel.consts), local.carry_init, local.xs)

    def operand_recipe(params):
        kernel, shapes, operands = stage_operands(params)
        kernels.append((kernel.jaxpr, jax.tree_util.tree_structure(shapes), shapes[1]))
        return operands

    recipe, recipe_shape = jax.make_jaxpr(operand_recipe, return_shape=True)(defaults)
    live = {v for v in recipe.jaxpr.outvars if not isinstance(v, jax_core.Literal)}
    for equation in reversed(recipe.jaxpr.eqns):
        if any(v in live for v in equation.outvars):
            live.update(v for v in equation.invars if not isinstance(v, jax_core.Literal))
    for (path, _), variable in zip(jax.tree_util.tree_flatten_with_path(defaults)[0], recipe.jaxpr.invars, strict=True):
        if variable not in live:
            raise UnsupportedDynamicLeafError(f"parameter leaf has no active step operand: {jax.tree_util.keystr(path)}")
    recipe_tree = jax.tree_util.tree_structure(recipe_shape)
    if len(kernels) != 1:
        raise BindingMismatchError("operand recipe must stage exactly one step kernel")

    def replay_recipe(params):
        values = jax.core.eval_jaxpr(recipe.jaxpr, recipe.consts, *jax.tree_util.tree_leaves(params))
        return jax.tree_util.tree_unflatten(recipe_tree, values)

    def repeat_setup(params):
        """Take the operands from the ordinary set-up, whose pole coefficients a replayed recipe rounds differently."""
        kernel, _, operands = stage_operands(params)
        if _step_program(kernel.jaxpr) != _step_program(kernels[0][0]):
            raise BindingMismatchError("parameters changed the prepared step program")
        return operands

    bind = repeat_setup if lane == "graded" else replay_recipe

    def bind_step(params):
        consts, _, xs = bind(params)
        return consts, xs

    _, initial_full, _ = bind(defaults)
    initial, records = split(initial_full)
    step_jaxpr, step_output_tree, output_shape = kernels[0]
    output_template = jax.tree_util.tree_map(
        lambda a: jax.ShapeDtypeStruct((total_steps,) + a.shape, a.dtype), output_shape)
    templates: list = []

    def ordinary_result(params, full_carry, outputs):
        actual_lane, _, local = _stage(sim, entry, options, params)
        if actual_lane != lane:
            raise UnsupportedLaneError("reporting changed the prepared lane")
        module = uniform_loop if lane == "uniform" else graded_loop
        low = module.assemble_loop(local, full_carry, outputs)
        return package_request(sim, entry, _request_kwargs(options, params), lane, low)

    def pack_recipe(params, full_carry, outputs):
        result = ordinary_result(params, full_carry, outputs)
        arrays, template = array_template(result, preserve_numpy=True)
        templates.append(template)
        return arrays

    if loop.pad is not None:
        from rfx.stepping.vector_pad import unpad_carry
        physical_initial = unpad_carry(initial_full, loop.pad)
    else:
        physical_initial = initial_full
    jax.make_jaxpr(pack_recipe)(defaults, physical_initial, output_template)
    if len(templates) != 1:
        raise BindingMismatchError("packaging must stage exactly once")

    record_shapes = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), records)
    initial_shapes = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), initial)
    return PreparedSegment(
        total_steps=total_steps, entry=entry, lane=lane, n_warmup=n_warmup,
        checkpoint=loop.checkpoint, binding=binding, default_parameters=defaults,
        parameter_structure=structure(defaults), carry_structure=structure(initial),
        record_template=record_shapes, output_template=output_template, initial_carry=initial_shapes,
        bind_operands=bind, bind_step=bind_step, step_jaxpr=step_jaxpr,
        step_output_tree=step_output_tree, pack_result=ordinary_result, pad=loop.pad,
        measurement=arguments.get("measurement"), opaque_sources=tuple(opaque), descriptor=descriptor,
    )
