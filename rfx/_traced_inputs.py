"""Refuse traced static declarations before host-side decisions consume them."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import contextlib
import functools
from typing import Any, Callable, TypeVar, cast

from jax import tree_util
from jax.errors import ConcretizationTypeError, TracerArrayConversionError, TracerIntegerConversionError

from rfx._traced_input_table import ROWS, VALUE_TYPES
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer

_Function = TypeVar("_Function", bound=Callable[..., Any])
HIDDEN_NUMBER = ConcretizationTypeError, TracerArrayConversionError, TracerIntegerConversionError
LOOP_NOTE = " runs a loop on the host"


class TracedStaticInput(TracedStructureRefusal):
    """A traced input selects static structure or a host run control."""


class NonDifferentiableEntry(TracedStructureRefusal):
    """A traced input cannot enter a calculator without a differentiable route."""


class NotJudgedTraced(TypeError):
    """A host decision cannot judge a traced declaration."""


_REASONS = {
    "S1": "controls a count, choice or host threshold",
    "S2": "selects cells without a nominal twin",
    "S3": "selects a node index",
}
_REMEDIES = {
    "S1": "to vary it, call once per value",
    "S2": "a position selects cells and has no derivative here; differentiate geometry through a design region or eps_override",
    "S3": "the index moves by whole nodes, so it has no derivative",
}


def _children(value, value_rows=None):
    if isinstance(value, dict):
        return tuple(value.keys()) + tuple(value.values())
    if isinstance(value, (tuple, list)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(getattr(value, field.name) for field in fields(value))
    if value_rows and type(value) in value_rows:
        return tuple(getattr(value, name) for name in value_rows[type(value)]
                     if hasattr(value, name))
    root = True

    def only_root(item):
        nonlocal root
        if root:
            root = False
            return False
        return True

    leaves, _ = tree_util.tree_flatten(value, is_leaf=only_root)
    return () if len(leaves) == 1 and leaves[0] is value else leaves


def walk(value, depth=4, value_rows=None):
    """Visit the root and up to four container edges, without coercing leaves."""
    yield value
    if depth > 0 and not is_tracer(value):
        for child in _children(value, value_rows):
            yield from walk(child, depth - 1, value_rows)


def _has_tracer(value, depth=4, value_rows=None):
    return any(is_tracer(item) for item in walk(value, depth, value_rows))


def refuse_mixed_traced_entry(sim, arguments):
    def check(name, value):
        if _has_tracer(value):
            raise NonDifferentiableEntry(
                f"compute_mixed_s_matrix is not differentiable; {name} is traced. "
                "Use compute_msl_s_matrix(eps_override=...) for a microstrip-only model, "
                "or forward() for lumped ports."
            )

    for name, value in arguments.items():
        if name != "self":
            check(name, value)
    for name, material in sim._materials.items():
        for field in fields(material):
            check(f"material {name!r} {field.name}", getattr(material, field.name))
    from rfx.geometry.composite import drawn_entries
    for index, entry in enumerate(drawn_entries(sim), 1):
        shape = entry.shape
        names = (field.name for field in fields(shape)) if is_dataclass(shape) else (
            name for name in _value_rows(shape).get(type(shape), {}) if hasattr(shape, name)
        )
        for name in names:
            check(f"shape {index} ({type(shape).__name__}) {name}", getattr(shape, name))
    for label, declarations in (("thin conductor", sim._thin_conductors), ("pinned sheet", sim._pinned_sheets)):
        for index, declaration in enumerate(declarations, 1):
            for field in fields(declaration):
                check(f"{label} {index} {field.name}", getattr(declaration, field.name))
    for index, port in enumerate((*sim._ports, *sim._msl_ports), 1):
        label = f"port {getattr(port, 'name', str(index))!r}"
        for field in fields(port):
            value = getattr(port, field.name)
            if field.name == "waveform":
                for item in walk(value):
                    names = (part.name for part in fields(item)) if is_dataclass(item) else (
                        name for name in _value_rows(item).get(type(item), {}) if hasattr(item, name)
                    )
                    for name in names:
                        check(f"{label} waveform {name}", getattr(item, name))
            check(f"{label} {field.name}", value)
    for name in ("dx_profile", "dy_profile", "dz_profile"):
        check(name, getattr(sim, f"_{name}"))
    check("dt", sim._dt_pin)


def refuse_hidden_choice(method, choice, route, **values):
    """Refuse a value that picks a model when jax.jit or jax.vmap hides it; under jvp and grad it is readable."""
    from jax.errors import ConcretizationTypeError

    for name, value in values.items():
        if is_tracer(value):
            try:
                bool((value > 0).any())
            except ConcretizationTypeError:
                raise TracedStaticInput(
                    f"Simulation.{method}({name}=...) received a value traced by jax.jit or jax.vmap. "
                    f"{name} decides {choice}; pass a Python number here and the traced one to {route}."
                ) from None


def eager_number(owner, name, value, reason):
    """The plain number behind an eager derivative; a value jax.jit or jax.vmap hides is refused by name."""
    from jax import lax

    if not is_tracer(value):
        return value
    try:
        return float(lax.stop_gradient(value))
    except ConcretizationTypeError:
        raise TracedStaticInput(
            f"{owner}({name}=...) received a value traced by jax.jit or jax.vmap. {reason}; pass a Python number."
        ) from None


def host_loop(function: _Function) -> _Function:
    """Note the way out where the loop of an optimizer or a sweep fails on a traced value inside a transform.

    The error itself stays: an objective can fail on its own while a transform around the call is active.
    """
    @functools.wraps(function)
    def call(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except HIDDEN_NUMBER as exc:
            from rfx.runners._admission import _under_external_jax_transform
            with contextlib.suppress(Exception):
                if (_under_external_jax_transform()
                        and not any(LOOP_NOTE in note for note in getattr(exc, "__notes__", ()))):
                    exc.add_note(
                        f"{function.__name__}(){LOOP_NOTE}, and this call stands inside jax.jit, jax.vmap, jax.grad "
                        "or jax.jvp. If the value comes from that transform, call "
                        f"{function.__name__}() outside it; to differentiate or batch the model itself, "
                        "transform forward().")
            raise

    return cast(_Function, call)


SIGMA_ROUTES = (
    "For full_tensor use eager jax.jvp/grad on declared dielectric sigma. "
    "For jax.jit/vmap/remat fix dx= and sigma and use "
    "forward(sigma_override=) without full_tensor."
)


def declared_as_pec(sigma, threshold, name, *, sheet=False):
    """A body at or above the PEC threshold ignores conductivity in the solve."""
    from jax.errors import ConcretizationTypeError

    if not is_tracer(sigma):
        return float(sigma) >= threshold
    field = "sigma_bulk" if sheet else "sigma"
    label = ("Simulation.add_thin_conductor(sigma_bulk=...)" if sheet else
             f"Simulation.add_material(sigma=...) for {name!r}")
    try:
        metal = bool(sigma >= threshold)
    except ConcretizationTypeError:
        if sheet:
            raise TracedStaticInput(
                f"{label} cannot decide the PEC/lossy class from an abstract value. "
                "Keep sigma_bulk fixed or differentiate a lossy sheet without jit on a fixed dx= mesh."
            ) from None
        raise TracedStaticInput(
            f"{label} hides the PEC choice. {SIGMA_ROUTES}"
        ) from None
    if metal:
        raise TracedStaticInput(
            f"{label} is traced at or above {threshold:g} S/m. PEC ignores {field}. "
            f"Keep {field} fixed or differentiate a finite-loss material below the PEC threshold."
        )
    return False


def refuse_traced_auto_material(name, mat):
    """Name a material value the host planner reads: the wavelength in the material sets the cell size."""
    for key in ("eps_r", "sigma", "mu_r", "debye_poles", "lorentz_poles"):
        value = mat.get(key) if isinstance(mat, dict) else getattr(mat, key, None)
        if not _has_tracer(value):
            continue
        source = f"Simulation.add_material({key}=...) for {name!r}"
        if key.endswith("_poles") and isinstance(value, (list, tuple)):
            for index, pole in enumerate(value):
                if _has_tracer(pole):
                    part = next((k for k in getattr(pole, "_fields", ()) if _has_tracer(getattr(pole, k))), "")
                    source += f" at {key}[{index}]" + (f".{part}" if part else "")
                    break
        raise TracedStaticInput(
            f"Auto mesh cannot use traced {source}. Set Simulation(dx=...) or "
            "auto_configure(dx_override=...) from an untraced design."
        )


def planned_sheet_value(name, value):
    """A sheet's value for the host planner, which reads its class and never a cell size from it."""
    from jax import lax
    from jax.errors import ConcretizationTypeError

    if not is_tracer(value):
        return value
    try:
        return float(lax.stop_gradient(value))
    except ConcretizationTypeError:
        raise TracedStaticInput(
            f"Auto mesh cannot use Simulation.add_thin_conductor({name}=...) traced by jax.jit or jax.vmap. "
            "Set Simulation(dx=...) from an untraced design."
        ) from None


def _static_parts(owner, parameter, value):
    if (owner, parameter) == ("Simulation.forward", "design_box"):
        corner_lo = getattr(value, "corner_lo", None)
        corner_hi = getattr(value, "corner_hi", None)
        if corner_lo is not None and corner_hi is not None:
            return corner_lo, corner_hi
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return value
    return (value,)


def _refuse(owner, parameter, evidence):
    rule = evidence.split(":", 1)[0]
    raise TracedStaticInput(
        f"{owner}({parameter}=...) received a traced value "
        "(jax.jit, jax.vmap, jax.grad or jax.jvp). "
        f"{parameter} {_REASONS[rule]}; pass a Python number. {_REMEDIES[rule]}"
    )


_BY_OWNER: dict[str, dict[str, tuple[str, str]]] = {}
for _owner, _parameter, _state, _evidence in ROWS:
    _BY_OWNER.setdefault(_owner, {})[_parameter] = (_state, _evidence)


def host_read(rows, value, *, nominal=None):
    """Read a declaration on the host or report that its value is unjudgeable."""
    if not _has_tracer(value):
        return value
    entries = [(_BY_OWNER.get(owner, {}).get(parameter, ("undecided", "")), owner, parameter)
               for owner, parameter in rows]
    if entries and all(row[0][0] == "static" for row in entries):
        (_, evidence), owner, parameter = entries[0]
        _refuse(owner, parameter, evidence)
    if nominal is not None and entries and all(
            owner == "Simulation.__init__" and parameter in
            {"dx_profile", "dy_profile", "dz_profile"}
            for _, owner, parameter in entries):
        return nominal
    raise NotJudgedTraced(
        "host decision cannot judge traced " + ", ".join(f"{o}({p}=...)" for _, o, p in entries))


def nominal_geometry_grid(grid):
    """Tie a declared nominal mesh to the traced widths before using it for geometry."""
    import numpy as np

    from rfx._internal._grid_metric import node_tie_tol
    from rfx._traced_check import traced_check
    from rfx.model.graded_admission import nominal_cells
    axes = []
    fields = {}
    for axis, name in enumerate("xyz"):
        widths = grid._axis_store(axis)
        if not is_tracer(widths):
            continue
        store, exact = (("dx_arr", "dx_arr_f64"), ("dy_arr", "dy_arr_f64"),
                        ("dz", "dz_f64"))[axis]
        concrete = grid._axis_exact(axis)
        if concrete is not None and not is_tracer(concrete):
            fields[store] = np.asarray(concrete)
            continue
        nominal = host_read((("Simulation.__init__", f"d{name}_profile"),), widths,
                            nominal=nominal_cells(grid, axis, padded=True))
        axes.append((name, widths, nominal))
        fields[store] = np.asarray(nominal)
        fields[exact] = np.asarray(nominal, dtype=np.float64)

    for name, widths, nominal in axes:
        def check(actual, expected=nominal, axis_name=name):
            actual = np.asarray(actual)
            tol = node_tie_tol(expected, expected, actual.dtype)
            if actual.shape != expected.shape or np.any(np.abs(actual - expected) > tol):
                raise TracedStructureRefusal(
                    f"nominal_profiles[{axis_name!r}] differs from the realized cell widths "
                    "used by the geometry check")

        traced_check("nominal_profiles", f"geometry widths on {name}", check, widths)
    return grid._replace(**fields) if fields else grid


def _value_rows(value):
    cls = type(value)
    if VALUE_TYPES.get(cls.__name__) == cls.__module__:
        return {cls: _BY_OWNER.get(cls.__name__, {})}
    return {}


def _check_value_fields(value, owner, parameter, depth=4):
    if is_tracer(value):
        return
    rows = _value_rows(value)
    for field, (state, evidence) in rows.get(type(value), {}).items():
        if state == "static" and depth > 0 and _has_tracer(getattr(value, field, None), depth - 1):
            _refuse(owner, f"{parameter}.{field}", evidence)
    if depth > 0:
        for child in _children(value, rows):
            _check_value_fields(child, owner, parameter, depth - 1)


def admit_traced_inputs(owner, arguments):
    """Refuse static arguments before host decisions, then return to the caller.

    The private materials entry inherits only S1 run-control rows from run and
    forward, since other names can hold resolved specs.
    Ringdown post-init supplies its fields through the instance in locals().
    Static S2 rows check only cell-selecting parts when resolved, otherwise the whole value.
    """
    if owner == "Simulation._forward_from_materials":
        rows = {**_BY_OWNER.get("Simulation.run", {}), **_BY_OWNER.get("Simulation.forward", {})}
        rows = {parameter: row for parameter, row in rows.items()
                if row[0] == "static" and row[1].startswith("S1:")}
    else:
        rows = _BY_OWNER.get(owner, {})
    if owner == "RingdownSpec" and "self" in arguments:
        arguments = {field.name: getattr(arguments["self"], field.name) for field in fields(arguments["self"])}
    for parameter, value in arguments.items():
        if parameter in {"self", "cls"}:
            continue
        state, evidence = rows.get(parameter, rows.get("*", ("undecided", "")))
        if state == "static" and any(_has_tracer(part) for part in _static_parts(owner, parameter, value)):
            _refuse(owner, parameter, evidence)
        if rows:
            _check_value_fields(value, owner, parameter)
    if owner == "Simulation.run":
        from rfx.geometry.conformal import validate_conformal_min_weight
        validate_conformal_min_weight(arguments["conformal_min_weight"])


def state_counts():
    """Return expanded parameter counts, including the undecided progress count."""
    from rfx._traced_input_table import state_counts as counts

    return counts()
