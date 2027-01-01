"""Shared scalar and residual-context validation for the simulation API."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np

from rfx.api._artifact_serialization import _load_context_json
from rfx._traced_inputs import admit_traced_inputs
from rfx._traced_refusal import TracedStructureRefusal
from rfx.boundaries.spec import declared_name
from rfx.core.jax_utils import is_tracer


def _validate_constructor_choices(
    snap: str, interface_eps: str, pec_occupancy_model: str, dx: object = None,
) -> tuple[str, str, str]:
    """Validate constructor choices in their established error order.

    A traced scalar ``dx`` raises ``TracedStructureRefusal`` last: the host
    turns the cell size into the grid's cell counts, so no path can build a
    grid from it.
    """
    from rfx.runners.nonuniform import INTERFACE_EPS_RULES

    if snap not in ("strict", "declared"):
        raise ValueError(f"snap must be 'strict' or 'declared', got {snap!r}")

    from rfx.model.occupancy import validate_occupancy_model
    pec_occupancy_model = validate_occupancy_model(pec_occupancy_model)
    if interface_eps not in INTERFACE_EPS_RULES:
        raise ValueError(f"interface_eps must be one of {INTERFACE_EPS_RULES}, got {interface_eps!r}")
    if is_tracer(dx):
        raise TracedStructureRefusal(
            "Simulation(dx=...) is traced (under jax.jit, jax.grad or jax.vmap): the cell size "
            "sets the grid's cell counts on the host. Keep dx concrete; for a differentiable mesh "
            "trace dx_profile, dy_profile or dz_profile instead and declare its concrete widths at "
            "the primal point in nominal_profiles so positions on that axis resolve. "
            "Permeability is averaged only for concrete geometry. For magnetic media keep "
            "all mesh widths concrete or run with subpixel_smoothing=False to trace a profile.")
    return snap, interface_eps, pec_occupancy_model


def _validated_scalar_boundary(boundary: str) -> str:
    """The boundary that ``Simulation(boundary=<name>)`` builds on all six faces."""
    built = declared_name(boundary)
    if built not in ("pec", "cpml"):
        raise ValueError(f"boundary must be 'pec', 'cpml', or 'upml', got {boundary!r}")
    return built


def _require_integral_param(name: str, value: object) -> int:
    """Return ``value`` as int after rejecting bools and non-integral values."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _require_flag(name: str, value: object) -> bool:
    """Return ``value`` as bool: True, False, 1 or 0. Text such as ``"false"`` would count as true."""
    if not isinstance(value, (bool, np.bool_, Integral)) or value not in (0, 1):
        hint = "; write true or false, without quotes" if isinstance(value, str) else ""
        raise TypeError(f"{name} must be true or false, got {value!r}{hint}")
    return bool(value)


def _require_positive_finite_scalar(name: str, value: object) -> float:
    """Return ``value`` as a finite positive Python float."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite real scalar, got {value!r}")
    arr = np.asarray(value)
    if arr.shape != ():
        raise TypeError(
            f"{name} must be a finite real scalar, got array shape {arr.shape}"
        )
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(
        arr.dtype, np.complexfloating
    ):
        raise TypeError(f"{name} must be a finite real scalar, got {value!r}")
    out = float(arr.item())
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if out <= 0.0:
        raise ValueError(f"{name} must be positive")
    return out


def _positive_divisors(value: int) -> list[int]:
    """Return positive divisors of ``value`` sorted ascending."""
    small: list[int] = []
    large: list[int] = []
    root = math.isqrt(value)
    for divisor in range(1, root + 1):
        if value % divisor == 0:
            small.append(divisor)
            paired = value // divisor
            if paired != divisor:
                large.append(paired)
    return small + large[::-1]


def _preflight_json_safe(value: object, *, path: str = "residual_context") -> object:
    """Return ``value`` as JSON-native data or raise a residual-context error."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains non-finite JSON value")
        return value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _preflight_json_safe(value.to_dict(), path=path)
    to_json = getattr(value, "to_json", None)
    if callable(to_json):
        parsed = _load_context_json(to_json, f"{path} to_json()")
        return _preflight_json_safe(parsed, path=path)
    if hasattr(value, "tolist") and callable(value.tolist):
        return _preflight_json_safe(value.tolist(), path=path)
    if isinstance(value, Mapping):
        return {
            str(key): _preflight_json_safe(item, path=f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _preflight_json_safe(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(f"{path} contains unsupported value {type(value).__name__}")


def _validate_residual_context(
    context: Mapping[str, object] | None,
    *,
    owned_fields: Mapping[str, object],
) -> dict[str, object]:
    """Merge and validate caller residual context before returning a report."""
    caller_context = (
        {}
        if context is None
        else _preflight_json_safe(context, path="residual_context")
    )
    if not isinstance(caller_context, dict):
        raise TypeError("residual_context must be a mapping")
    merged = dict(caller_context)
    merged.update(
        {
            key: _preflight_json_safe(value, path=f"residual_context.{key}")
            for key, value in owned_fields.items()
        }
    )
    try:
        json.dumps(merged, allow_nan=False)
    except ValueError as exc:
        raise ValueError("residual_context contains non-finite JSON value") from exc
    except TypeError as exc:
        raise TypeError("residual_context contains unsupported JSON value") from exc
    return merged


def _check_add_source(arguments):
    component = arguments["component"]
    if component not in ("ex", "ey", "ez"):
        raise ValueError(f"component must be ex/ey/ez, got {component!r}")


def _check_add_lumped_rlc(arguments):
    component = arguments["component"]
    if component not in ("ex", "ey", "ez"):
        raise ValueError(f"component must be ex/ey/ez, got {component!r}")


def _check_add_floquet_port(arguments):
    axis = arguments["axis"]
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")


def _check_add_probe(arguments):
    component = arguments["component"]
    if component not in ("ex", "ey", "ez", "hx", "hy", "hz"):
        raise ValueError(f"component must be a field name, got {component!r}")


def _check_add_flux_monitor(arguments):
    axis = arguments["axis"]
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")


def _check_add_current_moment_monitor(arguments):
    block_size = arguments["block_size"]
    if not float(block_size) > 0.0:
        raise ValueError(
            f"add_current_moment_monitor(block_size={block_size}): the "
            "block side must be positive.")


_DECLARATION_CHECKS = {
    "Simulation.add_source": _check_add_source,
    "Simulation.add_lumped_rlc": _check_add_lumped_rlc,
    "Simulation.add_floquet_port": _check_add_floquet_port,
    "Simulation.add_probe": _check_add_probe,
    "Simulation.add_flux_monitor": _check_add_flux_monitor,
    "Simulation.add_current_moment_monitor": _check_add_current_moment_monitor,
}


def _admit_declaration(owner, arguments):
    """Refuse traced static inputs, then preserve the opening choice check."""
    admit_traced_inputs(owner, arguments)
    check = _DECLARATION_CHECKS.get(owner)
    if check is not None:
        check(arguments)
