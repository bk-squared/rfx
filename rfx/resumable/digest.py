"""Concrete content bindings independent of rfx dataclass equality."""

import dataclasses
import enum
import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from functools import cache
from pathlib import Path

import jax
import jaxlib
import numpy as np

from rfx.backend import backend_class
from rfx.core.drives import ScaledPulse
from rfx.sources.sources import CWSource, CustomWaveform, GaussianPulse, ModulatedGaussian

from .errors import BindingMismatchError, UnsupportedDynamicLeafError
from .waveforms import DelayedGaussianPulse, TableWaveform

SCHEMA_VERSION = "rfx-resumable-segment-v1"


def traced(value):
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(value))


def canonical(value, *, opaque=None):
    """Bind concrete content, excluding process-local cache identities.

    ComponentMaterials.grid_key stores id(grid array) for in-process stale
    checks. The descriptor binds the grid arrays and material operands.
    NodeArrays binds its columns directly, independently of its _keys cache.
    """
    if isinstance(value, jax.core.Tracer):
        raise UnsupportedDynamicLeafError("content binding requires concrete values")
    if isinstance(value, (jax.Array, np.ndarray, np.generic)):
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise BindingMismatchError("object arrays have no durable binding")
        return {"array": array.dtype.str, "shape": list(array.shape),
                "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, complex)):
        return canonical(np.asarray(value), opaque=opaque)
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, np.dtype):
        return {"dtype": value.name}
    if isinstance(value, type):
        return {"class": f"{value.__module__}.{value.__qualname__}"}
    if isinstance(value, enum.Enum):
        return {"enum": f"{type(value).__module__}.{type(value).__qualname__}", "value": canonical(value.value, opaque=opaque)}
    if isinstance(value, Mapping):
        items = [[canonical(k, opaque=opaque), canonical(v, opaque=opaque)]
                 for k, v in value.items()]
        return {"mapping": sorted(items, key=lambda item: json.dumps(item, sort_keys=True,
                                                                    separators=(",", ":")))}
    if isinstance(value, (tuple, list)):
        return {"sequence": type(value).__qualname__,
                "items": [canonical(v, opaque=opaque) for v in value]}
    if isinstance(value, (set, frozenset)):
        members = [canonical(v, opaque=opaque) for v in value]
        return {"set": sorted(members, key=lambda v: json.dumps(v, sort_keys=True))}
    cls = type(value)
    identity = f"{cls.__module__}.{cls.__qualname__}"
    if identity == "rfx.measurement.plan.NodeArrays":
        return {"type": identity, "columns": {name: canonical(getattr(value, name), opaque=opaque)
                            for name in ("i", "j", "k", "component", "area", "weight")}}
    if type(value) is DelayedGaussianPulse:
        return {"type": identity, "pulse": canonical(value.pulse, opaque=opaque),
                "delay": canonical(value.delay, opaque=opaque)}
    if type(value) is TableWaveform:
        return {"type": identity, "values": canonical(value.values, opaque=opaque),
                "dt": canonical(value.dt, opaque=opaque)}
    if type(value) is ScaledPulse:
        return {"type": identity, "pulse": canonical(value.pulse, opaque=opaque),
                "factors": canonical(value.factors, opaque=opaque)}
    if callable(value):
        if cls in (GaussianPulse, ModulatedGaussian, CWSource, CustomWaveform):
            return {"type": identity, "recipe": canonical(vars(value), opaque=opaque)}
        module = getattr(value, "__module__", cls.__module__)
        name = f"{module}.{getattr(value, '__qualname__', cls.__qualname__)}"
        if opaque is not None:
            opaque.append(name)
        return {"opaque_callable": name}
    if dataclasses.is_dataclass(value):
        return {"type": identity, "fields": {
            field.name: canonical(getattr(value, field.name), opaque=opaque)
            for field in dataclasses.fields(value)
            if not (identity == "rfx.model.materials.ComponentMaterials"
                    and field.name == "grid_key")}}
    if hasattr(value, "__dict__"):
        return {"type": identity, "fields": canonical(vars(value), opaque=opaque)}
    if isinstance(value, slice):
        return {"slice": [value.start, value.stop, value.step]}
    raise BindingMismatchError(f"no canonical descriptor for {identity}")


def digest(value, *, opaque=None):
    encoded = json.dumps(canonical(value, opaque=opaque), sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@cache
def _source_digest() -> str:
    """Hash installed Python modules using length-prefixed package-relative paths."""
    root = Path(__file__).resolve().parents[1]
    checksum = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts or path.name.startswith("._"):
            continue
        name = relative.as_posix().encode()
        checksum.update(len(name).to_bytes(8, "big"))
        checksum.update(name)
        checksum.update(hashlib.sha256(path.read_bytes()).digest())
    return checksum.hexdigest()


@cache
def _cpu_model() -> str:
    """Bind host-specific CPU code generation, including any masked ISA flags."""
    machine = platform.machine()
    system = platform.system()
    if system == "Linux":
        keys = {"model name", "CPU implementer", "CPU part", "flags", "Features", "isa"}
        try:
            lines = Path("/proc/cpuinfo").read_text().splitlines()
        except OSError:
            lines = []
        fields = {line.strip() for line in lines if line.partition(":")[0].strip() in keys}
        if fields:
            return " ".join([machine, *sorted(fields)])
    if system == "Darwin":
        try:
            brand = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            brand = ""
        if brand:
            return f"{machine} {brand}"
    return f"{machine} {platform.processor()}".strip()


def runtime_binding() -> dict:
    """Capture arithmetic settings afresh at each durable boundary."""
    import rfx

    device = jax.config.jax_default_device
    if isinstance(device, str) or device is None:
        device = jax.local_devices(backend=device)[0]
    backend = backend_class(device.platform).name
    precision = jax.config.jax_default_matmul_precision
    return {
        "schema": SCHEMA_VERSION,
        "rfx_python_tree": _source_digest(),
        "rfx_version": rfx.__version__,
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "numpy_version": np.__version__,
        "XLA_FLAGS": os.environ.get("XLA_FLAGS"),
        "jax_default_matmul_precision": None if precision is None else str(precision),
        "backend": backend,
        "platform_version": str(device.client.platform_version),
        "device_kind": str(device.device_kind),
        "cpu_model": _cpu_model() if backend == "cpu" else None,
        "topology": {"mode": "single_device", "device_count": 1,
                     "process_count": jax.process_count()},
        "x64": bool(jax.config.jax_enable_x64),
    }


def structure(value):
    leaves, tree = jax.tree_util.tree_flatten(value)
    specs = []
    for leaf in leaves:
        shape = tuple(leaf.shape) if hasattr(leaf, "shape") else np.shape(leaf)
        dtype = leaf.dtype if hasattr(leaf, "dtype") else np.asarray(leaf).dtype
        specs.append((shape, str(dtype)))
    return str(tree), tuple(specs)


def validate_structure(value, expected, label):
    if structure(value) != expected:
        raise UnsupportedDynamicLeafError(f"{label}: tree, shape, or dtype changed")


def normalize_parameters(parameters):
    import jax.numpy as jnp
    if isinstance(parameters, Mapping) and parameters.get("design_sigma_override", False) is None:
        parameters = {key: value for key, value in parameters.items() if key != "design_sigma_override"}
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x) if isinstance(x, (float, complex, int, bool)) and not isinstance(x, np.generic) else x, parameters)
