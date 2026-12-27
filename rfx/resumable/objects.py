"""Array templates for ordinary result objects."""

import dataclasses

import jax
import numpy as np


def array_template(value, *, preserve_numpy=False):
    """Separate array leaves without retaining a tracer in static metadata."""
    arrays: list = []

    def visit(item):
        if preserve_numpy and isinstance(item, (np.ndarray, np.generic)):
            return ("static", item)
        if isinstance(item, (jax.Array, jax.core.Tracer, np.ndarray, np.generic)):
            index = len(arrays)
            arrays.append(item)
            return ("array", index)
        if isinstance(item, dict):
            return ("dict", type(item), tuple((k, visit(v)) for k, v in item.items()))
        if isinstance(item, (tuple, list)):
            return ("sequence", type(item), tuple(visit(v) for v in item))
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            return ("dataclass", type(item), tuple((f.name, visit(getattr(item, f.name))) for f in dataclasses.fields(item)))
        return ("static", item)

    template = visit(value)
    return tuple(arrays), template


def restore_template(template, arrays):
    kind, *parts = template
    if kind == "array":
        return arrays[parts[0]]
    if kind == "static":
        return parts[0]
    cls, children = parts
    if kind == "dict":
        return cls((k, restore_template(v, arrays)) for k, v in children)
    if kind == "sequence":
        values = [restore_template(v, arrays) for v in children]
        return cls(*values) if hasattr(cls, "_fields") else cls(values)
    result = object.__new__(cls)
    for name, child in children:
        object.__setattr__(result, name, restore_template(child, arrays))
    return result
