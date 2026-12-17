"""Annotations cover the live public surface, including re-exports and mixins."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.source_scan


PARAMETER_ALLOWLIST = {
    ('rfx.simulation.make_port_source', 'port'):
        "capped file at its limit; no import line for LumpedPort",
    ('rfx.measurement.probes.wire_port_voltage', 'state'):
        "capped file at its limit; no import line for FDTDState",
    ('rfx.measurement.probes.wire_port_voltage', 'grid'):
        "capped file at its limit; no import line for NonUniformGrid",
    ('rfx.measurement.probes.wire_port_voltage', 'pec_edge_masks'):
        "capped file at its limit; no import line for np.ndarray",
    ('rfx.measurement.probes.wire_port_current', 'state'):
        "capped file at its limit; no import line for FDTDState",
    ('rfx.measurement.probes.wire_port_current', 'grid'):
        "capped file at its limit; no import line for NonUniformGrid",
    ('rfx.measurement.probes.wire_port_current', 'pec_edge_masks'):
        "capped file at its limit; no import line for np.ndarray",
    ('rfx.measurement.probes.extract_s_matrix_wire', 'materials'):
        "capped file at its limit; no import line for MaterialArrays",
}


def public_functions():
    """Resolve lazy exports and inherited methods before scanning definitions."""
    import rfx

    exports = [(name, getattr(rfx, name)) for name in rfx.__all__]
    classes = (
        rfx.NonUniformGrid,
        rfx.Simulation, rfx.Grid, rfx.Box, rfx.Cylinder, rfx.Sphere,
        rfx.PolylineWire, rfx.CurvedPatch, rfx.Via,
    )
    methods = [
        getattr(fn, "__func__", fn)
        for cls in classes
        for name, fn in inspect.getmembers(cls)
        if not name.startswith("_") and (inspect.isfunction(fn) or inspect.ismethod(fn))
    ]
    return [fn for _, fn in exports if inspect.isfunction(fn)] + methods


def annotation_errors(functions, sources=None):
    """Return file:line diagnostics; optional sources support AST mutations."""
    trees = {} if sources is None else dict(sources)
    errors = []
    for fn in functions:
        fn = inspect.unwrap(fn)
        path = Path(inspect.getsourcefile(fn))
        if path not in trees:
            trees[path] = ast.parse(path.read_text(), filename=str(path))
        node = next(n for n in ast.walk(trees[path])
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name == fn.__code__.co_name
                    and min([n.lineno] + [d.lineno for d in n.decorator_list])
                    <= fn.__code__.co_firstlineno <= n.body[0].lineno)
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                node.args.vararg, node.args.kwarg]
        missing = [a.arg for a in args if a is not None
                   and a.arg not in {"self", "cls"} and a.annotation is None
                   and (f"{fn.__module__}.{fn.__qualname__}", a.arg) not in PARAMETER_ALLOWLIST]
        if node.returns is None:
            missing.append("return")
        if missing:
            label = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            errors.append(f"{label}:{node.lineno}: {node.name}: missing {', '.join(missing)}")
    return errors


def test_public_api_annotated():
    assert not (errors := annotation_errors(public_functions())), "\n".join(errors)


def test_wire_bounds_have_the_shape_return_type():
    from typing import get_type_hints

    from rfx.geometry.csg import PolylineWire, Shape

    required = get_type_hints(Shape.bounding_box)["return"]
    assert get_type_hints(PolylineWire.bounding_box)["return"] == required


def test_graded_grid_layout_and_traced_returns():
    from typing import get_type_hints

    import jax
    import numpy as np
    from rfx import NonUniformGrid

    for layout in (NonUniformGrid.shape, NonUniformGrid.axis_pads):
        assert get_type_hints(layout.fget)["return"] == tuple[int, int, int]
    for metric in (NonUniformGrid.cells, NonUniformGrid.duals):
        assert get_type_hints(metric)["return"] == np.ndarray | jax.Array
    for value in (NonUniformGrid.node_of, NonUniformGrid.boundary_cell):
        assert get_type_hints(value)["return"] == float | jax.Array
