"""Prepared-product entries for the existing array-based time steppers.

These entries unpack the solve-owned operands. Metadata holds a weak reference
back to this product; no reporting assembly participates in stepping.
"""
from collections.abc import Callable
from contextvars import ContextVar
from copy import copy
from dataclasses import fields


_STEP_HOOK: ContextVar[Callable | None] = ContextVar("_step_hook", default=None)


def stage(product, *, grid=None, materials=None, **updates):
    """Complete a prepared product with the runner's actual stage operands."""
    owner = product._prepared_owner or product
    if owner is not product:
        for item in fields(product):
            if item.name != "_prepared_owner":
                object.__setattr__(owner, item.name, getattr(product, item.name))
    if grid is not None:
        updates["grid"] = grid
    if materials is not None:
        updates["materials"] = materials
    for name, value in updates.items():
        object.__setattr__(owner, name, value)
    return owner


def release_dense(product):
    """Keep the prepared identity while transferring dense arrays to slabs."""
    for name, value in dict(materials=None, pec_cells=None, pec_edges=None,
        sheets=(), wires=(), sheet_impedance=(), geometry_masks={}, assembly_entries=(),
        assembly=(), sheet_operator=None, _prepared_owner=None).items():
        object.__setattr__(product, name, value)
    object.__setattr__(product, "_dense_released", True)


def advance(product, stepper, *args, _operand_layout="grid", **kwargs):
    """Step with the product taken by the runner, using its final operands.

    One-device and wrapped slab steps sample from the attached plan; the
    subgridded plan carries no channels (its runner owns sampling).
    """
    observer = getattr(getattr(product, "_prepared_solve", None), "sim", None)
    observer = getattr(observer, "_terminal_preparation", None)
    if observer is not None:
        from rfx.model.terminal_readback import (
            _ports, active_terminal_scope, refuse_terminal_source_preparation,
        )
        if not _ports(observer.sim):
            refuse_terminal_source_preparation(observer.sim, 'an invocation without one-cell lumped ports')
    operands = list(args)
    layout = _operand_layout
    observe_energy = kwargs.pop("_observe_energy", True) and getattr(
        getattr(getattr(product, "_prepared_solve", None), "sim", None), "_energy_windows", ())
    if observe_energy and layout != "grid":
        from rfx.errors import RfxUnsupported
        raise RfxUnsupported(f"energy_windows does not support the {layout!r} scan layout")
    plan = getattr(getattr(product, "_prepared_solve", None), "measurement", None)
    attached = plan is not None and plan.path != "run_subgridded"
    if attached and layout in ("grid", "wrapped_uniform_slab", "graded_slab"):
        kwargs["measurement"] = plan
    if layout == "grid" and plan is not None and plan.path == "run_subgridded":
        operands[:2] = product.grid, product.materials
    elif layout == "grid":
        operands[:2] = product.grid, [product.materials]
        if "pec_edge_masks" in kwargs:
            kwargs["pec_edge_masks"] = product.pec_edges
        if attached:
            from rfx.measurement.accumulators import validate_flux_prefix
            validate_flux_prefix(product._prepared_solve.sim, product.grid, plan,
                                 kwargs.get("flux_monitors") or ())
        if observe_energy:
            from rfx.measurement.energy_windows import prepare
            kwargs["energy_plan"] = prepare(product._prepared_solve.sim, product)
        from rfx.model.source_admission import LumpedRLCInputs
        admissions = [value for value in (*operands, *kwargs.values())
                      if isinstance(value, LumpedRLCInputs)]
        for value in admissions:
            sim, _ = value.admission
            value.admission = (sim, copy(product))
        del admissions
        release_dense(product)
    elif layout == "wrapped_uniform_slab":
        operands.insert(0, [product.grid, product.materials, product.pec_edges])
        release_dense(product)
    elif layout == "slab":
        kwargs["sharded_materials"] = product.materials
        kwargs["sharded_pec_mask"] = product.pec_edges
    elif layout == "graded_slab":
        operands[:3] = product.grid, product.materials, product.pec_edges
    elif layout == "disjoint":
        operands[1] = product.kernel_context[0]

    def invoke():
        hook = _STEP_HOOK.get()
        if hook is not None:
            return hook(stepper, tuple(operands), kwargs)
        if observer is not None:
            with active_terminal_scope(observer):
                return stepper(*operands, **kwargs)
        return stepper(*operands, **kwargs)

    if layout != "grid":
        return invoke()
    from rfx.model.host_assembly import commit_to_device, target_device_scope
    probe_kwargs = {k: v for k, v in kwargs.items() if k != "measurement"}
    with target_device_scope(operands, probe_kwargs) as target:
        if target is not None:
            for idx, value in enumerate(operands):
                if idx == 1 and isinstance(value, list) and len(value) == 1:
                    value[0] = commit_to_device(value[0], target)
                else:
                    operands[idx] = commit_to_device(value, target)
            for key in probe_kwargs:
                kwargs[key] = commit_to_device(kwargs[key], target)
        return invoke()
