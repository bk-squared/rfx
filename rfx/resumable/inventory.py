"""Disjoint carry ownership and the scratch-buffer rehydration bridge."""

import jax
import jax.numpy as jnp

from .errors import UnsupportedContinuationLeafError, UnsupportedOwnerError

PERSISTED = frozenset((
    "fdtd", "cpml", "debye", "lorentz", "dft_planes", "flux_monitors",
    "wire_sparam_accs", "_wire_sparam_comp", "lumped_sparam_accs", "_lumped_sparam_comp",
    "wire_sparams", "_graded_sparam_comp", "ntff",
))
REFUSED = frozenset((
    "current_moments", "waveguide_port_accs",
    "tfsf", "rlc_states", "wire_refplane_accs", "_wire_refplane_comp",
    "coax_sparam_accs", "_coax_sparam_comp", "coax_time_records", "msl_time_records",
    "adjoint_settling",
))
RECORDS = frozenset(("dft_time_records", "sparam_time_records"))
OWNER_KINDS = frozenset(("probe", "point", "dft_plane", "flux", "flux_monitor", "wire",
                         "lumped", "waveguide", "ntff",
                         "current_moments", "current_moment", "identification"))


def validate_owners(plan):
    if plan is None:
        return
    for owner in plan.owners:
        if owner.kind not in OWNER_KINDS:
            raise UnsupportedOwnerError(f"unclassified measurement owner {owner.id}: {owner.kind}")


def split(carry):
    """Separate time arrays from frequency state and cursors."""
    refused = REFUSED.intersection(carry)
    if refused:
        raise UnsupportedContinuationLeafError(f"unsupported carry keys: {sorted(refused)}")
    unknown = set(carry) - PERSISTED - RECORDS
    if unknown:
        raise UnsupportedContinuationLeafError(f"unclassified carry keys: {sorted(unknown)}")
    state = {key: value for key, value in carry.items() if key in PERSISTED}
    records = {key: value for key, value in carry.items() if key in RECORDS}
    return state, records


def rehydrate(state, records):
    return {**state, **records}


def scratch(template):
    return jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), template)


def slice_records(records, start, end):
    return jax.tree_util.tree_map(lambda x: x[start:end], records)


def concatenate(records):
    if not records:
        return {}
    return jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *records)


def leaf_inventory(carry, plan=None):
    """Classify every physical leaf and every immutable plan owner exactly once."""
    validate_owners(plan)
    state, records = split(carry)
    result = {}
    for classification, tree in (("persisted_carry", state), ("chunked_record", records)):
        for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]:
            name = f"{classification}:{jax.tree_util.keystr(path)}"
            result[name] = classification
    for owner in (() if plan is None else plan.owners):
        result[f"owner:{owner.id}"] = "immutable_rebound"
    if len(result) != len(jax.tree_util.tree_leaves(carry)) + (0 if plan is None else len(plan.owners)):
        raise UnsupportedContinuationLeafError("leaf inventory is not exhaustive and disjoint")
    return result
