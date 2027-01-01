"""Compare the ordinary full scan and its result with interval execution."""

from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np

from rfx.api._dispatch import _setup_evaluated_at_trace_time
from rfx.core.jax_utils import declaration_setup
from rfx.stepping import graded_loop, uniform_loop
from rfx.stepping.staging import capture_request, package_request


def observe(sim, *, total_steps, entry="forward", **kwargs):
    """Read the uninterrupted carry before unpadding and package through the entry."""
    options = {**kwargs, "n_steps": total_steps}
    lane, args, kw = capture_request(sim, entry, options)
    module = {"uniform": uniform_loop, "graded": graded_loop}[lane]
    staged = _setup_evaluated_at_trace_time(distributed=False)
    with declaration_setup() if staged else nullcontext():
        loop = module.prepare_loop(*args, **kw)
        raw, *outputs = module.scan_loop(loop)
        physical = normalize_uniform(raw, loop.pad)
        low = module.assemble_loop(loop, physical, *outputs)
    return raw, package_request(sim, entry, options, lane, low), loop.pad


def bits(reference, actual):
    """Check every leaf byte, including the signs of zeros."""
    left, tree = jax.tree_util.tree_flatten_with_path(reference)
    right, other = jax.tree_util.tree_flatten(actual)
    assert tree == other
    assert left
    for (path, x), y in zip(left, right, strict=True):
        x, y = np.asarray(x), np.asarray(y)
        label = jax.tree_util.keystr(path)
        assert x.shape == y.shape and x.dtype == y.dtype, label
        assert x.tobytes() == y.tobytes(), label


def normalize_uniform(carry, pad):
    if pad is None:
        return carry
    from rfx.stepping.vector_pad import unpad_carry
    return unpad_carry(carry, pad)


def partition_observation(carry):
    """Independently split record buffers from frequency state."""
    records = {key: value for key, value in carry.items() if key in ("dft_time_records", "sparam_time_records", "coax_time_records", "msl_time_records")}
    persisted = {key: value for key, value in carry.items() if key not in records}
    return persisted, records


def compare_every_leaf(reference, actual, *, accumulated=False, dispersive_running_peak_sum=None, label=""):
    """Require complete leaf coverage before applying standing numerical bars."""
    def diagnostic(index="n/a", left=None, right=None, peak="n/a", max_abs_diff="n/a", tolerance="n/a"):
        shape = "n/a" if left is None else (left.shape, right.shape)
        dtype = "n/a" if left is None else (left.dtype, right.dtype)
        ulp_diff = max_abs_diff / float(np.spacing(np.float32(peak))) if isinstance(peak, float) and peak > 0 else "n/a"
        return (f"{label}: leaf {index}, shape={shape}, dtype={dtype}, peak={peak}, "
                f"max_abs_diff={max_abs_diff}, ulp_diff={ulp_diff}, tolerance={tolerance}")

    expected, tree = jax.tree_util.tree_flatten(reference)
    observed, other_tree = jax.tree_util.tree_flatten(actual)
    if str(tree) != str(other_tree) or len(expected) != len(observed):
        raise AssertionError(f"{diagnostic()}: every-leaf tree coverage differs")
    running_sums = None
    if dispersive_running_peak_sum is not None:
        candidates, sum_tree = jax.tree_util.tree_flatten(dispersive_running_peak_sum)
        running_sums = candidates if str(sum_tree) == str(tree) else [dispersive_running_peak_sum] * len(expected)
    checked = 0
    for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
        left, right = np.asarray(left), np.asarray(right)
        if left.shape != right.shape or left.dtype != right.dtype:
            raise AssertionError(f"{diagnostic(index, left, right)}: shape or dtype differs")
        if left.dtype == jax.dtypes.float0 or left.size == 0:
            checked += 1
            continue
        if not np.issubdtype(left.dtype, np.inexact):
            try:
                np.testing.assert_array_equal(left, right)
            except AssertionError as error:
                peak = float(np.max(np.abs(left.astype(np.float64))))
                max_abs_diff = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
                raise AssertionError(f"{diagnostic(index, left, right, peak, max_abs_diff, 0)}: {error}") from error
        else:
            left64 = left.astype(np.complex128 if np.iscomplexobj(left) else np.float64)
            right64 = right.astype(left64.dtype)
            assert np.all(np.isfinite(left64)) and np.all(np.isfinite(right64)), "physical leaves must be finite"
            finite = np.isfinite(left64)
            matching_nonfinite = (np.isnan(left64) & np.isnan(right64)) | (left64 == right64)
            peak = float(np.max(np.abs(left64[finite]))) if np.any(finite) else 0.0
            if running_sums is not None:
                tolerance = 1.2e-7 * running_sums[index]
            elif peak == 0.0:
                tolerance = 0.0
            elif accumulated:
                tolerance = 1e-4 * peak
            else:
                tolerance = 9 * float(np.spacing(np.float32(peak))) if peak else 0.0
            max_abs_diff = float(np.max(np.abs(left64[finite] - right64[finite]))) if np.any(finite) else 0.0
            details = diagnostic(index, left, right, peak, max_abs_diff, tolerance)
            if not np.array_equal(finite, np.isfinite(right64)) or not np.all(matching_nonfinite[~finite]):
                raise AssertionError(f"{details}: nonfinite value pattern differs")
            if not np.all(np.abs(left64[finite] - right64[finite]) <= tolerance):
                raise AssertionError(f"{details}: difference exceeds standing bar {tolerance}")
        checked += 1
    if checked != len(expected):
        raise AssertionError(f"{diagnostic()}: every-leaf comparison was disabled or incomplete")
    return checked


def compare_cross_trace_continuation(reference, actual, *, running_peak_sums=None):
    """Compare transform traces with per-step and summed-record bars.

    Kahan totals and corrected totals use 1e-4 of the total peak; residuals
    use nine float32 ULP of that peak. Tree metadata, shape and dtype
    must match before any numerical comparison. Optional family running sums
    apply only to fdtd and cpml; all other bars remain unchanged.
    """
    if hasattr(reference, "step") and jax.tree_util.tree_structure(reference) != jax.tree_util.tree_structure(actual):
        raise AssertionError("cross-trace continuation: metadata differs")
    expected, tree = jax.tree_util.tree_flatten((reference.parameters, reference.carry))
    observed, other_tree = jax.tree_util.tree_flatten((actual.parameters, actual.carry))
    if tree != other_tree or len(expected) != len(observed):
        raise AssertionError("cross-trace continuation: tree or metadata coverage differs")
    for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
        left, right = np.asarray(left), np.asarray(right)
        if left.shape != right.shape or left.dtype != right.dtype:
            raise AssertionError(f"cross-trace continuation: leaf {index} shape or dtype differs")
    field_keys = {"fdtd", "cpml", "debye", "lorentz", "tfsf", "rlc_states"}
    accumulated_keys = {"dft_planes", "flux_monitors", "ntff", "wire_sparam_accs",
                        "wire_sparams", "lumped_sparam_accs", "wire_refplane_accs", "coax_sparam_accs",
                        "_wire_sparam_comp", "_lumped_sparam_comp", "_graded_sparam_comp"}
    if set(reference.carry) != set(actual.carry):
        raise AssertionError("cross-trace continuation: carry key coverage differs")
    unknown = set(reference.carry) - field_keys - accumulated_keys
    if unknown:
        raise AssertionError(f"cross-trace continuation: unclassified carry keys {unknown}")

    def compare_pair(left, right, label):
        if not isinstance(left, (tuple, list)) or len(left) != 2:
            raise AssertionError(f"{label}: expected a Kahan total/compensation pair")
        total, comp = map(np.asarray, left)
        other_total, other_comp = map(np.asarray, right)
        if total.shape != comp.shape or total.dtype != comp.dtype:
            raise AssertionError(f"{label}: Kahan total and compensation shape or dtype differs")
        if total.dtype == jax.dtypes.float0 or not np.issubdtype(total.dtype, np.inexact):
            return compare_every_leaf(left, right, label=label)
        dtype = np.complex128 if np.iscomplexobj(total) else np.float64
        total, comp = total.astype(dtype), comp.astype(dtype)
        other_total, other_comp = other_total.astype(dtype), other_comp.astype(dtype)
        assert all(np.all(np.isfinite(a)) for a in (total, comp, other_total, other_comp)), "physical Kahan leaves must be finite"
        finite = np.isfinite(total)
        peak = float(np.max(np.abs(total[finite]))) if np.any(finite) else 0.0
        for name, a, b, tolerance in (
                ("total", total, other_total, 1e-4 * peak),
                ("total-comp", total - comp, other_total - other_comp, 1e-4 * peak),
                ("comp", comp, other_comp, 0.0 if peak == 0 else 9 * float(np.spacing(np.float32(peak))))):
            finite = np.isfinite(a)
            matching_nonfinite = (np.isnan(a) & np.isnan(b)) | (a == b)
            if not np.array_equal(finite, np.isfinite(b)) or not np.all(matching_nonfinite[~finite]):
                raise AssertionError(f"{label}[{name}]: nonfinite value pattern differs")
            difference = np.abs(a[finite] - b[finite])
            if not np.all(difference <= tolerance):
                raise AssertionError(f"{label}[{name}]: max_abs_diff={float(np.max(difference))}, "
                                     f"peak(total)={peak}, tolerance={tolerance}")
        return 2

    checked = compare_every_leaf(reference.parameters, actual.parameters, label="parameters")
    for key, left in reference.carry.items():
        right = actual.carry[key]
        label = f"state[{key}]"
        if key == "ntff" and left is not None:
            for name in left._fields:
                if not name.startswith("c_"):
                    checked += compare_pair((getattr(left, name), getattr(left, "c_" + name)),
                                            (getattr(right, name), getattr(right, "c_" + name)),
                                            f"{label}.{name}")
        elif key in {"dft_planes", "flux_monitors"} and left is not None:
            for index, (a, b) in enumerate(zip(left, right, strict=True)):
                if key == "dft_planes":
                    checked += compare_pair(a, b, f"{label}[{index}]")
                else:
                    if len(a) != 4:
                        raise AssertionError(f"{label}[{index}]: expected four Kahan channel pairs")
                    for channel, (x, y) in enumerate(zip(a, b, strict=True)):
                        checked += compare_pair(x, y, f"{label}[{index}][{channel}]")
        else:
            checked += compare_every_leaf(
                left, right, accumulated=key in accumulated_keys, label=label,
                dispersive_running_peak_sum=(running_peak_sums.get(key)
                                             if running_peak_sums is not None and key in {"fdtd", "cpml"} else None))
    if checked != len(expected):
        raise AssertionError("cross-trace continuation: every-leaf comparison was incomplete")
    return checked


def field_families(key, state):
    """Name the physical families used by the standing running-sum law."""
    if key == "fdtd":
        families = (("ex", "ey", "ez"), ("hx", "hy", "hz"))
    elif key == "cpml":
        families = tuple(tuple(n for n in state._fields if n.startswith(prefix))
                         for prefix in ("psi_e", "psi_h"))
    elif key == "debye":
        families = (("px", "py", "pz"),)
    elif key == "lorentz":
        families = (("px", "py", "pz"), ("vx", "vy", "vz"))
    else:
        raise ValueError(f"unknown running-sum family {key}")
    assert set(state._fields) == {n for family in families for n in family} | ({"step"} if key == "fdtd" else set())
    return families


def family_peaks(carry, keys=("fdtd", "cpml"), *, array_module=jnp):
    """Reduce each family to one peak without retaining field histories."""
    xp = array_module
    return {key: tuple(xp.max(xp.stack(tuple(
        xp.max(xp.abs(getattr(carry[key], name)), initial=0.0) for name in family)))
                       for family in field_families(key, carry[key]))
            for key in keys if carry[key] is not None}


def family_running_peak_sums(reference, peak_history):
    """Sum per-step family peaks in host precision and match each state tree."""
    result = {}
    for key, peaks in peak_history.items():
        state = reference[key]
        values = {name: 0.0 for name in state._fields}
        for family, history in zip(field_families(key, state), peaks, strict=True):
            values.update(dict.fromkeys(family, float(np.sum(np.asarray(history), dtype=np.float64))))
        result[key] = state._replace(**values)
    return result
