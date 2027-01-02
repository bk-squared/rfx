"""Record time-stepping scans across the declaration setup boundary."""
from functools import partial

import jax
from jax.custom_derivatives import SymbolicZero
from jax.sharding import PartitionSpec
import numpy as np

from rfx._host_limits import check_map_count
from rfx.backend import backend_class
from rfx.core.jax_utils import _REGION, compile_time_switch, is_tracer


def _optimization_barrier(values):
    """``jax.lax.optimization_barrier``; before JAX made it public (the
    declared 0.4.20 floor) the same primitive is ``jax._src.ad_checkpoint``'s."""
    barrier = getattr(jax.lax, "optimization_barrier", None)
    if barrier is None:
        from jax._src.ad_checkpoint import _optimization_barrier as barrier
    return barrier(values)


_VARIES = object()


def _is_literal(v):
    return hasattr(v, "val")


def _called(eqn):
    """Program and constants of a nested ``jax.jit``, ``jax.checkpoint`` or ``jax.shard_map`` call, or None."""
    if eqn.primitive.name not in ("jit", "pjit", "checkpoint", "remat", "remat2", "shard_map"):
        return None
    inner = eqn.params["jaxpr"]
    return getattr(inner, "jaxpr", inner), tuple(getattr(inner, "consts", ()))


def _read(eqn, env):
    return [v.val if _is_literal(v) else env.get(v, _VARIES) for v in eqn.invars]


def _evaluate(jaxpr, eqn, values):
    given = {v: x for v, x in zip(eqn.invars, values) if not _is_literal(v)}
    alone = jaxpr.replace(eqns=[eqn], constvars=[], invars=list(given), outvars=list(eqn.outvars),
                          effects=eqn.effects)
    return jax.core.eval_jaxpr(alone, [], *given.values())


def _plan(jaxpr, varies):
    """What can be formed before the loop, one entry per equation.

    A tuple for an equation that reads nothing a step changes: its results,
    None for one that the loop does not read. A list for a nested call that
    has such equations of its own. None for the others.
    """
    moving = {v for v, moves in zip((*jaxpr.constvars, *jaxpr.invars), varies) if moves}
    plan, read = [], {v for v in jaxpr.outvars if not _is_literal(v)}
    for eqn in jaxpr.eqns:
        moves = [not _is_literal(v) and v in moving for v in eqn.invars]
        if eqn.effects or any(moves):
            inner = _called(eqn)
            plan.append(None if inner is None else _plan(inner[0], (*[False] * len(inner[1]), *moves)))
            moving.update(eqn.outvars)
            read.update(v for v in eqn.invars if not _is_literal(v))
        else:
            plan.append(tuple(eqn.outvars))
    return [tuple(v if v in read else None for v in entry) if isinstance(entry, tuple) else entry for entry in plan]


def _on_ranks(eqn, f, in_specs, out_specs):
    given = eqn.params
    return jax.shard_map(f, mesh=given["mesh"], in_specs=in_specs, out_specs=out_specs,
                         axis_names=given["newly_manual_axes"], check_vma=given["check_vma"])


def _differs(eqn, v):
    """The mesh axes along which the devices may hold different values of ``v``.

    With ``check_vma=False``, as rfx's slab steps are called, JAX does not
    keep them: then all. An array taken for a copy that every device holds
    would have its derivative divided by the number of devices.
    """
    if not eqn.params["check_vma"]:
        return eqn.params["newly_manual_axes"]
    return v.aval.mat.varying if hasattr(v.aval, "mat") else v.aval.vma


def _single(eqn, v):
    return bool(_differs(eqn, v)) and not v.aval.shape


def _rank_specs(eqn, plan):
    """An array that differs between the devices leaves the call joined along its first axis, a number as one entry each.

    The step then reads such an array as it comes in, and the derivative
    stores nothing for it.
    """
    names = eqn.params["mesh"].axis_names
    return jax.tree_util.tree_map(
        lambda v: PartitionSpec(tuple(n for n in names if n in _differs(eqn, v))) if _differs(eqn, v)
        else PartitionSpec(), plan)


def _fixed_part(jaxpr, plan, inputs):
    """The arrays of :func:`_plan`, from the inputs that no step changes; the others are ``_VARIES``."""
    env = {v: x for v, x in zip((*jaxpr.constvars, *jaxpr.invars), inputs) if x is not _VARIES}
    formed = []
    for eqn, entry in zip(jaxpr.eqns, plan):
        if isinstance(entry, tuple):
            values = _evaluate(jaxpr, eqn, _read(eqn, env))
            env.update(zip(eqn.outvars, values))
            entry = tuple(None if v is None else x for v, x in zip(entry, values))
        elif entry is not None and jax.tree_util.tree_leaves(entry):
            inner, consts = _called(eqn)
            values = (*consts, *_read(eqn, env))
            if eqn.primitive.name == "shard_map":
                given = {i: x for i, x in enumerate(values) if x is not _VARIES}

                def form(given, eqn=eqn, inner=inner, plan=entry, n=len(values)):
                    formed = _fixed_part(inner, plan, [given.get(i, _VARIES) for i in range(n)])
                    return jax.tree_util.tree_map(lambda v, x: x[None] if _single(eqn, v) else x, plan, formed)

                entry = _on_ranks(eqn, form, ({i: eqn.params["in_specs"][i] for i in given},),
                                  _rank_specs(eqn, entry))(given)
            else:
                entry = _fixed_part(inner, entry, values)
        formed.append(entry)
    return formed


def _jvp(f, primals, tangents):
    """``jax.jvp`` over the operands that move, for a rule with ``symbolic_zeros=True``."""
    operands, tree = jax.tree_util.tree_flatten(primals)
    rates = jax.tree_util.tree_leaves(tangents)
    moving = [i for i, rate in enumerate(rates) if not isinstance(rate, SymbolicZero)]

    def of(moved):
        moved = dict(zip(moving, moved))
        return f(*jax.tree_util.tree_unflatten(tree, [moved.get(i, x) for i, x in enumerate(operands)]))

    return jax.jvp(of, ([operands[i] for i in moving],), ([rates[i] for i in moving],))


def _copies(variables, kept):
    return {i: kept[v] for i, v in enumerate(variables) if not _is_literal(v) and v in kept}


def _kept(given, copies):
    return [copies.get(i, x) for i, x in enumerate(given)]


def _derived_from_copies(f):
    """``f(given)``, with a derivative that reads and stores the copies of the operands that have one."""
    @jax.custom_jvp
    def value(given, copies):
        return f(given)

    def derivative(primals, tangents):
        return value(*primals), _jvp(lambda given, copies: f(_kept(given, copies)), primals, tangents)[1]

    value.defjvp(derivative, symbolic_zeros=True)
    return value


@jax.custom_jvp
def _derived_as(value, copy):
    """``value``, with the derivative of ``copy``."""
    return value


@_derived_as.defjvp
def _derivative_of_the_copy(primals, tangents):
    return _derived_as(*primals), tangents[1]


_AGAIN = ("scatter", "scatter-add", "dynamic_update_slice", "concatenate", "pad", "select_n",
          "custom_jvp_call")
_LOOPS = ("scan", "while", "cond", "custom_jvp_call", "custom_vjp_call")


def _changing_part(jaxpr, plan, inputs, copies, fixed, again=True):
    """The program's outputs, with a derivative that reads the results of :func:`_fixed_part`.

    The step forms its values as the plain loop does, so that the compiler
    rounds them alike; read from outside, a coefficient would drift the
    record by a further unit in the last place for each unit of the summed
    peak field. ``copies`` holds the array of :func:`_fixed_part` for each
    input that has one, by position. A loop or a call with a rule of its own
    reads the copy itself: its operands are whole arrays in either case. So
    does an equation with an effect, such as a user's ``jax.debug.callback``,
    which a derivative rule would run a second time.

    Each result that has a copy takes its derivative from it alone. One rule
    for all results of a call would make a zero tangent for those that the
    design does not move, and what multiplies it would be stored at every step.

    Where a constant part joins an array (``x.at[face].set(0.)``, a zero
    slab beside the field), the derivative makes a zero array of that part,
    and a derivative rule of rfx makes its index arrays. They would be
    stored at every step; under ``jax.checkpoint`` the reverse pass makes
    them again. ``again`` is False inside a step that is itself under it.
    """
    variables = (*jaxpr.constvars, *jaxpr.invars)
    env, kept = dict(zip(variables, inputs)), {variables[i]: x for i, x in copies.items()}
    for eqn, entry, values in zip(jaxpr.eqns, plan, fixed):
        given = _read(eqn, env)
        if isinstance(entry, tuple):
            kept.update((v, x) for v, x in zip(eqn.outvars, values) if x is not None)
            values = _evaluate(jaxpr, eqn, [x if _is_literal(v) else jax.lax.stop_gradient(x)
                                            for v, x in zip(eqn.invars, given)])
        else:
            copies, inner = _copies(eqn.invars, kept), _called(eqn)
            if inner is None:
                form = partial(_evaluate, jaxpr, eqn)
                if again and eqn.primitive.name in _AGAIN:
                    form = jax.checkpoint(form, prevent_cse=False)
                if copies and not eqn.effects and eqn.primitive.name not in _LOOPS:
                    values = _derived_from_copies(form)(given, copies)
                else:
                    values = form(_kept(given, copies))
            elif not (copies or jax.tree_util.tree_leaves(entry)) and "policy" in eqn.params:
                values = _evaluate(jaxpr, eqn, given)
            else:
                step = partial(_changing_part, inner[0], entry, again=again and "policy" not in eqn.params)
                given, copies = (*inner[1], *given), {len(inner[1]) + i: x for i, x in copies.items()}
                if "policy" in eqn.params:
                    step = jax.checkpoint(step, prevent_cse=eqn.params["prevent_cse"], policy=eqn.params["policy"])
                elif eqn.primitive.name == "shard_map":
                    specs = tuple(eqn.params["in_specs"])
                    step = _on_ranks(eqn, partial(_on_one_rank, eqn, step, entry),
                                     (specs, {i: specs[i] for i in copies}, _rank_specs(eqn, entry)),
                                     list(eqn.params["out_specs"]))
                values = step(given, copies, values)
        env.update(zip(eqn.outvars, values))
    return [v.val if _is_literal(v) else _derived_as(env[v], kept[v]) if v in kept else env[v] for v in jaxpr.outvars]


def _on_one_rank(eqn, step, plan, inputs, copies, fixed):
    return step(inputs, copies, jax.tree_util.tree_map(lambda v, x: x[0] if _single(eqn, v) else x, plan, fixed))


def _loop_reads(closed):
    """The program without the equations whose results nothing reads and the arrays that only they read.

    JAX drops both from a scan, but not from a call with a derivative rule: a
    compiled run would take an argument for each array.
    """
    jaxpr = closed.jaxpr
    eqns, read = [], {v for v in jaxpr.outvars if not _is_literal(v)}
    for eqn in reversed(jaxpr.eqns):
        if eqn.effects or not read.isdisjoint(eqn.outvars):
            eqns.insert(0, eqn)
            read.update(v for v in eqn.invars if not _is_literal(v))
    kept = {v: x for v, x in zip(jaxpr.constvars, closed.consts) if v in read}
    return closed.replace(jaxpr=jaxpr.replace(eqns=eqns, constvars=list(kept)), consts=list(kept.values()))


def _program(jaxpr, out_tree, consts, *steps):
    return jax.tree_util.tree_unflatten(
        out_tree, jax.core.eval_jaxpr(jaxpr, consts, *jax.tree_util.tree_leaves(steps)))


def _split_loop(jaxpr, out_tree, scan, consts, init, xs):
    """The loop with a derivative that reads everything no step changes from before it."""
    plan = _plan(jaxpr, (*[False] * len(consts), *[True] * len(jaxpr.invars)))
    fixed = _optimization_barrier(jax.jit(
        lambda consts: _fixed_part(jaxpr, plan, (*consts, *[_VARIES] * len(jaxpr.invars))))(consts))

    def body(*steps):
        inputs = (*consts, *jax.tree_util.tree_leaves(steps))
        return jax.tree_util.tree_unflatten(
            out_tree, _changing_part(jaxpr, plan, inputs, {}, fixed))

    return scan(body, init, xs)


def _loop(jaxpr, out_tree, scan):
    """The plain loop as a function of every array it reads, with the derivative of :func:`_split_loop`."""
    @jax.custom_jvp
    def loop(consts, init, xs):
        return scan(partial(_program, jaxpr, out_tree, consts), init, xs)

    loop.defjvp(partial(_jvp, partial(_split_loop, jaxpr, out_tree, scan)), symbolic_zeros=True)
    return loop


def step_scan(f, init, xs=None, length=None, **kwargs):
    """``jax.lax.scan``; from JAX 0.12.2 on, its derivative forms once, before the loop, what no step changes.

    From that version the derivative of a scan stores every array that the
    body forms from constants once per step
    (https://github.com/jax-ml/jax/issues/43772): the update
    coefficients of the whole grid, 39 to 45 arrays per step instead of 6.
    Read from outside the loop, such an array is kept once. The barrier
    keeps the compiler from forming it again inside the loop, so a plain and
    a jitted call read the same values.

    Only the derivative reads those arrays. A step forms its values as
    ``jax.lax.scan`` does, so the compiler rounds a differentiated run no
    differently, and a loop that nothing is differentiated through is
    ``jax.lax.scan`` of the same program.

    Finding out traces the step. Under ``jax.disable_jit()`` the step reads
    arrays and no tracers, so the loop is ``jax.lax.scan`` there.
    """
    return split_steps(partial(jax.lax.scan, length=length, **kwargs), f, init, xs)


def split_steps(scan, f, init, xs):
    """``scan(f, init, xs)`` with the derivative that :func:`step_scan` describes.

    ``scan`` runs the steps, ``jax.lax.scan`` or a loop that rounds a step as
    it does. Every loop that continues another one takes its steps through
    here, so that the derivative of both reads the same coefficients.
    """
    if jax.__version_info__ < (0, 12, 2) or jax.config.jax_disable_jit:
        return scan(f, init, xs)
    x0 = jax.tree_util.tree_map(
        lambda a: jax.ShapeDtypeStruct(a.shape[1:], a.dtype, weak_type=jax.typeof(a).weak_type), xs)
    closed, out_shape = jax.make_jaxpr(f, return_shape=True)(init, x0)
    closed = _loop_reads(closed)
    operands = (list(closed.consts), init, xs)
    settles = any(jax.typeof(a).dtype != b.dtype
                  for a, b in zip(jax.tree_util.tree_leaves(init), jax.tree_util.tree_leaves(out_shape)))
    if settles or not any(map(is_tracer, jax.tree_util.tree_leaves(operands))):
        return scan(f, init, xs)
    return _loop(closed.jaxpr, jax.tree_util.tree_structure(out_shape), scan)(*operands)


def _opaque(tree, anchor):
    """``tree`` with every concrete array behind one ``optimization_barrier``.

    The barrier is the identity on values, bit for bit and for every dtype;
    its outputs are operands of the outer trace that the compiler cannot
    read. With ``anchor`` (the fallback, where the region still evaluates
    concrete operations at once) the barrier also takes the anchor, a tracer
    of the outer trace, so it is recorded there and not evaluated.
    """
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    picked = [i for i, leaf in enumerate(leaves)
              if hasattr(leaf, "dtype") and not is_tracer(leaf)]
    if picked:
        values = [leaves[i] for i in picked]
        if anchor is None:
            values = _optimization_barrier(values)
        else:
            _, values = _optimization_barrier((anchor, values))
        for i, value in zip(picked, values):
            leaves[i] = value
    return jax.tree_util.tree_unflatten(treedef, leaves)


def _one_value(leaf):
    """The value of a concrete CPU array that holds one bit pattern throughout, else ``None``.

    NumPy reads the array where it lies. The same test in JAX compiles a program for each shape, which a user
    waits for at the first call. A 64-bit array under 32-bit JAX is left alone, so the scan still refuses it.
    """
    if (not isinstance(leaf, jax.Array) or is_tracer(leaf) or leaf.size < 2 or getattr(leaf, "weak_type", False)
            or jax.dtypes.canonicalize_dtype(leaf.dtype) != leaf.dtype
            or [backend_class(d.platform).device_memory for d in leaf.devices()] != ["none"]):
        return None
    flat = np.asarray(leaf).reshape(-1)
    words = flat.view(f"u{flat.real.dtype.itemsize}").reshape(flat.size, -1)
    return flat[0] if (words == words[0]).all() else None


def _one_value_leaves(tree):
    """``tree`` with each concrete CPU array of one repeated value as that value, and the function that fills them again.

    The fields start as zeros. JAX 0.12 hands such an array to the compiled program whole, and the program copies it
    once more before the loop.
    """
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    values = [_one_value(leaf) for leaf in leaves]
    shapes = {i: leaf.shape for i, (leaf, value) in enumerate(zip(leaves, values)) if value is not None}
    with jax.ensure_compile_time_eval():
        leaves = [leaf if value is None else jax.numpy.asarray(value) for leaf, value in zip(leaves, values)]

    def filled(tree):
        values = jax.tree_util.tree_leaves(tree)
        return treedef.unflatten([jax.numpy.broadcast_to(v, shapes[i]) if i in shapes else v
                                  for i, v in enumerate(values)])
    return treedef.unflatten(leaves), filled


def _scan_with_opaque_operands(f, init, xs, length, kwargs, anchor):
    """``jax.lax.scan(f, init, xs)`` recorded over operands the compiler cannot read.

    A scan's operands are its carry, its ``xs`` and the arrays its body
    closes over. A plain call passes every one of them to the compiled loop
    as an argument. Here they are concrete, and recorded as they are they
    would become constants of the caller's program that XLA rewrites the
    loop around: on an absorbing (CPML) board the jitted probe record then
    drifted 20-170 float32 ULP at its peak from the plain call's over 200
    steps. So the body is traced once to find the arrays it closes over, and
    those, the carry and ``xs`` enter the loop through :func:`_opaque`; the
    loop then compiles as in the plain call.
    """
    leading = [a.shape[0] for a in jax.tree_util.tree_leaves(xs)
               if hasattr(a, "shape")]
    if (length == 0) or (leading and leading[0] == 0):
        return step_scan(f, init, xs, length=length, **kwargs)
    x0 = None if xs is None else jax.tree_util.tree_map(lambda a: a[0], xs)
    closed, out_shape = jax.make_jaxpr(f, return_shape=True)(init, x0)
    init, filled = _one_value_leaves(init)
    consts, init, xs = _opaque((list(closed.consts), init, xs), anchor)
    init = filled(init)
    jaxpr = closed.jaxpr
    out_tree = jax.tree_util.tree_structure(out_shape)

    def body(carry, x):
        out = jax.core.eval_jaxpr(
            jaxpr, consts, *jax.tree_util.tree_leaves((carry, x)))
        return jax.tree_util.tree_unflatten(out_tree, out)

    return step_scan(body, init, xs, length=length, **kwargs)


def recorded_scan(f, init, xs=None, length=None, **kwargs):
    """:func:`step_scan` for a time-stepping loop: recorded, never run while tracing.

    Every time-stepping scan entry (uniform, graded) calls this instead
    of ``jax.lax.scan``. Inside :func:`declaration_setup` a scan whose
    operands are all constants would otherwise be evaluated at trace time:
    JAX 0.6.2 raises ``Evaluation rule for 'empty' not implemented``,
    and 0.10.2 runs the solve uncompiled while it traces the caller's
    program. Its body would also be traced under eager constant folding.

    Inside the region the scan is traced with JAX's switch
    (:func:`compile_time_switch`) off, exactly as outside it, and every
    concrete operand reaches the loop through an ``optimization_barrier``
    (:func:`_scan_with_opaque_operands`), so the compiled loop is the one a
    plain call compiles. Without the switch the barrier also takes a tracer
    of the outer trace, which records it. Outside the region, and for a loop
    inside the body, this is :func:`step_scan`.
    """
    check_map_count()
    region = _REGION.get()
    switch = compile_time_switch()
    if region is None:
        if switch is not None and switch.value:
            with switch(False):
                return step_scan(f, init, xs, length=length, **kwargs)
        return step_scan(f, init, xs, length=length, **kwargs)
    token = _REGION.set(None)
    try:
        if switch is not None:
            with switch(False):
                return _scan_with_opaque_operands(
                    f, init, xs, length, kwargs, None)
        return _scan_with_opaque_operands(
            f, init, xs, length, kwargs, region.anchor)
    finally:
        _REGION.reset(token)
