"""Stage an admitted single-device request or supply its completed result."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

import jax

from . import graded_loop, uniform_loop
from .prepared import _STEP_HOOK


_STEPPERS = ((uniform_loop.run, "uniform"), (graded_loop.run_nonuniform, "graded"))


def _lane(stepper: Callable) -> str:
    from rfx.resumable.errors import UnsupportedLaneError

    for admitted, name in _STEPPERS:
        if stepper is admitted:
            return name
    raise UnsupportedLaneError(f"unsupported stepper {getattr(stepper, '__name__', type(stepper).__name__)}")


@contextmanager
def _intercept(hook: Callable) -> Iterator[None]:
    token = _STEP_HOOK.set(hook)
    try:
        yield
    finally:
        _STEP_HOOK.reset(token)


class _StagedRequest(BaseException):
    def __init__(self, request: object, lane: str, operands: tuple, options: dict):
        self.request = request
        self.lane = lane
        self.operands = operands
        self.options = options


def _dispatch(sim: Any, entry: str, kwargs: dict, hook: Callable) -> Any:
    with jax.ensure_compile_time_eval():
        reader = deepcopy(sim)
    with _intercept(hook):
        return getattr(reader, entry)(**kwargs)


def capture_request(sim: Any, entry: str, kwargs: dict) -> tuple[str, tuple, dict]:
    """Unwind ordinary dispatch with the operands before the loop consumes them."""
    from rfx.resumable.errors import UnsupportedLaneError

    request = object()

    def stage(stepper, args, options):
        raise _StagedRequest(request, _lane(stepper), args, options)

    try:
        _dispatch(sim, entry, kwargs, stage)
    except _StagedRequest as staged:
        if staged.request is not request:
            raise
        return staged.lane, staged.operands, staged.options
    raise UnsupportedLaneError("ordinary dispatch did not reach a single-device scan")


def package_request(sim: Any, entry: str, kwargs: dict, lane: str, result: Any) -> Any:
    """Run ordinary reporting with exactly one supplied low-level result."""
    from rfx.resumable.errors import UnsupportedLaneError

    used = False

    def supply(stepper, args, options):
        nonlocal used
        if used:
            raise UnsupportedLaneError("multi-drive reporting would replay a prepared solve")
        if _lane(stepper) != lane:
            raise UnsupportedLaneError("request changed its prepared lane")
        used = True
        return result

    packaged = _dispatch(sim, entry, kwargs, supply)
    if not used:
        raise UnsupportedLaneError("ordinary dispatch did not consume the prepared result")
    return packaged
