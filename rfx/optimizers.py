"""Private ask/tell optimisers for the inverse-design loops.

The MMA implementation follows Svanberg, MMA and GCMMA (2007), sections 3 and 5.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import warnings
from typing import Protocol, TypeVar

import jax.numpy as jnp
import numpy as np

from rfx.errors import AccuracyWarning


class MMASubproblemCapWarning(AccuracyWarning):
    """An MMA step comes from a subproblem that reached a solver cap."""


def _box_in_dtype(xmin, xmax, dtype):
    xmin, xmax = (np.asarray(b, dtype=np.float64) for b in (xmin, xmax))
    if np.any(xmin >= xmax):
        raise ValueError('Box requires strictly ordered bounds')
    lower, upper = xmin.astype(dtype), xmax.astype(dtype)
    lower = np.where(lower < xmin, np.nextafter(lower, np.asarray(np.inf, dtype=dtype)), lower)
    upper = np.where(upper > xmax, np.nextafter(upper, np.asarray(-np.inf, dtype=dtype)), upper)
    if np.any(lower > upper):
        raise ValueError('The rounded box is empty in the design dtype')
    return lower, upper


@dataclass(frozen=True)
class _Request:
    x: jnp.ndarray
    need_grad: bool
    iterate: bool


_State = TypeVar("_State")


class _Optimizer(Protocol[_State]):
    native_box: bool

    def init(self, x0: jnp.ndarray, bounds) -> _State: ...
    def ask(self, state: _State) -> _Request: ...
    def tell(self, state: _State, request: _Request, value, grad,
             cons_values, cons_grads) -> _State: ...
    def restart(self, state: _State) -> _State: ...


@dataclass(frozen=True)
class _AdamState:
    x: jnp.ndarray
    m: jnp.ndarray
    v: jnp.ndarray
    it: int


@dataclass(frozen=True)
class _Adam(_Optimizer[_AdamState]):
    lr: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    step_clamp: float | None = None
    native_box = False

    def init(self, x0: jnp.ndarray, bounds) -> _AdamState:
        return _AdamState(x0, jnp.zeros_like(x0), jnp.zeros_like(x0), 0)

    def ask(self, state: _AdamState) -> _Request:
        return _Request(state.x, need_grad=True, iterate=True)

    def tell(self, state: _AdamState, request: _Request, value, grad,
             cons_values, cons_grads) -> _AdamState:
        from rfx.optimize import _adam_update

        step, m, v = _adam_update(
            state.m, state.v, grad, state.it, self.lr,
            self.beta1, self.beta2, self.eps, self.step_clamp,
        )
        return _AdamState(request.x - step, m, v, state.it + 1)

    def restart(self, state: _AdamState) -> _AdamState:
        return state


@dataclass(frozen=True)
class _ProjectedAdamState(_AdamState):
    lower: jnp.ndarray
    upper: jnp.ndarray


@dataclass(frozen=True)
class _ProjectedAdam(_Optimizer[_ProjectedAdamState]):
    lr: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    native_box = True

    def init(self, x0: jnp.ndarray, bounds) -> _ProjectedAdamState:
        if bounds is None:
            raise ValueError("ProjectedAdam requires bounds")
        xmin, xmax = (np.broadcast_to(np.asarray(b, dtype=np.float64), x0.shape) for b in bounds)
        if not np.all(np.isfinite(xmin)) or not np.all(np.isfinite(xmax)):
            raise ValueError('ProjectedAdam requires finite bounds')
        lower, upper = (jnp.asarray(b, dtype=x0.dtype)
                        for b in _box_in_dtype(xmin, xmax, x0.dtype))
        x = jnp.clip(x0, lower, upper)
        return _ProjectedAdamState(x, jnp.zeros_like(x), jnp.zeros_like(x),
                                   0, lower, upper)

    def ask(self, state: _ProjectedAdamState) -> _Request:
        return _Request(state.x, need_grad=True, iterate=True)

    def tell(self, state: _ProjectedAdamState, request: _Request, value, grad,
             cons_values, cons_grads) -> _ProjectedAdamState:
        from rfx.optimize import _adam_update

        step, m, v = _adam_update(
            state.m, state.v, grad, state.it, self.lr,
            self.beta1, self.beta2, self.eps,
        )
        x = jnp.clip(request.x - step, state.lower, state.upper)
        return _ProjectedAdamState(x, m, v, state.it + 1, state.lower, state.upper)

    def restart(self, state: _ProjectedAdamState) -> _ProjectedAdamState:
        return state


@dataclass(frozen=True)
class _MMASubproblemResult:
    x: np.ndarray
    y: np.ndarray
    z: float
    lam: np.ndarray
    xi: np.ndarray
    eta: np.ndarray
    mu: np.ndarray
    zeta: float
    s: np.ndarray
    epsilon: float
    newton_steps: int
    caps_hit: int


def _mma_box_minimum(low, upp, alpha, beta, p, q, a0, x, gradient):
    """Minimize each reciprocal pair without a barrier on the move bounds.

    At the root, sqrt(p)/(upp - y) = sqrt(q)/(y - low). Solve for y - x
    using the gradient at x, a**2 - b**2, to retain small and zero slopes.
    """
    left, right = x - low, upp - x
    a, b = np.sqrt(p) / right, np.sqrt(q) / left
    step = -(gradient / (a + b)) / (a / left + b / right)
    point = np.clip(x + step, alpha, beta)
    slope = p / (upp - point)**2 - q / (point - low)**2
    return _MMASubproblemResult(
        x=point, y=np.empty(0), z=0., lam=np.empty(0),
        xi=np.where(point == alpha, np.maximum(slope, 0.), 0.),
        eta=np.where(point == beta, np.maximum(-slope, 0.), 0.),
        mu=np.empty(0), zeta=a0, s=np.empty(0), epsilon=0., newton_steps=0, caps_hit=0,
    )


def _mma_subproblem(low, upp, alpha, beta, p, q, r, a0, a, c, d,
                    *, max_halvings=50, max_newton=500, outer_iteration=None,
                    box_linearization=None, barrier_floor=1e-7):
    """Solve (5.1) in host float64; p/q/r include the objective row.

    Return primal variables and the dual/slack witness for (5.9). The constant
    r[0] does not affect the solution; b in section 5 is -r[1:].

    A step goes to 0.99 of the distance to the bounds even when the residual
    grows. After ten steps in a row that do not get below the smallest
    residual of this barrier level, the iteration returns to that point and
    halves the step until the residual falls.
    """
    low, upp, alpha, beta, p, q, r, a, c, d = (
        np.asarray(v, dtype=np.float64)
        for v in (low, upp, alpha, beta, p, q, r, a, c, d)
    )
    n, m = low.size, a.size
    if m == 0 and box_linearization is not None:
        return _mma_box_minimum(low, upp, alpha, beta, p[0], q[0], a0, *box_linearization)
    if not 0 < barrier_floor <= 1:
        raise ValueError("MMA barrier floor must be in (0, 1]")
    x = (alpha + beta) / 2
    w = (x, np.ones(m), np.ones(1), np.ones(m),
         np.maximum(1, 1 / (x - alpha)), np.maximum(1, 1 / (beta - x)),
         np.maximum(1, c / 2), np.ones(1), np.ones(m))

    def quantities(w):
        x, y, z, lam, xi, eta, mu, zeta, s = w
        invu, invl = 1 / (upp - x), 1 / (x - low)
        pl = p[0] + np.einsum('i,ij->j', lam, p[1:])
        ql = q[0] + np.einsum('i,ij->j', lam, q[1:])
        psi = pl * invu**2 - ql * invl**2
        g = np.einsum('ij,j->i', p[1:], invu) + np.einsum('ij,j->i', q[1:], invl)
        return invu, invl, pl, ql, psi, g

    def residual(w, eps, data=None):
        x, y, z, lam, xi, eta, mu, zeta, s = w
        if data is None:
            data = quantities(w)
        *_, psi, g = data
        res = np.concatenate((psi - xi + eta, c + d * y - lam - mu,
                               a0 - zeta - a @ lam,
                               g - a * z - y + s + r[1:],
                               xi * (x - alpha) - eps,
                               eta * (beta - x) - eps, mu * y - eps,
                               zeta * z - eps, lam * s - eps))
        return res, data

    def size(res):
        return np.einsum('i,i->', res, res)

    steps, caps, tries = 0, 0, 10
    eps = 1.0
    res, data = residual(w, eps)
    best, since = (w, res, data), 0
    while True:
        if np.max(np.abs(res)) < 0.9 * eps:
            if eps <= barrier_floor:
                break
            eps = max(barrier_floor, 0.1 * eps)
            res, data = residual(w, eps, data)
            best, since = (w, res, data), 0
            continue
        if steps >= max_newton:
            caps += 1
            warnings.warn(
                f'MMA subproblem reached max_newton at outer iteration {outer_iteration}; '
                'the step taken comes from an unconverged subproblem',
                MMASubproblemCapWarning, stacklevel=2,
            )
            break
        if since == tries:
            w, res, data = best
        x, y, z, lam, xi, eta, mu, zeta, s = w
        invu, invl, pl, ql, psi, g = data
        G = p[1:] * invu**2 - q[1:] * invl**2
        Dx = 2 * pl * (invu * invu * invu) + 2 * ql * (invl * invl * invl) + xi / (x - alpha) + eta / (beta - x)
        Dy = d + mu / y
        Dly = s / lam + 1 / Dy
        tx = psi - eps / (x - alpha) + eps / (beta - x)
        ty = c + d * y - lam - eps / y
        tz = a0 - a @ lam - eps / z
        tly = g - a * z - y + r[1:] + eps / lam + ty / Dy
        if n > m:
            matrix = np.empty((m + 1, m + 1))
            matrix[:m, :m] = np.diag(Dly) + np.einsum('ij,kj,j->ik', G, G, 1 / Dx)
            matrix[:m, m] = a
            matrix[m, :m] = a
            matrix[m, m] = -zeta[0] / z[0]
            rhs = np.concatenate((tly - np.einsum('ij,j->i', G, tx / Dx), tz))
            sol = np.linalg.solve(matrix, rhs)
            dl, dz = sol[:m], sol[m:]
            dx = -(tx + np.einsum('i,ij->j', dl, G)) / Dx
        else:
            matrix = np.empty((n + 1, n + 1))
            matrix[:n, :n] = np.diag(Dx) + np.einsum('ij,ik,i->jk', G, G, 1 / Dly)
            cross = -np.einsum('ij,i->j', G, a / Dly)
            matrix[:n, n] = cross
            matrix[n, :n] = cross
            matrix[n, n] = zeta[0] / z[0] + np.sum(a * a / Dly)
            rhs = np.concatenate((-tx - np.einsum('ij,i->j', G, tly / Dly),
                                  -tz + np.sum(a * tly / Dly)))
            sol = np.linalg.solve(matrix, rhs)
            dx, dz = sol[:n], sol[n:]
            dl = (np.einsum('ij,j->i', G, dx) - a * dz + tly) / Dly
        dy = (dl - ty) / Dy
        dw = (dx, dy, dz, dl,
              -xi * dx / (x - alpha) - xi + eps / (x - alpha),
              eta * dx / (beta - x) - eta + eps / (beta - x),
              -mu * dy / y - mu + eps / y,
              -zeta * dz / z - zeta + eps / z,
              -s * dl / lam - s + eps / lam)
        rate = max(0.0, float(np.max(-dx / (x - alpha))),
                   float(np.max(dx / (beta - x))))
        for v, dv in zip(w[1:], dw[1:]):
            rate = max(rate, float(np.max(-dv / v, initial=0)))
        t = min(1.0, 0.99 / rate) if rate > 0 else 1.0
        smallest = size(best[1])
        accepted = False
        for halvings in range(max_halvings + 1):
            trial = tuple(v + t * dv for v, dv in zip(w, dw))
            trial_res, trial_data = residual(trial, eps)
            trial_size = size(trial_res)
            accepted = trial_size < smallest
            if accepted or (since < tries and np.isfinite(trial_size)):
                w, res, data = trial, trial_res, trial_data
                since = 0 if accepted else since + 1
                if accepted:
                    best = trial, trial_res, trial_data
                accepted = True
                break
            if halvings < max_halvings:
                t *= 0.5
        steps += 1
        if not accepted:
            caps += 1
            warnings.warn(
                f'MMA subproblem reached max_halvings at outer iteration {outer_iteration}; '
                'the step taken comes from an unconverged subproblem',
                MMASubproblemCapWarning, stacklevel=2,
            )
            break
    x, y, z, lam, xi, eta, mu, zeta, s = w
    return _MMASubproblemResult(x, y, float(z[0]), lam, xi, eta, mu,
                               float(zeta[0]), s, eps, steps, caps)


@dataclass(frozen=True)
class _MMAState:
    x: jnp.ndarray
    xmin: np.ndarray
    xmax: np.ndarray
    xold1: np.ndarray | None
    xold2: np.ndarray | None
    low: np.ndarray
    upp: np.ndarray
    k: int
    y: np.ndarray
    z: float
    newton_steps_last: int
    caps_hit: int


@dataclass(frozen=True)
class _MMA(_Optimizer[_MMAState]):
    m: int
    a0: float = 1.0
    a: object = None
    c: object = 1000.0
    d: object = 1.0
    move: float = 0.5
    albefa: float = 0.1
    asyinit: float = 0.5
    asydecr: float = 0.7
    asyincr: float = 1.2
    raa0: float = 1e-5
    max_halvings: int = 50
    max_newton: int = 500
    barrier_floor: float = 1e-7
    native_box = True

    def __post_init__(self: _MMA | _GCMMA):
        if self.m < 0 or int(self.m) != self.m:
            raise ValueError('MMA m must be a nonnegative integer')
        for name in ('a', 'c', 'd'):
            value = getattr(self, name)
            arr = np.broadcast_to(np.asarray(0 if value is None else value, dtype=np.float64), (self.m,)).copy()
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        a, c, d = (np.asarray(v) for v in (self.a, self.c, self.d))
        if (not np.isfinite(self.a0) or self.a0 <= 0
                or any(np.any(~np.isfinite(v)) or np.any(v < 0) for v in (a, c, d))
                or np.any(c + d <= 0) or np.any((a > 0) & (a * c <= self.a0))):
            raise ValueError('MMA coefficients must satisfy Svanberg (1.1)')
        if (not 0 < self.albefa < 1 or self.move <= 0 or self.asyinit <= 0
                or self.asydecr <= 0 or self.asyincr <= 0 or self.raa0 <= 0
                or self.max_halvings < 0 or self.max_newton < 1):
            raise ValueError('Invalid MMA move, asymptote, regularization or cap parameter')

    @staticmethod
    def _design_point(x, dtype, shape, xmin, xmax):
        rounded = np.asarray(x, dtype=dtype)
        lower, upper = _box_in_dtype(xmin, xmax, dtype)
        rounded = np.clip(rounded, lower, upper)
        return jnp.asarray(rounded.reshape(shape), dtype=dtype)

    def init(self: _MMA | _GCMMA, x0: jnp.ndarray, bounds) -> _MMAState:
        if bounds is None:
            raise ValueError('MMA is a box method: bounds are required')
        x = np.asarray(x0, dtype=np.float64).ravel()
        xmin, xmax = (np.broadcast_to(np.asarray(b, dtype=np.float64), x0.shape).ravel().copy() for b in bounds)
        if (x.size == 0 or not np.all(np.isfinite(x))
                or not np.all(np.isfinite(xmin)) or not np.all(np.isfinite(xmax))
                or np.any(xmin >= xmax)):
            raise ValueError('MMA requires finite points and finite, strictly ordered bounds')
        point = self._design_point(np.clip(x, xmin, xmax), x0.dtype, x0.shape, xmin, xmax)
        x = np.asarray(point, dtype=np.float64).ravel()
        return _MMAState(point, xmin, xmax, None, None,
                         x - self.asyinit * (xmax - xmin), x + self.asyinit * (xmax - xmin),
                         0, np.zeros(self.m), 0.0, 0, 0)

    def ask(self, state: _MMAState) -> _Request:
        return _Request(state.x, need_grad=True, iterate=True)

    def tell(self, state: _MMAState, request: _Request, value, grad,
             cons_values, cons_grads) -> _MMAState:
        x = np.asarray(request.x, dtype=np.float64).ravel()
        gradient = np.asarray(grad, dtype=np.float64)
        f0 = np.asarray(value, dtype=np.float64)
        if gradient.shape != request.x.shape or f0.shape != ():
            raise ValueError('MMA needs a scalar objective and a gradient shaped like x')
        if self.m == 0 and cons_values is None and cons_grads is None:
            cons_values, cons_grads = np.empty(0), np.empty((0, *request.x.shape))
        f = np.asarray(cons_values, dtype=np.float64)
        df = np.asarray(cons_grads, dtype=np.float64)
        if f.shape != (self.m,) or df.shape != (self.m, *request.x.shape):
            raise ValueError('MMA constraint values/gradients must have shapes (m,) and (m, *x.shape)')
        width = state.xmax - state.xmin
        k = state.k + 1
        if k <= 2:
            low, upp = x - self.asyinit * width, x + self.asyinit * width
        else:
            assert state.xold1 is not None and state.xold2 is not None
            trend = (x - state.xold1) * (state.xold1 - state.xold2)
            factor = np.where(trend < 0, self.asydecr, np.where(trend > 0, self.asyincr, 1))
            low = np.clip(x - factor * (state.xold1 - state.low), x - 10 * width, x - 0.01 * width)
            upp = np.clip(x + factor * (state.upp - state.xold1), x + 0.01 * width, x + 10 * width)
        alpha = np.maximum.reduce((state.xmin, low + self.albefa * (x - low), x - self.move * width))
        beta = np.minimum.reduce((state.xmax, upp - self.albefa * (upp - x), x + self.move * width))
        derivatives = np.concatenate((gradient.reshape(1, -1), df.reshape(self.m, x.size)))
        positive, negative = np.maximum(derivatives, 0), np.maximum(-derivatives, 0)
        p = (upp - x)**2 * (1.001 * positive + 0.001 * negative + self.raa0 / width)
        q = (x - low)**2 * (0.001 * positive + 1.001 * negative + self.raa0 / width)
        r = np.concatenate((f0.reshape(1), f)) - np.sum(p / (upp - x) + q / (x - low), axis=1)
        result = _mma_subproblem(low, upp, alpha, beta, p, q, r,
                                 self.a0, self.a, self.c, self.d,
                                 max_halvings=self.max_halvings, max_newton=self.max_newton,
                                 outer_iteration=k, barrier_floor=self.barrier_floor,
                                 box_linearization=(x, derivatives[0]) if self.m == 0 else None)
        point = self._design_point(result.x, request.x.dtype, request.x.shape, state.xmin, state.xmax)
        return _MMAState(point, state.xmin, state.xmax, x.copy(), state.xold1,
                         low, upp, k, result.y, result.z, result.newton_steps,
                         state.caps_hit + result.caps_hit)

    def restart(self, state: _MMAState) -> _MMAState:
        return replace(state, k=0, xold1=None, xold2=None)


class GCMMAInnerCapWarning(AccuracyWarning):
    """A GCMMA trial was accepted at the inner cap without conservativeness."""


def _gcmma_tolerance(values, e, dtype, multiple=10):
    """A multiple of the larger measured row error or value-dtype ULP."""
    values = np.asarray(values, dtype=dtype)
    return multiple * np.maximum(np.asarray(e, dtype=np.float64),
                           np.spacing(np.abs(values)).astype(np.float64))


@dataclass(frozen=True)
class _GCMMAOuter:
    k: int
    x: np.ndarray
    gradient: np.ndarray
    values: np.ndarray
    low: np.ndarray
    upp: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    rho: np.ndarray
    tol: np.ndarray
    accepted_x: np.ndarray
    approximation: np.ndarray
    accepted_values: np.ndarray
    inner_count: int
    stalls: int
    caps: int


@dataclass(frozen=True)
class _GCMMAState(_MMAState):
    """``x`` is the accepted design and ``trial`` is a separate pending request."""

    trial: jnp.ndarray | None = None
    alpha: np.ndarray | None = None
    beta: np.ndarray | None = None
    gradient: np.ndarray | None = None
    values: np.ndarray | None = None
    rho: np.ndarray | None = None
    tol: np.ndarray | None = None
    p: np.ndarray | None = None
    q: np.ndarray | None = None
    r: np.ndarray | None = None
    inner_count: int = 0
    stalls: int = 0
    inner_caps: int = 0
    records: tuple[_GCMMAOuter, ...] = ()


@dataclass(frozen=True)
class _GCMMA(_Optimizer[_GCMMAState]):
    m: int
    a0: float = 1.0
    a: object = None
    c: object = 1000.0
    d: object = 1.0
    move: float = 0.5
    albefa: float = 0.1
    asyinit: float = 0.5
    asydecr: float = 0.7
    asyincr: float = 1.2
    raa0: float = 1e-5
    max_halvings: int = 50
    max_newton: int = 500
    tol: object = None
    e: object = None
    _ulp_multiple: int = 10
    _inner_cap: int = 20
    native_box = True

    def __post_init__(self):
        _MMA.__post_init__(self)
        if self._inner_cap < 1 or int(self._inner_cap) != self._inner_cap:
            raise ValueError('GCMMA inner cap must be a positive integer')
        if self.tol is None and self.e is None:
            raise ValueError('GCMMA requires tol or measured row errors e')
        for name in ('tol', 'e'):
            value = getattr(self, name)
            if value is not None:
                arr = np.broadcast_to(np.asarray(value, dtype=np.float64), (self.m + 1,)).copy()
                if np.any(~np.isfinite(arr)) or (name == 'e' and np.any(arr < 0)):
                    raise ValueError('GCMMA tolerances must be finite and measured errors nonnegative')
                arr.setflags(write=False)
                object.__setattr__(self, name, arr)

    _design_point = staticmethod(_MMA._design_point)

    def init(self, x0, bounds):
        return _GCMMAState(**vars(_MMA.init(self, x0, bounds)))

    def ask(self, state):
        if state.trial is not None:
            return _Request(state.trial, need_grad=False, iterate=False)
        return _Request(state.x, need_grad=True, iterate=True)

    @staticmethod
    def _distance(state, point):
        x = np.asarray(state.x, dtype=np.float64).ravel()
        return np.sum((state.upp - state.low) * (point - x)**2 /
                      ((state.upp - point) * (point - state.low) * (state.xmax - state.xmin)))

    @staticmethod
    def _update_rho(rho, delta):
        return np.where(delta > 0, np.minimum(1.1 * (rho + delta), 10 * rho), rho)

    def _approximation(self, state, point):
        """Evaluate the box model as a change from f(x) to retain tiny costs."""
        if self.m:
            return state.r + np.sum(state.p / (state.upp - point) + state.q / (point - state.low), axis=1)
        x = np.asarray(state.x, dtype=np.float64).ravel()
        step = point - x
        curvature = (state.p[0] / (state.upp - x)**2 / (state.upp - point)
                     + state.q[0] / (x - state.low)**2 / (point - state.low))
        return state.values + np.sum(step * (state.gradient[0] + step * curvature))

    def _accept(self, state, point, approximation, values, *, stall=False, cap=False):
        record = _GCMMAOuter(
            state.k, np.asarray(state.x, dtype=np.float64).ravel().copy(),
            state.gradient, state.values, state.low, state.upp, state.alpha,
            state.beta, state.rho, state.tol,
            np.asarray(point, dtype=np.float64).ravel().copy(), approximation,
            values, state.inner_count, int(stall), int(cap),
        )
        return replace(state, x=point, trial=None, stalls=state.stalls + int(stall),
                       inner_caps=state.inner_caps + int(cap), records=(*state.records, record))

    def _solve(self, state):
        x = np.asarray(state.x, dtype=np.float64).ravel()
        width = state.xmax - state.xmin
        positive, negative = np.maximum(state.gradient, 0), np.maximum(-state.gradient, 0)
        p = (state.upp - x)**2 * (1.001 * positive + 0.001 * negative + state.rho[:, None] / width)
        q = (x - state.low)**2 * (0.001 * positive + 1.001 * negative + state.rho[:, None] / width)
        r = state.values - np.sum(p / (state.upp - x) + q / (x - state.low), axis=1)
        result = _mma_subproblem(state.low, state.upp, state.alpha, state.beta, p, q, r,
                                 self.a0, self.a, self.c, self.d,
                                 max_halvings=self.max_halvings, max_newton=self.max_newton,
                                 outer_iteration=state.k,
                                 box_linearization=(x, state.gradient[0]) if self.m == 0 else None)
        point = self._design_point(result.x, state.x.dtype, state.x.shape, state.xmin, state.xmax)
        state = replace(state, p=p, q=q, r=r, y=result.y, z=result.z,
                        newton_steps_last=result.newton_steps, caps_hit=state.caps_hit + result.caps_hit)
        if np.array_equal(point, state.x):
            return self._accept(state, point, state.values.copy(), state.values.copy(), stall=True)
        return replace(state, trial=point)

    def tell(self, state, request, value, grad, cons_values, cons_grads):
        if not request.iterate:
            point = np.asarray(request.x, dtype=np.float64).ravel()
            values = np.concatenate((np.asarray(value, dtype=np.float64).reshape(1),
                                     np.empty(0) if cons_values is None else np.asarray(cons_values, dtype=np.float64)))
            approximation = self._approximation(state, point)
            state = replace(state, inner_count=state.inner_count + 1)
            zero = (state.values == 0) & np.all(state.gradient == 0, axis=1) & (values <= 0)
            if np.all(zero | (approximation + state.tol >= values)):
                return self._accept(state, request.x, approximation, values)
            if state.inner_count >= self._inner_cap:
                warnings.warn(
                    f'GCMMA reached inner cap at outer iteration {state.k}; '
                    'the accepted trial is not conservative',
                    GCMMAInnerCapWarning, stacklevel=2,
                )
                return self._accept(state, request.x, approximation, values, cap=True)
            delta = (values - approximation) / self._distance(state, point)
            rho = self._update_rho(state.rho, np.where(zero, 0, delta))
            return self._solve(replace(state, rho=rho))

        x = np.asarray(request.x, dtype=np.float64).ravel()
        gradient = np.asarray(grad, dtype=np.float64)
        f0 = np.asarray(value, dtype=np.float64)
        if gradient.shape != request.x.shape or f0.shape != ():
            raise ValueError('GCMMA needs a scalar objective and a gradient shaped like x')
        if self.m == 0 and cons_values is None and cons_grads is None:
            cons_values, cons_grads = np.empty(0), np.empty((0, *request.x.shape))
        f = np.asarray(cons_values, dtype=np.float64)
        df = np.asarray(cons_grads, dtype=np.float64)
        if f.shape != (self.m,) or df.shape != (self.m, *request.x.shape):
            raise ValueError('GCMMA constraint values/gradients must have shapes (m,) and (m, *x.shape)')
        width = state.xmax - state.xmin
        k = state.k + 1
        if k <= 2:
            low, upp = x - self.asyinit * width, x + self.asyinit * width
        else:
            assert state.xold1 is not None and state.xold2 is not None
            trend = (x - state.xold1) * (state.xold1 - state.xold2)
            factor = np.where(trend < 0, self.asydecr, np.where(trend > 0, self.asyincr, 1))
            low = np.clip(x - factor * (state.xold1 - state.low), x - 10 * width, x - 0.01 * width)
            upp = np.clip(x + factor * (state.upp - state.xold1), x + 0.01 * width, x + 10 * width)
        alpha = np.maximum.reduce((state.xmin, low + self.albefa * (x - low), x - self.move * width))
        beta = np.minimum.reduce((state.xmax, upp - self.albefa * (upp - x), x + self.move * width))
        derivatives = np.concatenate((gradient.reshape(1, -1), df.reshape(self.m, x.size)))
        rho = (np.maximum(1e-6, 0.1 / x.size * np.sum(np.abs(derivatives) * width, axis=1))
               if state.rho is None else np.maximum(0.1 * state.rho, 1e-6))
        values = np.concatenate((f0.reshape(1), f))
        tol = self.tol if self.tol is not None else _gcmma_tolerance(values, self.e, np.asarray(value).dtype, self._ulp_multiple)
        return self._solve(replace(state, x=request.x, xold1=x.copy(), xold2=state.xold1,
                                   low=low, upp=upp, alpha=alpha, beta=beta, k=k,
                                   gradient=derivatives, values=values, rho=rho, tol=tol,
                                   inner_count=0, trial=None))

    def restart(self, state):
        return replace(state, k=0, xold1=None, xold2=None, rho=None, trial=None)
