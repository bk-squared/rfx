"""How a change of the material over a waveguide port moves the port's waves, to first order and cell by cell.

On the mesh the mode of a guide is a line: every E plane is a shunt admittance Y, every step between two E planes a
series impedance z. A small change of the material in one cell adds a little to both, weighted with the mode's own
field in that cell. The waves at the reported plane, the lead they are referred to and the wave the source launches
follow from these additions, so each cell carries its own slope whatever else a design changes. The values themselves
never move: a port is solved for the fill its geometry declares.
"""

from functools import lru_cache
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import EPS_0, MU_0
from rfx.errors import RfxUnsupported

_SECOND = ("waveguide_port_medium_second_derivative: a second derivative by material that lies over a waveguide port "
           "is unsupported. For a design between the ports use jax.hessian or jvp of grad with a design array that "
           "leaves the port sections unchanged")


def _refuse_change(tangent):
    """Zeros for a direction that leaves the sections alone, an error for any other; the same in reverse."""
    from rfx._traced_check import host_flag, require_host_callbacks

    def judge(value):
        if np.any(np.asarray(value) != 0):
            raise RfxUnsupported(_SECOND)
        return np.int32(0)

    def checked(_, direction):
        flag = host_flag(judge, jnp.any(direction != 0))
        return jnp.broadcast_to(flag.astype(direction.dtype), direction.shape)

    require_host_callbacks("waveguide port", "second derivative by the section medium")
    return jax.lax.custom_linear_solve(lambda x: x, tangent, solve=checked, transpose_solve=checked)


@jax.custom_jvp
def _once(values):
    return jnp.ones_like(values)


@_once.defjvp
def _once_jvp(primals, tangents):
    return _once(primals[0]), _refuse_change(tangents[0])


@jax.custom_jvp
def change_of(values):
    """Zero in value; in slope the change of ``values``, which can be followed once."""
    return jnp.zeros_like(values)


@change_of.defjvp
def _change_jvp(primals, tangents):
    return change_of(primals[0]), tangents[0] * _once(primals[0])


class SectionChange(NamedTuple):
    """Mode-weighted changes per cell along the guide from cell ``start`` on.

    Rows: relative permittivity and conductivity (S/m) seen by the transverse E, relative permeability seen by the
    transverse H, and the same seen by the field along the guide: permeability for a TE mode, permittivity and
    conductivity for a TM mode. ``drive`` is the change of the source's H table that sends no wave behind the port.
    """
    start: int
    rows: Any
    drive: Any = None


def _spread(weight, axis, widths):
    """The share of an edge's weight that each of the two cells beside it along ``axis`` holds."""
    weight, widths = np.moveaxis(weight, axis, 0), np.asarray(widths, float).reshape(-1, 1)
    before = np.concatenate((widths[:1], widths[:-1]))
    lower = weight * before / (before + widths)
    lower[0] = 0.
    out = weight - lower
    out[:-1] += lower[1:]
    return np.moveaxis(out, 0, axis)


def mode_weights(cfg, conformal_weights=None):
    """Shares of the mode's transverse and longitudinal field energy per cell of the aperture, each of sum 1.

    Of a cell or an edge that a conformal wall cuts, only the free part holds energy.
    """
    from rfx.model.waveguide_modes import component_areas, free_shares
    e_u, e_v, area_u, area_v, du, dv = (np.asarray(x, np.float64) for x in (
        cfg.ey_profile, cfg.ez_profile, *component_areas(cfg), cfg.u_widths, cfg.v_widths))
    share_u, share_v, open_u, open_v = free_shares(cfg, conformal_weights)
    transverse = _spread(e_u ** 2 * share_u * area_u, 1, dv) + _spread(e_v ** 2 * share_v * area_v, 0, du)
    if cfg.mode_type == "TE":
        du, dv = du * open_u, dv * open_v
        curl = (np.diff(e_v, axis=0, append=0.) / du[:, None] - np.diff(e_u, axis=1, append=0.) / dv[None])
        along = curl ** 2 * du[:, None] * dv[None]
    else:
        dual_u, dual_v = (np.concatenate(([w[0]], (w[1:] + w[:-1]) / 2)) for w in (du, dv))
        div = (np.diff(e_u, axis=0, prepend=0.) / dual_u[:, None] + np.diff(e_v, axis=1, prepend=0.) / dual_v[None])
        div[0], div[:, 0] = 0., 0.
        along = _spread(_spread(div ** 2 * dual_u[:, None] * dual_v[None], 0, du), 1, dv)
    return tuple(w / np.sum(w) if np.sum(w) > 0 else w for w in (transverse, along))


def follow_section(cfg, bounds, materials, conformal_weights=None):
    """Attach the changes of the traced cells that the section check holds to the declared fill.

    A concrete run may change any other cell, and its waves are then split for the declared fill. The slope does the
    same there: such a cell counts as lead where the waves are read.
    """
    from rfx.measurement.waveguide_power import driven_waveguide_indices
    axis = "xyz".index(cfg.normal_axis)
    bounds = list(bounds)
    lo, hi = bounds[axis]
    held = set(range(lo, hi))
    if cfg.splits_probe_wave and driven_waveguide_indices([cfg], amplitude_field="src_amp"):
        held.add(cfg.probe_x)
        bounds[axis] = min(held), max(held) + 1
    free = [i for i in range(*bounds[axis]) if i not in held]
    cells = [slice(lo, hi) for lo, hi in bounds]
    count = bounds[axis][1] - bounds[axis][0]
    transverse, along = mode_weights(cfg, conformal_weights)

    def rows(name, scale, *weights):
        array = getattr(materials, name)
        if not is_tracer(array):
            return [0.] * len(weights)
        if array.ndim == 3:
            array = array[tuple(slice(None) if size == 1 else cut for cut, size in zip(cells, array.shape))]
        moved = change_of(array) / scale
        if array.ndim != 3:
            return [jnp.broadcast_to(moved, (count,))] * len(weights)
        moved = jnp.moveaxis(jnp.broadcast_to(moved, [hi - lo for lo, hi in bounds]), axis, 0)
        return [jnp.sum(moved * jnp.asarray(w, moved.dtype), axis=(1, 2)) for w in weights]

    te = cfg.mode_type == "TE"
    eps = rows("eps_r", cfg.medium.eps_r, transverse, *([] if te else [along]))
    sigma = rows("sigma", 1., transverse, *([] if te else [along]))
    mu = rows("mu_r", cfg.medium.mu_r, transverse, *([along] if te else []))
    values = [eps[0], sigma[0], mu[0], *([mu[1], 0.] if te else [eps[1], sigma[1]])]
    if not any(map(is_tracer, values)):
        return cfg
    values = jnp.stack([jnp.broadcast_to(v, (count,)) for v in values])
    start = bounds[axis][0]
    if free:
        values = values.at[:, np.array(free) - start].set(values[:, [_lead(cfg) - start]])
    return cfg._replace(section_change=SectionChange(start, values, _drive_change(cfg, values[:, _lead(cfg) - start])))


def _lead(cfg):
    """The cell behind the source: the lead a port's waves are referred to."""
    return cfg.x_index - 1 if cfg.direction.startswith("+") else cfg.x_index


def _drive_change(cfg, lead):
    """The change of the H table that keeps the source one-way in the changed lead."""
    from rfx.model.waveguide_modes import propagation_pitch
    table, (t0, tau) = cfg.h_inc_table, cfg.table_pulse or (cfg.src_t0, cfg.src_tau)
    if table.size <= 1 or any(map(is_tracer, (table, cfg.dt, cfg.f_cutoff, t0, tau))):
        return None
    with jax.ensure_compile_time_eval():
        slopes = _table_slopes(
            tol=cfg.incident_table_tol, count=table.size, f_c=float(cfg.f_cutoff), medium=cfg.medium, dt=float(cfg.dt),
            dx=float(propagation_pitch(cfg)), t0=float(t0), tau=float(tau),
            f0=float(cfg.src_fcen), mode_type=cfg.mode_type, mesh=cfg.mode_profile == "discrete")
    return lead @ jnp.asarray(slopes, lead.dtype)


def _table_current(w, average, kc2, medium, dx, te, mesh, xp=np):
    """The source table's H over its E, and what a unit of each of the five changes of the lead adds to it.

    ``mesh`` says whose dispersion the table was built with: the mesh's, or for an analytic profile the continuum's.
    ``average`` is the factor of the loss current, which a time step takes as the mean of two fields.
    """
    eps, mu = EPS_0 * medium.eps_r, MU_0 * medium.mu_r
    loss = average / (1j * w * eps)
    b = xp.sqrt(eps * mu * w ** 2 - kc2 + 0j)
    phase = dx * xp.where(b.imag > 0, -b, b)
    if mesh:
        phase = 2 * xp.arcsin(phase / 2)
    electric, magnetic, along = 1j * w * eps * dx, 1j * w * mu * dx, kc2 * dx / (1j * w)
    none = xp.zeros_like(w)
    along = along / (mu if te else eps)
    shunt, series = (electric + along, magnetic) if te else (electric, magnetic + along)
    changes = ((electric, none), (electric * loss, none), (none, magnetic),
               *(((-along, none), (none, none)) if te else ((none, -along), (none, -along * loss))))
    travelling = 1j * (xp.sin(phase) if mesh else phase * xp.exp(.5j * phase)) / series
    slopes = []
    for d_shunt, d_series in changes:
        d_phase = -(series * d_shunt + shunt * d_series) / (2 * (xp.sin(phase) if mesh else phase))
        if mesh:
            slopes.append(d_shunt / 2 - travelling * (d_series / series - d_phase / xp.tan(phase)))
        else:
            slopes.append(travelling * (d_phase / phase + .5j * d_phase - d_series / series))
    return (shunt / 2 + travelling if mesh else travelling), slopes


@lru_cache(maxsize=16)
def _table_slopes(*, tol, count, f_c, medium, dt, dx, t0, tau, f0, mode_type, mesh):
    """The H table's change per unit of each of the five changes of the lead, over ``count`` steps.

    The admittance's slope is singular at cutoff, so its response to a source that reaches cutoff dies out too slowly
    for a periodic transform. It is transformed along the line omega - j decay, where nothing is singular, and the
    decay is undone in time. What wraps around is exp(-24) of the response.
    """
    from rfx.model.waveguide_modes import _corrected_pulse, port_light_speed
    if tol is None:
        tt = np.arange(int(2 * t0 / dt) + 2) * dt - t0
        pulse = np.where(np.abs(tt) > t0, 0., np.cos(2 * np.pi * f0 * tt) * np.exp(-(tt / tau) ** 2))
    else:
        pulse = _corrected_pulse(dt, t0, tau, f0, tol=tol)[0]
    length = 1 << int(2 * max(count, len(pulse)) - 1).bit_length()
    time, decay = np.arange(length) * dt, 24. / (length * dt)
    spectrum = np.fft.rfft(pulse * np.exp(-decay * time[:len(pulse)]), n=length)
    omega = 2 * np.pi * np.fft.rfftfreq(length, dt) - 1j * decay
    w = 2 / dt * np.sin(omega * dt / 2) if mesh else omega
    average = np.cos(omega * dt / 2) if mesh else 1.
    kc2 = (2 * np.pi * f_c / port_light_speed(medium)) ** 2
    changes = _table_current(w, average, kc2, medium, dx, mode_type == "TE", mesh)[1]
    advanced = spectrum * np.exp(.5j * omega * dt)
    slopes = [np.fft.irfft(advanced * change, length)[:count] * np.exp(decay * time[:count]) for change in changes]
    return np.stack(slopes)


def declared_drive(cfg):
    """The port as its geometry declares it, without the change of a traced material."""
    return cfg if getattr(cfg, "section_change", None) is None else cfg._replace(section_change=None)


class _Line:
    """The mode's line on the mesh, from the port's plane inward, and what a change of its cells does to it."""

    def __init__(self, cfg):
        from rfx.model.waveguide_modes import port_light_speed
        from rfx.measurement.waveguide_power import power_wave_defined
        xp = jnp if any(map(is_tracer, (cfg.freqs, cfg.f_cutoff, cfg.dt))) else np
        self.cfg, self.xp, self.te = cfg, xp, cfg.mode_type == "TE"
        self.inward = 1 if cfg.direction.startswith("+") else -1
        self.change = cfg.section_change
        omega = 2 * np.pi * xp.asarray(cfg.freqs, float)
        self.w = 2 / cfg.dt * xp.sin(omega * cfg.dt / 2)
        self.loss = xp.cos(omega * cfg.dt / 2) / (1j * self.w * EPS_0 * cfg.medium.eps_r)
        self.kc2 = (2 * np.pi * cfg.f_cutoff / port_light_speed(cfg.medium)) ** 2
        if xp is jnp:
            self.travels = power_wave_defined(cfg)
        else:
            with jax.ensure_compile_time_eval():
                self.travels = np.asarray(power_wave_defined(cfg))
        self.lead = self.change.rows[:, cfg.x_index - (self.inward > 0) - self.change.start]

    def length(self, cell):
        from rfx.model.waveguide_planes import h_offsets
        return 2 * h_offsets(self.cfg, cell)[1]

    def values(self, cell):
        """The five changes in one cell."""
        at = cell - self.change.start
        return self.change.rows[:, at] if 0 <= at < self.change.rows.shape[1] else self.lead

    def device(self, cell):
        """What one cell holds beside the change of the lead: nothing behind the source, all of it further in."""
        behind = cell < self.cfg.x_index if self.inward > 0 else cell >= self.cfg.x_index
        return jnp.zeros_like(self.lead) if behind else self.values(cell) - self.lead

    def cell(self, cell, values):
        """Impedance, phase, and the additions to the shunt and series elements of one cell."""
        xp, dx, medium = self.xp, self.length(cell), self.cfg.medium
        electric, magnetic = 1j * self.w * EPS_0 * medium.eps_r * dx, 1j * self.w * MU_0 * medium.mu_r * dx
        along = self.kc2 * dx / (1j * self.w)
        shunt, series = electric, magnetic
        if self.te:
            along = along / (MU_0 * medium.mu_r)
            shunt = shunt + along
        else:
            along = along / (EPS_0 * medium.eps_r)
            series = series + along
        cosine = xp.where(self.travels, (1 + series * shunt / 2).real, 0.)
        phase = xp.arccos(xp.clip(cosine, -1., 1.))
        impedance = xp.where(self.travels, (series / (1j * xp.sin(phase))).real, 1.)

        def times(coefficient, value):
            return jnp.asarray(xp.where(self.travels, coefficient, 0.)) * value

        eps, sigma, mu, inner, inner_sigma = values
        d_shunt = times(electric, eps) + times(electric * self.loss, sigma)
        d_series = times(magnetic, mu)
        if self.te:
            d_shunt = d_shunt - times(along, inner)
        else:
            d_series = d_series - times(along, inner) - times(along * self.loss, inner_sigma)
        return impedance, phase, d_shunt, d_series, series, shunt

    def lead_mode(self, cell):
        """Change of the lead's phase per cell and, relative, of its impedance, on cells as long as ``cell``."""
        _, phase, d_shunt, d_series, series, shunt = self.cell(cell, self.lead)
        sine, cosine = self.xp.sin(phase), self.xp.cos(phase)
        d_phase = -(series * d_shunt + shunt * d_series) / (2 * sine)
        return d_phase, d_series / series - cosine / sine * d_phase

    def steps(self, plane, shift):
        """The cells between E node ``plane`` and the plane ``shift`` metres inward, with the part of each covered."""
        out: list = []
        left, node = abs(shift), plane
        side = self.inward if shift > 0 else -self.inward
        while left > 0 and 0 <= node - (side < 0) and len(out) < 100000:
            cell = node if side > 0 else node - 1
            dx = self.length(cell)
            if left < 1e-6 * dx:
                break
            out.append((cell, min(1., left / dx)))
            left -= dx
            node += side
        return out

    def beside(self, plane):
        """The cells inward and outward of E node ``plane``, each with the weight of its H sample."""
        from rfx.model.waveguide_planes import h_weights
        below, above = h_weights(self.cfg, plane)
        return ((plane, above), (plane - 1, below)) if self.inward > 0 else ((plane - 1, below), (plane, above))

    def reading(self, plane):
        """The impedance the waves at E node ``plane`` are split with, and its relative change with the lead."""
        total = change = 0.
        for cell, weight in self.beside(plane):
            impedance, *_ = self.cell(cell, self.lead)
            total = total + weight / impedance
            change = change + jnp.asarray(weight / impedance) * self.lead_mode(cell)[1]
        return 1 / total, change / total

    def moved(self, plane, shift):
        """The change of (a, b) at the reported plane as a matrix on (a, b) there: aa, ab, ba, bb.

        The lead's part is the derivative of the reading itself by the fill. Every cell from the source to ``plane``
        adds what it holds beside that, so the reported wave is the one at the source, moved along the lead.
        """
        impedance, change = self.reading(plane)
        shunts = [weight * self.cell(cell, self.device(cell))[2] for cell, weight in self.beside(plane)]
        step = impedance / 4 * (shunts[0] - shunts[1])
        aa, ab, ba, bb = step, step - change / 2, -step - change / 2, -step
        at = 0.
        for cell in (range(plane - 1, self.cfg.x_index - 1, -1) if self.inward > 0 else range(plane, self.cfg.x_index)):
            impedance, phase, d_shunt, d_series, *_ = self.cell(cell, self.device(cell))
            q1 = impedance * d_shunt / 4
            q2 = d_series / (2 * impedance * self.xp.cos(phase / 2) ** 2)
            at = at - phase
            turn, back = self.xp.exp(2j * phase), self.xp.exp(2j * at)
            aa = aa + 2 * q1 + q2
            bb = bb - 2 * q1 - q2
            ab = ab - back * (q2 * self.xp.exp(1j * phase) - q1 * (1 + turn))
            ba = ba + (q2 * self.xp.exp(-1j * phase) - q1 * (1 + 1 / turn)) / back
        at, sign = 0., 1 if shift > 0 else -1
        for cell, part in self.steps(plane, shift):
            d_phase = 1j * sign * part * self.lead_mode(cell)[0]
            aa, bb = aa - d_phase, bb + d_phase
            at = at + sign * part * self.cell(cell, self.lead)[1]
        end = self.xp.exp(-2j * at)
        return aa, ab * end, ba / end, bb

    def launched(self, shift):
        """Relative change of the wave the source sends into the lead, at the plane ``shift`` inward of the source.

        Its drive follows the lead, so the voltage at the source plane is the declared pulse whatever the lead holds.
        """
        total = -self.reading(self.cfg.ref_x)[1] / 2
        sign = 1 if shift > 0 else -1
        for cell, part in self.steps(self.cfg.x_index, shift):
            total = total - 1j * sign * part * self.lead_mode(cell)[0]
        return total + self.unmatched()

    def unmatched(self):
        """Relative change of the launched wave where the source is not one-way on the mesh, as with an analytic profile.

        With z the lead's series element, phi its phase per cell and h the table's H over its E, the source launches
        (z h + 1 - exp(-j phi)) / (2j sin phi) of its pulse. That is 1 for a table built with the mesh's dispersion.
        """
        from rfx.model.waveguide_modes import propagation_pitch
        cfg, xp = self.cfg, self.xp
        if cfg.mode_profile == "discrete":
            return 0.
        cell = _lead(cfg)
        _, phase, _, d_series, series, _ = self.cell(cell, self.lead)
        d_phase = self.lead_mode(cell)[0]
        w = 2 * np.pi * xp.asarray(cfg.freqs, float)
        current, slopes = _table_current(w, 1., self.kc2, cfg.medium, propagation_pitch(cfg), self.te, False, xp)
        moved = sum(jnp.asarray(slope) * value for slope, value in zip(slopes, self.lead))
        back = xp.exp(-1j * phase)
        return ((series * moved + current * d_series + 1j * back * d_phase) / (series * current + 1 - back)
                - xp.cos(phase) / xp.sin(phase) * d_phase)


def _source_distance(cfg, ref_shift):
    """From the source to the reported plane, inward."""
    inward = 1 if cfg.direction.startswith("+") else -1
    return inward * (cfg.reference_x_m + ref_shift - cfg.source_x_m)


def follow_waves(cfg, a, b, plane, shift):
    """The waves read at E node ``plane`` and shifted by ``shift`` metres, with the slope of the cells they crossed."""
    if getattr(cfg, "section_change", None) is None:
        return a, b
    line = _Line(cfg)
    aa, ab, ba, bb = line.moved(plane, shift * line.inward)
    there = jnp.asarray(line.travels)
    da, db = (jnp.where(there, d, 0.) for d in (aa * a + ab * b, ba * a + bb * b))
    return a + da.astype(a.dtype), b + db.astype(b.dtype)


def launched_change(cfg, ref_shift):
    """Relative slope of the reference guide's incident wave at the reported plane, or None."""
    if getattr(cfg, "section_change", None) is None:
        return None
    line = _Line(cfg)
    return jnp.where(jnp.asarray(line.travels), line.launched(_source_distance(cfg, ref_shift)), 0.)


def _power_moved(cfg, ref_shift, a, b):
    """Change of |b|^2 - |a|^2 between the plane where the flux is read and the reported plane."""
    moved_a, moved_b = follow_waves(cfg, a, b, cfg.ref_x, ref_shift)

    def size(value, moved):
        return 2 * (value.real * (moved.real - value.real) + value.imag * (moved.imag - value.imag))

    return size(b, moved_b) - size(a, moved_a)


def follow_flux(power, cfg, ref_shift, waves, incident, launched, defined, *, relative=1., reflected=False):
    """A power ratio at the reported plane from the one of the fluxes at the measured planes.

    ``power`` is the transmitted, or with ``reflected`` the reflected, over the incident power. ``launched`` is the
    relative slope of the incident wave, ``incident`` its value and ``relative`` the power of a unit wave of this
    port over one of the driven port.
    """
    if getattr(cfg, "section_change", None) is None and launched is None:
        return power
    slope = 0.
    if launched is not None:
        slope = 2 * launched.real * (1 - power if reflected else -power)
    if getattr(cfg, "section_change", None) is not None:
        scale = jax.lax.stop_gradient(jnp.abs(incident))
        present = defined & (scale > 0)
        scale = jnp.where(present, scale, 1.)
        incident = jnp.where(present, incident / scale, 1.)
        moved = jnp.where(present, _power_moved(cfg, ref_shift, *(wave / scale for wave in waves)), 0.)
        slope = slope + relative * moved / (incident.real ** 2 + incident.imag ** 2)
    return power + jnp.where(defined, jnp.real(slope), 0.).astype(power.dtype)


def follow_magnitude(magnitude, *args, **options):
    """:func:`follow_flux` for the square root of a transmitted power ratio."""
    if getattr(args[0], "section_change", None) is None and args[4] is None:
        return magnitude
    some = jnp.isfinite(magnitude) & (magnitude > 0)
    held = jnp.where(some, magnitude, 1.)
    change = follow_flux(held ** 2, *args, **options) - held ** 2
    return magnitude + jnp.where(some, change / (2 * held), 0.)


def follow_amplitudes(cfg, forward, backward, plane, freqs):
    """The two voltages of one instant at E node ``plane``, split with the changed lead."""
    if getattr(cfg, "section_change", None) is None:
        return forward, backward
    line = _Line(cfg._replace(freqs=freqs))
    aa, ab, ba, bb = (jnp.asarray(m)[0] for m in line.moved(plane, 0.))
    half = line.reading(plane)[1][0] / 2
    a, b = (forward, backward) if line.inward > 0 else (backward, forward)
    da, db = ((aa + half) * a + ab * b).real, (ba * a + (bb + half) * b).real
    a, b = a + da.astype(a.dtype), b + db.astype(b.dtype)
    return (a, b) if line.inward > 0 else (b, a)


def source_node_change(cfg, dt):
    """Relative change of the E update coefficient at the source plane, as the mode sees it."""
    change = getattr(cfg, "section_change", None)
    if change is None:
        return 0.
    line_cells = (cfg.x_index - 1, cfg.x_index)
    if getattr(cfg, "h_offsets", ()):
        down, up = cfg.h_offsets[cfg.x_index]
        shares = down / (down + up), up / (down + up)
    else:
        shares = .5, .5
    total = 0.
    for cell, share in zip(line_cells, shares):
        eps, sigma = change.rows[:2, min(max(cell - change.start, 0), change.rows.shape[1] - 1)]
        total = total + share * (eps + sigma * dt / (2 * EPS_0 * cfg.medium.eps_r))
    return total


def source_step_change(cfg):
    """Relative change of the H update coefficient beside the source."""
    change = getattr(cfg, "section_change", None)
    if change is None:
        return 0.
    cell = cfg.x_index - 1 if cfg.direction.startswith("+") else cfg.x_index
    return change.rows[2, min(max(cell - change.start, 0), change.rows.shape[1] - 1)]


def section_medium(grid, cfg, arrays):
    """The one fill that the permittivity and the permeabilities ``arrays`` hold over a port's section."""
    from rfx.boundaries.features import waveguide_segment_cells
    from rfx.model.waveguide_modes import PortMedium
    bounds, values = waveguide_segment_cells(cfg, grid), []
    for array in arrays:
        if isinstance(array, (tuple, list)):
            raise ValueError("Waveguide section medium must be isotropic")
        if is_tracer(array):
            return cfg.medium
        if np.ndim(array) == 3:
            array = array[tuple(slice(lo, hi) if size != 1 else slice(None)
                                for (lo, hi), size in zip(bounds, array.shape))]
        array = np.asarray(array)
        if (not array.size or not np.all(np.isfinite(array))
                or np.any(array <= 0) or np.any(array != array.flat[0])):
            raise ValueError("Waveguide section medium must be homogeneous and positive")
        values.append(float(array.flat[0]))
    if any(mu != values[1] for mu in values[2:]):
        raise ValueError("Waveguide section medium must be isotropic")
    return PortMedium(*values[:2])


def section_media(grid, cfgs, materials):
    """The fill each port's section declares; a section whose fill is itself traced keeps the port's own."""
    from rfx.model.volume_medium import magnetic_volumes
    arrays = (materials.eps_r, *magnetic_volumes(materials))
    return [section_medium(grid, cfg, arrays) for cfg in cfgs]


def _traced(materials):
    return any(map(is_tracer, (materials.eps_r, materials.mu_r, materials.sigma)))


def _at_hand(array):
    """The value a derivative is taken at, of a batch the first; a compiled call has none yet: its tracer comes back."""
    while is_tracer(array):
        if hasattr(array, "primal"):
            array = array.primal
        elif hasattr(array, "batch_dim"):
            value, axis = _at_hand(array.val), array.batch_dim
            if axis is not None and is_tracer(value):
                return value
            array = value if axis is None else value[(slice(None),) * axis + (0,)]
        else:
            break
    return array


def declare_port_media(sim, grid, cfgs, materials, drawn):
    """Resolve each port's nominal medium before the section's run-time check.

    It is the medium the run holds, after an override. A compiled call does not know that value yet and takes the
    drawn one. A section that is not homogeneous keeps the port's own medium, and the check names it. A port of several
    modes keeps its own too.
    """
    if not _traced(materials):
        return cfgs
    from rfx.model.volume_medium import magnetic_volumes
    from rfx.model.waveguide_modes import with_port_medium
    from rfx.preflight.waveguide import resolve_preflight_port_configs

    def known(source):
        values = [_at_hand(x) for x in (source.eps_r, *magnetic_volumes(source))]
        return None if any(map(is_tracer, values)) else values

    with jax.ensure_compile_time_eval():
        values = known(materials) or (None if drawn is None else known(drawn))
        ports = []
        for cfg in cfgs:
            if isinstance(cfg, list):
                ports.append(cfg)
                continue
            try:
                medium = (resolve_preflight_port_configs(sim, grid, [cfg], section_only=True)[0] if values is None
                          else section_medium(grid, cfg, values))
            except ValueError:
                medium = cfg.medium
            ports.append(with_port_medium(cfg, medium))
        return ports
