"""Models with unequal cells along a periodic axis, drawn at any whole-cell shift of the mesh along that axis."""
import warnings

import numpy as np

from rfx import Box, Cylinder, DebyePole, GaussianPulse, PolylineWire, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec

MM = 1e-3
PERIOD = np.array([.8, .7, .6, .5, .6, .7, .9, 1.1, 1.]) * MM
ACROSS = np.array([.9, .8, .7, .6, .7, .8, .9, 1.]) * MM
UP = np.array([1., 1., 1., .9, .8, .7, .6, .6, .7, .8, .9, 1., 1., 1.]) * MM
FREQS = np.array([12e9, 21e9, 30e9])
FIELDS = ("ex", "ey", "ez", "hx", "hy", "hz")


class Scene:
    """A model in coordinates (along the period, across, up).

    Places are node numbers of the unshifted mesh; a fraction means that part of the cell above the node.
    """

    def __init__(self, axis, shift, *, side="pec", cells=PERIOD, precision="float64"):
        self.axes = [axis, (axis + 1) % 3, (axis + 2) % 3]
        self.count, self.shift = len(cells), shift % len(cells)
        across = ACROSS if side == "pec" else np.r_[ACROSS[:-1], ACROSS[0]]
        self.nodes = [np.r_[0., np.cumsum(c)] for c in (cells, across, UP)]
        self.offset = float(np.sum(cells[self.count - self.shift:]))
        moved = np.roll(cells, self.shift)
        self.length = float(np.sum(moved))
        widths = self.order((moved, across, UP))
        walls = self.order(("periodic", side, "cpml"))
        self.sim = Simulation(
            freq_max=40e9, domain=tuple(float(np.sum(w)) for w in widths), dx=float(widths[0][0]), cpml_layers=4,
            precision=precision, snap="declared", boundary=BoundarySpec(x=walls[0], y=walls[1], z=walls[2]),
            dx_profile=widths[0], dy_profile=widths[1], dz_profile=widths[2])
        self.run = {}

    def order(self, values):
        return tuple(values[self.axes.index(a)] for a in range(3))

    def at(self, line, place):
        node, nodes, turn = int(np.floor(place)), self.nodes[line], 0
        if line == 0:
            turn, node = divmod(node, self.count)
        part = place - np.floor(place)
        x = nodes[node] + (part * (nodes[node + 1] - nodes[node]) if part else 0.)
        return float(x + turn * nodes[-1] + self.offset * (line == 0))

    def point(self, *places):
        x = [self.at(line, place) for line, place in enumerate(places)]
        x[0] %= self.length
        return self.order([0. if self.length - x[0] < 1e-15 else x[0], *x[1:]])

    def box(self, lo, hi):
        """A Box whose lower end lies in the period; the upper end may run past it."""
        lo, hi = ([self.at(line, place) for line, place in enumerate(end)] for end in (lo, hi))
        turns = np.floor(lo[0] / self.length + 1e-12)
        return Box(self.order([lo[0] - turns * self.length, *lo[1:]]), self.order([hi[0] - turns * self.length, *hi[1:]]))

    def rod(self, place, top, radius):
        x, y = list(self.point(*place)), list(self.point(*place))
        y[self.axes[2]] = self.at(2, top)
        self.sim.add(PolylineWire(points=(tuple(x), tuple(y)), radius=radius), material="pec")

    def name(self, line):
        return "xyz"[self.axes[line]]

    def drive(self, place=(3, 3, 5), line=2):
        self.sim.add_source(self.point(*place), "e" + self.name(line), waveform=GaussianPulse(f0=20e9, bandwidth=.8))


def ports(s):
    pulse = GaussianPulse(f0=20e9, bandwidth=.8)
    s.sim.add_port(s.point(3, 4, 6), "e" + s.name(1), impedance=50., waveform=pulse)
    s.sim.add_port(s.point(5, 2, 4), "e" + s.name(2), impedance=50., extent=s.at(2, 7) - s.at(2, 4), excite=False)
    s.sim.add_port(s.point(6, 6, 9), "e" + s.name(0), impedance=70., excite=False)
    s.sim.add_lumped_rlc(s.point(1, 4, 6), "e" + s.name(1), R=30., L=.2e-9, C=.05e-12)
    s.sim.add_lumped_rlc(s.point(2, 6, 8), "e" + s.name(2), R=80., topology="parallel", C=.03e-12)


def metal(s):
    s.drive()
    s.sim.add(s.box((2.3, 2, 11), (6.6, 6, 11)), material="pec")
    s.sim.add(s.box((4, 1, 7), (4, 4, 9)), material="pec")
    s.sim.add(s.box((7.7, 1, 7), (7.7, 4, 9)), material="pec")
    s.rod((6, 6, 4), 7, 0.)
    s.rod((8, 6, 4), 7, .05 * MM)
    block = s.box((1.4, 5, 7), (4.6, 7, 9))
    s.sim.add(block, material="pec")
    s.sim.add_wall_loss(sigma_bulk=1e3, f0=20e9, shape=block)


def pinned(s):
    s.drive()
    low = (2 + s.shift) % s.count
    flat = {s.axes[0]: (low, low + 2), s.axes[1]: (2, 6)}
    upright = {s.axes[1]: (2, 6), s.axes[2]: (6, 9)}
    for normal, plane, rows in ((s.axes[2], 10, flat), (s.axes[0], (6 + s.shift) % s.count, upright)):
        first, second = (rows[a] for a in sorted(rows))
        if max(first[1], second[1]) <= s.count or normal == s.axes[0]:
            s.sim.add_pinned_sheet(plane_index=plane, i_range=first, j_range=second, normal_axis=normal)


def films(s):
    s.drive()
    s.sim.add_thin_conductor(s.box((2, 2, 11), (6, 6, 11)), sigma_bulk=1e5, surface_impedance_f0=20e9)
    s.sim.add_thin_conductor(s.box((6, 2, 7), (6, 6, 9)), sigma_bulk=1e5, surface_impedance_f0=20e9)
    s.sim.add_thin_conductor(s.box((1, 2, 4), (4, 6, 4)), sigma_bulk=1e4, thickness=1e-6)
    s.sim.add_thin_conductor(s.box((1, 2, 6), (1, 6, 9)), sigma_bulk=1e4, thickness=1e-6)
    s.sim.add_thin_conductor(s.box((7.8, 2, 6), (8.1, 6, 9)), sigma_bulk=1e3, thickness=.1 * MM)
    s.sim.add_thin_conductor(Cylinder(center=s.point(4.2, 4, 2.3), radius=1.5 * MM, height=.2 * MM, axis=s.name(2)),
                             sigma_bulk=1e4, thickness=1e-6)


def bodies(s):
    s.drive()
    s.sim.add_material("glass", eps_r=4., sigma=.2)
    s.sim.add_material("lossy", eps_r=2., debye_poles=[DebyePole(delta_eps=2., tau=8e-12)])
    s.sim.add(s.box((2.3, 2, 4.4), (6.6, 6, 7.7)), material="glass")
    s.sim.add(Sphere(center=s.point(8.4, 4.2, 8.3), radius=1.7 * MM), material="lossy")
    s.sim.add(Cylinder(center=s.point(4.6, 4, 9.6), radius=1.3 * MM, height=s.at(1, 7) - s.at(1, 1), axis=s.name(1)),
              material="pec")


def smooth_bodies(s):
    s.drive()
    s.run = {"subpixel_smoothing": True}
    s.sim.add_material("glass", eps_r=4.)
    s.sim.add(s.box((2.3, 2, 4.4), (6.6, 6, 7.7)), material="glass")
    s.sim.add(Sphere(center=s.point(8.4, 4.2, 9.3), radius=1.7 * MM), material="glass")


def smooth_magnet(s):
    s.drive()
    s.run = {"subpixel_smoothing": True}
    s.sim.add_material("ferrite", eps_r=3., mu_r=2.)
    s.sim.add(s.box((2.3, 2, 4.4), (6.6, 6, 7.7)), material="ferrite")


SCENES = (ports, metal, pinned, films, bodies, smooth_bodies, smooth_magnet)


def record(scene, axis, shift, *, steps=160, entry="run", **options):
    """Every field, record, S and flux of ``scene``, taken back by ``shift`` cells along the period."""
    from rfx.measurement.port_records import port_record_pairs
    from rfx.probes.probes import flux_spectrum
    s = Scene(axis, shift, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scene(s)
        for place in ((0, 4, 8), (1, 2, 6), (7, 5, 7), (8, 4, 9)):
            for line in range(3):
                s.sim.add_probe(s.point(*place), "e" + s.name(line))
                s.sim.add_probe(s.point(*place), "h" + s.name(line))
        s.sim.add_flux_monitor(axis=s.name(0), coordinate=s.point(6, 0, 0)[axis], freqs=FREQS, name="along")
        s.sim.add_flux_monitor(axis=s.name(2), coordinate=s.at(2, 12), freqs=FREQS, name="up")
        asked = {} if scene is not ports else {"s_param_freqs" if entry == "run" else "port_s11_freqs": FREQS}
        result = getattr(s.sim, entry)(n_steps=steps, skip_preflight=True, **asked, **s.run)
    series = np.asarray(result.time_series)
    out = {"e probes": series[:, ::2], "h probes": series[:, 1::2]}
    out.update({f"{name} flux": np.asarray(flux_spectrum(monitor)) for name, monitor in result.flux_monitors.items()})
    if scene is ports:
        out["s"] = np.asarray(result.s_params)
        for number, (_, (voltage, current, *_)) in enumerate(port_record_pairs(result)):
            out.update({f"V of port {number}": np.asarray(voltage), f"I of port {number}": np.asarray(current)})
    if entry == "run":
        assert result.grid.shape[axis] == s.count
        out.update({f"{name[0]} field {name}": np.roll(np.asarray(getattr(result.state, name)), -s.shift, axis)
                    for name in FIELDS})
    return out


def differences(reference, other):
    """The largest difference of each quantity over the peak of its kind."""
    def kind(name):
        return name[:7] if " field " in name else name

    peaks = {}
    for name, value in reference.items():
        peaks[kind(name)] = max(peaks.get(kind(name), 0.), float(np.max(np.abs(value))))
    return {name: float(np.max(np.abs(other[name] - value))) / peaks[kind(name)] for name, value in reference.items()}
