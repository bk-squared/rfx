"""Assembly/observable census for DESIGN.md, 2026-10-12; no product fixes.

No differences are classified here. Each entry uses a fresh public declaration.
Only declarations, seam capture, freezing, and comparison are retained here.
Importing slab_wrap binds its scan_loop default before capture() patches jax.lax.scan.
"""
from contextlib import ExitStack
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from functools import partial
import importlib
import inspect
import traceback
from unittest.mock import patch

import jax
import numpy as np
import pytest

from rfx import Simulation, Box, Sphere, PolylineWire, DebyePole, LorentzPole, drude_pole
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.drives import ScaledPulse
from rfx.stepping import slab_wrap as _slab_wrap

SEAMS = {
    'scan': ('jax.lax', 'scan'),
    'loop': ('rfx.stepping.segments', 'plane_scan'),
    'uniform': ('rfx.simulation', 'run'),
    'setup': ('rfx.stepping.uniform_loop', '_build_step_setup'),
    'core': ('rfx.stepping.uniform_loop', 'make_core_step'),
    'invariants': ('rfx.stepping.uniform_loop', 'core_step_invariants'),
    'graded': ('rfx.runners.nonuniform', 'run_nonuniform_path'),
    'graded_step': ('rfx.stepping.graded_loop', '_build_nu_scan'),
    'distributed': ('rfx.runners._distributed_nu_execute', 'execute_from_materials'),
    'distributed_step': ('rfx.runners.distributed_nu', 'run_nonuniform_distributed_pec'),
    'distributed_uniform_step': ('rfx.stepping.slab_wrap_uniform', 'run_prepared'),
}

PATHS = ('uniform', 'graded', 'multi-device-graded', 'multi-device-uniform')
PROFILE = (1.2, 1.1, 1.0, .9, .8, .7, .6, .6, .7, .8, .9, 1.0, 1.1, .6)
SOURCE = (.011, .009, .0055)
PROBE = (.021, .012, .007)
BOX_LO = (.0143, .0072, .0033)
BOX_HI = (.0197, .0138, .0086)

MEASUREMENT_ROOTS = {
    'time_series', 'dft_planes', 'dft_time_records', 'flux_monitors', 'energy_windows',
    'ntff_data', 'ntff_box', 's_params', 'freqs', 'freqs_hz',
    'lumped_port_sparams', 'wire_port_sparams', 'sparam_time_records',
    'waveguide_ports', 'waveguide_sparams', 'waveguide_port_flux',
    'current_moment_data', 'current_moment_monitor', 'settling_witness', 'settling_echo_bound',
}
PACKAGING_ROOTS = {'state', 'realized_geometry', 'diagnostics'}


def base_scene(path='uniform', *, source=True, **options):
    mesh = {'dz_profile': 1e-3 * np.array(PROFILE)} if path in ('graded', 'multi-device-graded') else {}
    sim = Simulation(freq_max=20e9, domain=options.pop('domain', (.030, .020, .012)), dx=options.pop('dx', .001),
                     cpml_layers=4, **mesh, **options)
    if source:
        sim.add_source(SOURCE, 'ez')
    sim.add_probe(PROBE, 'ez')
    return sim


def build_b_cpml(path):
    return base_scene(path, boundary='cpml')


def build_b_pecsides(path):
    return base_scene(path, boundary=BoundarySpec(x='cpml', y='pec', z='pec'))


def build_b_pmcpair(path):
    return base_scene(path, boundary=BoundarySpec(x='cpml', y='pmc', z='pec'))


def build_b_pmcone(path):
    return base_scene(path, boundary=BoundarySpec(x='cpml', y=Boundary(lo='pmc', hi='cpml'), z='cpml'))


def build_b_periodic(path):
    return base_scene(path, boundary=BoundarySpec(x='cpml', y='periodic', z='cpml'))


def build_b_asym(path):
    return base_scene(path, boundary=BoundarySpec(x=Boundary(lo='cpml', hi='pec'), y='cpml', z='pec'))


def build_b_closed(path):
    return base_scene(path, boundary='pec')


def build_s_field(path):
    return base_scene(path, source=False).add_source(SOURCE, 'ez', amplitude_kind='field')


def build_s_polarized(path):
    sim = base_scene(path, source=False).add_polarized_source(SOURCE, polarization='slant45')
    return sim.add_polarized_source((.009, .007, .0045), polarization='rhcp')


def build_pw_a(path):
    return base_scene(path, source=False).add_tfsf_source()


def build_pw_b(path):
    """Method B requires oblique incidence."""
    return base_scene(path, source=False).add_tfsf_source(method='methodB', angle_deg=20, polarization='ez')


def build_pw_oblique(path):
    return base_scene(path, source=False).add_tfsf_source(angle_deg=20)


def build_pw_closed(path):
    return base_scene(path, source=False).add_tfsf_source(closed_box=True)


def build_plane_wave_companion(path, *, first=False, port=False, closed_box=True):
    sim = base_scene(path, source=False)

    def companion():
        if port:
            sim.add_port(SOURCE, 'ez', impedance=50.)
        else:
            sim.add_source(SOURCE, 'ez', amplitude_kind='current')

    if first:
        companion()
    sim.add_tfsf_source(closed_box=closed_box)
    if not first:
        companion()
    return sim


def build_waveguide_soft_source(path, *, first=False):
    sim = base_scene(path, source=False, boundary=BoundarySpec(x='cpml', y='pec', z='pec'))
    if first:
        sim.add_source(SOURCE, 'ez', amplitude_kind='current')
    sim.add_waveguide_port(.006, f0=10e9, freqs=np.array([10e9]), probe_offset=3, ref_offset=2)
    if not first:
        sim.add_source(SOURCE, 'ez', amplitude_kind='current')
    return sim


def build_p_lumped(path):
    return base_scene(path, source=False).add_port(SOURCE, 'ez', impedance=50.)


def build_p_lumped2(path):
    return build_p_lumped(path).add_port((.022, .009, .0055), 'ez', impedance=50., excite=False)


def build_p_wire(path):
    return base_scene(path).add_port((.008, .012, .003), 'ez', impedance=50., extent=.003)


def build_p_wire_driven(path):
    return base_scene(path, source=False).add_port(SOURCE, 'ez', impedance=50., extent=.003)


def build_p_wire_radius_smooth(path):
    """A driven radius port beside a smoothed εr 4 Box whose faces stay off its stencil.

    The port spans the two equal 0.6 mm z cells of the graded profile.
    """
    sim = base_scene(path, source=False)
    sim.add_material('box', eps_r=4.)
    sim.add(Box(BOX_LO, BOX_HI), material='box')
    return sim.add_port((.011, .009, .0057), 'ez', impedance=50., extent=.0012, radius=1e-4)


def build_p_wire_refplane(path):
    """One opted-in port isolates the per-cell versus whole-port S frame."""
    if path != 'uniform':
        raise NotImplementedError('P-wire-refplane is supported only on uniform')
    from rfx.sources.sources import GaussianPulse
    from tests.locks.test_refplane_port_waves import _DX, _DOMAIN, _H, _W, _X1, _X2, _Y_MID

    snap = "declared"
    sim = Simulation(snap=snap,
        freq_max=10e9, domain=_DOMAIN, dx=_DX,
        boundary=BoundarySpec(x="cpml", y="cpml",
                              z=Boundary(lo="pec", hi="cpml")),
        cpml_layers=8,
    )
    sim.add_thin_conductor(
        Box((_X1 - _DX, _Y_MID - _W / 2, _H),
            (_X2 + _DX, _Y_MID + _W / 2, _H)),
        sigma_bulk=5.8e7,
    )
    pulse = GaussianPulse(f0=5e9, bandwidth=0.8)
    sim.add_port(position=(_X1, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="-x", reference_plane_cells=3)
    sim.add_port(position=(_X2, _Y_MID, 0.0), component="ez", impedance=50.0,
                 extent=_H, waveform=pulse, direction="+x", excite=False)
    return sim


def build_p_coax(path):
    """The axis passes through a cell centre, so the pin fills one 1 mm cell. Several devices refuse the port."""
    mesh = {'dx_profile': 1e-3 * np.r_[np.ones(20), np.full(4, 1.25), np.ones(5)]} if 'graded' in path else {}
    return base_scene(domain=(.030, .020, .080), source=False, **mesh).add_coaxial_port(
        (.0065, .0065, .004), face='top', pin_length=0.)


def build_p_msl(path):
    sim = base_scene(path, domain=(.040, .020, .012))
    sim.add_material('sub', eps_r=2.2)
    sim.add(Box((0., 0., 0.), (.040, .020, .003)), material='sub')
    sim.add(Box((0., 0., 0.), (.040, .020, 0.)), material='pec')
    trace_z = sum(v * .001 for v in PROFILE[:3]) if path in ('graded', 'multi-device-graded') else 3 * .001
    sim.add(Box((.006, (10 - .35) * .001, trace_z), (.040, (14 + .35) * .001, trace_z)), material='pec')
    sim.add_msl_port(position=(.006, .012, 0.), width=.004, height=.003,
                     direction='+x', impedance=50., eps_r_sub=2.2,
                     n_probe_offset=3, n_probe_spacing=2, n_probes=3)
    return sim


def build_p_msl_s(path):
    sim = base_scene(path, source=False, domain=(.040, .020, .012))
    sim.add_material('sub', eps_r=2.2)
    sim.add(Box((0., 0., 0.), (.040, .020, .003)), material='sub')
    sim.add(Box((0., 0., 0.), (.040, .020, 0.)), material='pec')
    trace_z = sum(v * .001 for v in PROFILE[:3]) if path in ('graded', 'multi-device-graded') else 3 * .001
    sim.add(Box((.006, (10 - .35) * .001, trace_z), (.040, (14 + .35) * .001, trace_z)), material='pec')
    sim.add_msl_port(position=(.006, .012, 0.), width=.004, height=.003,
                     direction='+x', impedance=50., eps_r_sub=2.2,
                     n_probe_offset=3, n_probe_spacing=2, n_probes=3)
    return sim


def msl_noop_eps_override(sim, path):
    import jax.numpy as jnp

    if path == 'uniform':
        grid = sim._build_grid()
        materials = sim._assemble_materials(
            grid, sheet_specs=[], pec_sheets=[], pec_wires=[])[0]
    else:
        grid = sim._build_nonuniform_grid()
        materials = sim._assemble_materials_nu(
            grid, sheet_specs=[], pec_sheets=[], pec_wires=[])[0]
    return jnp.asarray(materials.eps_r)


def build_p_waveguide(path):
    return base_scene(path, source=False, boundary=BoundarySpec(x='cpml', y='pec', z='pec')).add_waveguide_port(
        .006, f0=10e9, freqs=np.array([10e9]), probe_offset=3, ref_offset=2)


def build_p_waveguide_2mode(path):
    """Only compute_waveguide_s_matrix() drives the per-mode list, so run() and forward() refuse a second mode."""
    return base_scene(path, source=False, boundary=BoundarySpec(x='cpml', y='pec', z='pec')).add_waveguide_port(
        .006, f0=10e9, freqs=np.array([10e9]), probe_offset=3, ref_offset=2, n_modes=2)


def build_p_waveguide2(path):
    return build_p_waveguide(path).add_waveguide_port(
        .024, direction='-x', f0=10e9, freqs=np.array([10e9]), probe_offset=3, ref_offset=2)


def build_p_waveguide2_one_driven(path):
    return build_p_waveguide(path).add_waveguide_port(
        .024, direction='-x', f0=10e9, freqs=np.array([10e9]),
        probe_offset=3, ref_offset=2, amplitude=0.0)


def build_p_floquet(path):
    """A z-normal Floquet port requires x/y periodic boundaries."""
    return base_scene(path, boundary=BoundarySpec(x='periodic', y='periodic', z='cpml')).add_floquet_port(
        .003, freqs=np.array([10e9]), f0=10e9)


def dielectric(path, **properties):
    sim = base_scene(path)
    sim.add_material('box', eps_r=4., **properties)
    return sim.add(Box(BOX_LO, BOX_HI), material='box')


def build_m_diel(path):
    return dielectric(path)


def build_m_lossy(path):
    return dielectric(path, sigma=.5)


def build_m_mu(path):
    return dielectric(path, mu_r=2.)


def build_m_debye(path):
    return dielectric(path, debye_poles=[DebyePole(delta_eps=1., tau=1e-11)])


def build_m_lorentz(path):
    omega = 2 * np.pi * 8e9
    return dielectric(path, lorentz_poles=[LorentzPole(omega_0=omega, delta=.15 * omega, kappa=.4 * omega**2)])


def build_m_drude(path):
    return dielectric(path, lorentz_poles=[drude_pole(2 * np.pi * 5e9, 1e9)])


def build_c_pecbox(path):
    lo_z, hi_z = ((sum(v * .001 for v in PROFILE[:3]), sum(v * .001 for v in (PROFILE[0],) * 4 + PROFILE[:10]) - 4 * PROFILE[0] * .001)
                  if 'graded' in path else (3 * .001, 9 * .001))
    return base_scene(path).add(Box((14 * .001, 7 * .001, lo_z),
                                     (20 * .001, 14 * .001, hi_z)), material='pec')


def build_c_sheet(path):
    z = .0042 if 'graded' in path else .004
    return base_scene(path).add_thin_conductor(
        Box(((14 - .35) * .001, (6 - .35) * .001, z),
            ((20 + .35) * .001, (14 + .35) * .001, z)))


def build_c_film(path):
    z = .0042 if 'graded' in path else .004
    return base_scene(path, snap='declared').add_thin_conductor(
        Box((.014, .006, z), (.020, .014, z)), sigma_bulk=1e5)


def build_c_wire(path):
    return base_scene(path).add(PolylineWire(((.014, .012, .004), (.019, .012, .004)), radius=0.), material='pec')


def build_c_pinned(path):
    return base_scene(path).add_pinned_sheet(plane_index=8, i_range=(18, 24), j_range=(10, 18))


def build_c_smooth(path):
    return dielectric(path)


def build_c_conformal(path):
    sim = base_scene(path, boundary=BoundarySpec(
        x='cpml', y=Boundary('pec', 'pec', conformal=True), z='cpml'))
    sim.add(Sphere((.0153, .0102, .0061), .0023), material='pec')
    return sim.add(Box((.0223, .0072, .0033), (.0267, .0138, .0086)), material='pec')


def build_p_conformal(path):
    sim = base_scene(path, source=False, boundary=BoundarySpec(
        x='cpml', y=Boundary('pec', 'pec', conformal=True), z='cpml'))
    sim.add(Sphere((.0153, .0102, .0061), .0023), material='pec')
    return sim.add_port(SOURCE, 'ez', impedance=50.)


def build_c_full_tensor(path):
    sim = base_scene(path, source=False)
    sim.add_material('sphere', eps_r=4.)
    sim.add(Sphere((.0153, .0102, .0061), .0023), material='sphere')
    return sim.add_port(SOURCE, 'ez', impedance=50.)


def build_r_rlc(path):
    return base_scene(path).add_lumped_rlc((.017, .010, .006), 'ez', R=50., L=1e-9, C=1e-12, topology='series')


def build_o_dft(path):
    sim = base_scene(path).add_dft_plane_probe(axis='x', coordinate=.020, freqs=np.array([10e9]), name='census')
    return sim.add_dft_plane_probe(axis='x', coordinate=.017, component='ey', freqs=np.array([6e9, 10e9]),
                                   name='window', region=(8, 19, 6, 14))


def build_o_energy(path):
    return build_m_lossy(path).add_energy_windows(
        'periods', [(0, 8, None), (4, 18, np.arange(14))], loss=('box',))


def build_o_flux(path):
    return base_scene(path).add_flux_monitor(axis='x', coordinate=.020, freqs=np.array([10e9]), name='census')


def build_o_ntff(path):
    return base_scene(path).add_ntff_box((.006, .004, .002), (.025, .016, .010), freqs=np.array([10e9]))


def build_o_vector(path):
    return base_scene(path).add_vector_probe(PROBE)


def build_o_cm(path):
    """At 10 GHz, 1 mm blocks and a 3 mm slab keep k*max_offset <= .5, including slab thickness."""
    return base_scene(path).add_current_moment_monitor((.006, .004, .004), (.025, .016, .007), .001, np.array([10e9]))


BUILDERS = {
    'B-cpml': build_b_cpml, 'B-pecsides': build_b_pecsides,
    'B-pmcpair': build_b_pmcpair, 'B-pmcone': build_b_pmcone,
    'B-periodic': build_b_periodic,
    'B-asym': build_b_asym, 'B-closed': build_b_closed,
    'S-field': build_s_field, 'S-polarized': build_s_polarized,
    'PW-A': build_pw_a, 'PW-B': build_pw_b, 'PW-oblique': build_pw_oblique,
    'PW-closed-soft-last': build_plane_wave_companion,
    'PW-closed-soft-first': partial(build_plane_wave_companion, first=True),
    'PW-port-last': partial(build_plane_wave_companion, port=True),
    'PW-port-first': partial(build_plane_wave_companion, port=True, first=True),
    'PW-slab-soft-last': partial(build_plane_wave_companion, closed_box=False),
    'PW-slab-soft-first': partial(build_plane_wave_companion, closed_box=False, first=True),
    'WG-soft-last': build_waveguide_soft_source,
    'WG-soft-first': partial(build_waveguide_soft_source, first=True),
    'PW-closed': build_pw_closed, 'P-lumped': build_p_lumped,
    'P-lumped2': build_p_lumped2, 'P-wire': build_p_wire,
    'P-wire-driven': build_p_wire_driven,
    'P-wire-radius-smooth': build_p_wire_radius_smooth,
    'P-wire-refplane': build_p_wire_refplane,
    'P-coax': build_p_coax, 'P-msl': build_p_msl,
    'P-waveguide': build_p_waveguide, 'P-waveguide-2mode': build_p_waveguide_2mode,
    'P-waveguide2': build_p_waveguide2,
    'P-waveguide2-one-driven': build_p_waveguide2_one_driven,
    'P-floquet': build_p_floquet,
    'M-diel': build_m_diel, 'M-lossy': build_m_lossy, 'M-mu': build_m_mu,
    'M-debye': build_m_debye, 'M-lorentz': build_m_lorentz,
    'M-drude': build_m_drude, 'C-pecbox': build_c_pecbox,
    'C-sheet': build_c_sheet, 'C-film': build_c_film, 'C-wire': build_c_wire,
    'C-pinned': build_c_pinned, 'C-smooth': build_c_smooth,
    'C-full-tensor': build_c_full_tensor,
    'C-conformal': build_c_conformal, 'P-conformal': build_p_conformal,
    'R-rlc': build_r_rlc, 'O-dft': build_o_dft, 'O-flux': build_o_flux,
    'O-energy': build_o_energy, 'O-ntff': build_o_ntff, 'O-vector': build_o_vector, 'O-cm': build_o_cm,
}


@dataclass(frozen=True)
class FrozenArray:
    dtype: str
    shape: tuple
    data: bytes

    def array(self):
        return np.frombuffer(self.data, dtype=np.dtype(self.dtype)).reshape(self.shape)


def freeze(value, _active=None):
    """Freeze recursively; unsupported or cyclic values remain explicit markers."""
    if isinstance(value, jax.core.Tracer):
        observed = []
        jax.debug.callback(lambda item: observed.append(freeze(np.asarray(item))), value, ordered=True)
        jax.effects_barrier()
        return observed[0] if len(observed) == 1 else 'UNFROZEN:' + type(value).__name__
    if isinstance(value, Enum):
        return (type(value).__name__, value.name)
    if isinstance(value, np.dtype):
        return ('dtype', value.str, freeze(value.descr, _active))
    if isinstance(value, jax.sharding.Mesh):
        return ('mesh', tuple(value.axis_names), tuple(value.devices.shape),
                freeze(value.devices.tolist(), _active),
                freeze(getattr(value, 'axis_types', None), _active))
    if isinstance(value, jax.Device):
        return ('device', value.platform, value.id)
    if isinstance(value, np.generic):
        array = np.asarray(value)
        return FrozenArray(array.dtype.str, array.shape, array.tobytes())
    if value is None or isinstance(value, (str, bytes, bool, int, float, complex)):
        return value
    if isinstance(value, (np.ndarray, jax.Array)):
        array = np.asarray(value)
        if array.dtype.hasobject:
            return 'UNFROZEN:' + type(value).__name__
        return FrozenArray(array.dtype.str, array.shape, array.tobytes())
    if isinstance(value, ScaledPulse):
        return freeze(value.samples(), _active)
    active = set() if _active is None else _active
    if id(value) in active:
        return 'UNFROZEN:' + type(value).__name__
    active.add(id(value))
    try:
        if isinstance(value, (set, frozenset)):
            return ('set', tuple(sorted((freeze(item, active) for item in value), key=repr)))
        if isinstance(value, slice):
            return ('slice', freeze(value.start, active), freeze(value.stop, active),
                    freeze(value.step, active))
        if isinstance(value, partial):
            return ('partial', freeze(value.func, active), freeze(value.args, active),
                    freeze(value.keywords, active))
        if is_dataclass(value) and not isinstance(value, type):
            return {'__class__': type(value).__module__ + '.' + type(value).__qualname__,
                    **{f.name: freeze(getattr(value, f.name), active) for f in fields(value)}}
        if isinstance(value, tuple) and hasattr(value, '_fields'):
            return {'__class__': type(value).__module__ + '.' + type(value).__qualname__,
                    **{name: freeze(getattr(value, name), active) for name in value._fields}}
        if isinstance(value, dict):
            return {key: freeze(item, active) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(freeze(item, active) for item in value)
        if callable(value):
            if not hasattr(value, '__qualname__') or not hasattr(value, '__module__'):
                return 'UNFROZEN:' + type(value).__name__
            cells = []
            for cell in getattr(value, '__closure__', None) or ():
                try:
                    cells.append(freeze(cell.cell_contents, active))
                except ValueError:
                    cells.append('UNFROZEN:cell')
            return {'module': value.__module__, 'qualified_name': value.__qualname__,
                    'owner_class': (type(value.__self__).__module__ + '.' + type(value.__self__).__qualname__
                                    if inspect.ismethod(value) else None),
                    'closure': tuple(cells),
                    'defaults': freeze(getattr(value, '__defaults__', None), active),
                    'keyword_defaults': freeze(getattr(value, '__kwdefaults__', None), active)}
        try:
            attributes = vars(value)
        except TypeError:
            return 'UNFROZEN:' + type(value).__name__
        if isinstance(value, Simulation) and '_realization_kernel_view' in attributes:
            attributes = attributes.copy()
            del attributes['_realization_kernel_view']
        return {'class': type(value).__name__, 'vars': freeze(attributes, active)}
    finally:
        active.remove(id(value))


def array_difference(left, right):
    """One array is one leaf; byte-wise element count includes signed zeros."""
    a, b = left.array(), right.array()
    same_layout = left.dtype == right.dtype and left.shape == right.shape
    equal = same_layout and left.data == right.data
    result = {'dtype': [left.dtype, right.dtype], 'shape': [list(left.shape), list(right.shape)],
              'bytes_equal': equal, 'differing_elements': None,
              'max_abs_difference': None, 'peak': None}
    if same_layout:
        av = np.frombuffer(left.data, np.uint8).reshape(a.size, a.dtype.itemsize)
        bv = np.frombuffer(right.data, np.uint8).reshape(b.size, b.dtype.itemsize)
        result['differing_elements'] = int(np.count_nonzero(np.any(av != bv, axis=1)))
    if a.dtype.kind in 'biufc' and b.dtype.kind in 'biufc':
        kind = np.complex128 if a.dtype.kind == 'c' or b.dtype.kind == 'c' else np.float64
        aa, bb = a.astype(kind), b.astype(kind)
        with np.errstate(all='ignore'):
            result['peak'] = float(max(np.max(np.abs(aa), initial=0), np.max(np.abs(bb), initial=0)))
            if a.shape == b.shape:
                result['max_abs_difference'] = float(np.max(np.abs(aa - bb), initial=0))
    return result


def compare(left, right, path=''):
    """Return every differing leaf. UNFROZEN markers never compare equal."""
    rows = []
    def marker(value):
        return isinstance(value, str) and value.startswith('UNFROZEN:')
    if marker(left) or marker(right):
        return [{'path': path, 'run': repr(left), 'forward': repr(right), 'unfrozen': True}]
    if isinstance(left, FrozenArray) and isinstance(right, FrozenArray):
        diff = array_difference(left, right)
        return [] if diff['bytes_equal'] else [dict(path=path, **diff)]
    if type(left) is not type(right):
        return [{'path': path, 'run': describe(left), 'forward': describe(right)}]
    if isinstance(left, dict):
        for key in sorted(left.keys() | right.keys(), key=repr):
            child = f'{path}/{key}'
            if key not in left or key not in right:
                rows.extend(missing_leaves(right[key] if key not in left else left[key], child,
                                           'forward' if key not in left else 'run'))
            else:
                rows.extend(compare(left[key], right[key], child))
    elif isinstance(left, (tuple, list)):
        for i in range(max(len(left), len(right))):
            child = f'{path}/{i}'
            if i >= len(left) or i >= len(right):
                rows.extend(missing_leaves(right[i] if i >= len(left) else left[i], child,
                                           'forward' if i >= len(left) else 'run'))
            else:
                rows.extend(compare(left[i], right[i], child))
    elif left != right:
        rows.append({'path': path, 'run': describe(left), 'forward': describe(right)})
    return rows


def describe(value):
    if isinstance(value, FrozenArray):
        return {'dtype': value.dtype, 'shape': list(value.shape), 'bytes': len(value.data)}
    if isinstance(value, (dict, list, tuple)):
        return {'type': type(value).__name__, 'length': len(value)}
    return repr(value)


def missing_leaves(value, path, side):
    if isinstance(value, dict) and value:
        return [row for key, item in value.items() for row in missing_leaves(item, f'{path}/{key}', side)]
    if isinstance(value, (tuple, list)) and value:
        return [row for i, item in enumerate(value) for row in missing_leaves(item, f'{path}/{i}', side)]
    return [{'path': path, 'present_only': side, 'value': describe(value)}]


class Captured(Exception):
    """The requested assembly was captured without advancing a field step."""


class CaptureFailure(RuntimeError):
    """A measurement failed (distinct from a product admission refusal)."""


def invoke(sim, entry, path, n_steps, entry_options=None, *, platform='cpu'):
    kwargs = {'n_steps': n_steps, 'skip_preflight': True}
    if entry == 'forward':
        kwargs['checkpoint'] = False
    if path.startswith('multi-device'):
        devices = jax.local_devices(backend=platform)
        if len(devices) < 2 and platform == 'cpu':
            pytest.skip('Need >=2 JAX devices. Set XLA_FLAGS=--xla_force_host_platform_device_count=2 before importing jax.')
        assert len(devices) >= 2 and all(d.platform == platform for d in devices[:2])
        kwargs['devices'] = devices[:2]
        if entry == 'forward':
            kwargs['distributed'] = True
    kwargs.update(entry_options or {})
    return getattr(sim, entry)(**kwargs)


def exception_record(exc):
    frames = traceback.extract_tb(exc.__traceback__)
    frame = frames[-1]
    return {'outcome': 'raised', 'type': type(exc).__name__, 'message': str(exc),
            'raising_site': f'{frame.filename}:{frame.lineno}'}


def bound_arguments(fun, args, kwargs):
    bound = inspect.signature(fun).bind(*args, **kwargs)
    bound.apply_defaults()
    return bound.arguments


def seam(key, seams=SEAMS):
    module, attribute = seams[key]
    owner = importlib.import_module(module)
    parts = attribute.split('.')
    for part in parts[:-1]:
        owner = getattr(owner, part)
    return owner, parts[-1]


def capture(builder, entry, path, level, n_steps=150, *, entry_options=None, seams=SEAMS):
    """Capture assembly from a fresh declaration without executing a field step."""
    captured, sites = {}, {}
    def original(key):
        owner, name = seam(key, seams)
        return getattr(owner, name)
    def install(stack, key, replacement):
        owner, name = seam(key, seams)
        stack.enter_context(patch.object(owner, name, replacement))
    def remember_site(key):
        frame = inspect.currentframe().f_back.f_back
        sites[key] = f'{frame.f_code.co_filename}:{frame.f_lineno}'
    def stop_at(fun, key):
        def stopped(*args, **kwargs):
            remember_site(key)
            captured[key] = freeze(bound_arguments(fun, args, kwargs))
            raise Captured
        return stopped
    scan = original('scan')
    def forbid_step(*args, **kwargs):
        if path == 'uniform' and level == 'b' and 'ctx' in captured:
            scan_inputs = bound_arguments(scan, args, kwargs)
            captured['xs'] = freeze(scan_inputs['xs'])
            captured['init'] = freeze(scan_inputs['init'])
            remember_site('xs')
            raise Captured
        raise CaptureFailure('L1 reached jax.lax.scan before its capture seam')
    try:
        sim = builder(path)
        with ExitStack() as stack:
            install(stack, 'scan', forbid_step)
            install(stack, 'loop', lambda step, init, xs, *_: forbid_step(step, init, xs))
            capture_path = ('graded' if path == 'multi-device-graded'
                            and (sim._waveguide_ports or sim._tfsf is not None) else path)
            if level == 'a':
                key = 'uniform' if capture_path == 'uniform' else 'graded' if capture_path == 'graded' else 'distributed'
                install(stack, key, stop_at(original(key), 'arguments'))
            elif path == 'uniform':
                build_setup, build_core = original('setup'), original('core')
                invariants = original('invariants')
                def setup(*args, **kwargs):
                    result = build_setup(*args, **kwargs)
                    captured['carry_init'] = freeze(result.carry_init)
                    remember_site('carry_init')
                    return result
                def core(ctx, *args, **kwargs):
                    remember_site('ctx')
                    captured['ctx'] = freeze(ctx)
                    passed = bound_arguments(build_core, (ctx, *args), kwargs).get('invariants')
                    captured['invariants'] = freeze(invariants(ctx) if passed is None else passed)
                    return build_core(ctx, *args, **kwargs)
                install(stack, 'setup', setup)
                install(stack, 'core', core)
            elif capture_path == 'graded':
                build_scan = original('graded_step')
                def build(*args, **kwargs):
                    remember_site('arguments')
                    captured['arguments'] = freeze(bound_arguments(build_scan, args, kwargs))
                    captured['result'] = freeze(build_scan(*args, **kwargs))
                    raise Captured
                install(stack, 'graded_step', build)
            elif capture_path == 'multi-device-uniform':
                install(stack, 'distributed_uniform_step',
                        stop_at(original('distributed_uniform_step'), 'arguments'))

            else:
                install(stack, 'distributed_step', stop_at(original('distributed_step'), 'arguments'))
            invoke(sim, entry, path, n_steps, entry_options)
        raise CaptureFailure('entry returned without reaching the requested L1 seam')
    except Captured:
        return {'outcome': 'captured', 'capture_path': capture_path,
                'value': captured, 'seam_sites': sites}
    except CaptureFailure:
        raise
    except Exception as exc:
        return exception_record(exc)


def observables(result):
    """Collect arrays and per-attribute read errors without changing admission."""
    found = {}
    raises = {}
    active = set()
    def read_attribute(owner, name, path):
        try:
            value = getattr(owner, name)
        except Exception as exc:
            raises[path] = f'raises: {type(exc).__name__}: {exc}'
        else:
            walk(value, path)

    def walk(value, path):
        if isinstance(value, (np.ndarray, jax.Array)):
            found[path] = freeze(value)
            return
        if value is None or isinstance(value, (str, bytes, bool, int, float, complex, np.generic)) or callable(value):
            return
        if id(value) in active:
            return
        active.add(id(value))
        try:
            if isinstance(value, tuple) and hasattr(value, '_fields'):
                names = value._fields
            elif is_dataclass(value):
                names = tuple(f.name for f in fields(value))
            else:
                names = ()
            if names:
                for name in names:
                    read_attribute(value, name, f'{path}/{name}' if path else str(name))
            if isinstance(value, dict):
                items = value.items()
            elif isinstance(value, (tuple, list)) and not names:
                items = enumerate(value)
            elif hasattr(value, '__dict__') and not names:
                for name in vars(value):
                    read_attribute(value, name, f'{path}/{name}' if path else str(name))
                items = ()
            else:
                items = ()
            for name, item in items:
                walk(item, f'{path}/{name}' if path else str(name))
            for name in dir(type(value)):
                if isinstance(inspect.getattr_static(type(value), name), property) and name not in names:
                    read_attribute(value, name, f'{path}/{name}' if path else str(name))
        finally:
            active.remove(id(value))
    for name in dir(result):
        if not name.startswith('_'):
            read_attribute(result, name, name)
    return {'arrays': found, 'raises': raises}


def run_l2(builder, entry, path, n_steps=150, *, entry_options=None, platform='cpu'):
    """Admission covers only the entry call; collection happens after both calls."""
    try:
        sim = builder(path)
    except Exception as exc:
        return {'outcome': 'not_called', 'construction': exception_record(exc)}
    try:
        result = invoke(sim, entry, path, n_steps, entry_options, platform=platform)
    except Exception as exc:
        return exception_record(exc)
    return {'outcome': 'admitted', 'result': result}


def equal_request_pair(declaration, path, direction, *, level=None, n_steps=150,
                       entry_options=None, seams=SEAMS, platform='cpu'):
    """The same S request on both entries: (a) S requested, (b) none.

    (a) P-wire explicitly requests S on run; its contaminated default now
    returns fields only. Other declarations retain run's default.
    Forward receives exactly the bins run returned. When
    run's default returns no bins (it refused before running, or it was
    admitted and returned no S), forward receives run's declared request:
    the default grid of the built simulation's freq_max. L1 has no result,
    so run's bins come from a one-step run of the same declaration. A
    declaration with no impedance port makes no S request on run, so
    forward gets none.
    (b) run(compute_s_params=False) against forward's default.
    """
    from rfx.measurement import default_frequency_grid
    assert direction in ('a', 'b')
    options = dict(entry_options or {})
    def call(entry, requested):
        if level is not None:
            return capture(BUILDERS[declaration], entry, path, level,
                           n_steps=n_steps, entry_options=requested, seams=seams)
        return run_l2(BUILDERS[declaration], entry, path, n_steps=n_steps,
                      entry_options=requested, platform=platform)
    run_options = options
    if direction == 'a' and declaration == 'P-wire':
        sim = BUILDERS[declaration](path)
        run_options = {**options, 'compute_s_params': True,
                       's_param_freqs': default_frequency_grid(
                           sim._freq_max, 50, host='graded' in path)}
    run = call('run', run_options if direction == 'a' else
               {**options, 'compute_s_params': False})
    if direction == 'a' and run['outcome'] != 'not_called':
        sim = BUILDERS[declaration](path)
        if sim._coaxial_ports or any(port.impedance != 0 for port in sim._ports):
            returned = run if level is None else run_l2(BUILDERS[declaration], 'run', path,
                                                         n_steps=1, entry_options=options)
            bins = returned['result'].freqs if returned['outcome'] == 'admitted' else None
            if bins is None:
                bins = default_frequency_grid(sim._freq_max, 50, host='graded' in path)
            options = {**options, 'port_s11_freqs': bins}
    forward = call('forward', options)
    return {'run': run, 'forward': forward}


def compare_l2(left, right, *, left_raises=None, right_raises=None):
    common = sorted(left.keys() & right.keys())
    compared = {}
    for name in common:
        diff = array_difference(left[name], right[name])
        peak, delta = diff['peak'], diff['max_abs_difference']
        if peak is None or delta is None:
            ulps = None
        else:
            with np.errstate(all='ignore'):
                ulps = float(delta / float(np.spacing(np.float32(peak))))
        compared[name] = dict(diff, float32_peak_ulps=ulps)
    left_raises, right_raises = left_raises or {}, right_raises or {}
    run_only = sorted(left.keys() - right.keys())
    forward_only = sorted(right.keys() - left.keys())
    one_sided = {name: {'run': 'array' if name in left else left_raises.get(name, 'absent'),
                        'forward': 'array' if name in right else right_raises.get(name, 'absent')}
                 for name in run_only + forward_only}
    return {'observables': compared, 'run_only': run_only, 'forward_only': forward_only,
            'observable_errors': {'run': left_raises, 'forward': right_raises},
            'one_sided': one_sided}



DRIVER_OPTIONS = {
    'return_state', 'checkpoint', 'checkpoint_segments', 'gradient',
    'report_every', 'snapshot', 'emit_time_series', 'checkpoint_every',
    'n_warmup', 'gather_final_state', 'lane', 'diagnostics',
}


def normalize_inputs(value, path, location=()):
    """Only C2(b,c) and the path-specific addendum normalizations.
    Grid-array identities do not represent physical inputs."""
    if isinstance(value, dict):
        return {key: normalize_inputs(item, path, location + (key,))
                for key, item in value.items()
                if key != 'grid_key' and location + (key,) != ('arguments', 'measurement') and not (
                    path == 'multi-device-graded' and location == ('arguments',)
                    and key in DRIVER_OPTIONS)}
    if isinstance(value, (tuple, list)):
        return type(value)(normalize_inputs(item, path, location + (i,))
                           for i, item in enumerate(value))
    return value


def l2_differences(comparison):
    """All common arrays compare; only one-sided packaging is excluded."""
    failures = [dict(path=name, **diff) for name, diff in comparison['observables'].items()
                if not diff['bytes_equal']]
    for name, sides in comparison['one_sided'].items():
        root = name.split('/')[0]
        if root in MEASUREMENT_ROOTS:
            failures.append(dict(path=name, **sides))
        elif root not in PACKAGING_ROOTS:
            raise CaptureFailure(f'unclassified one-sided observable: {name}')
    return failures


def _assert_same_witness_value(left, right, where):
    """Bit-for-bit (NaN-equal) through the nested dicts and lists a witness holds."""
    if isinstance(left, dict) or isinstance(right, dict):
        assert isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys(), where
        for key in left:
            _assert_same_witness_value(left[key], right[key], f'{where}/{key}')
    elif isinstance(left, (list, tuple)) and not np.isscalar(left) and any(
            isinstance(item, (dict, list, tuple)) for item in left):
        assert isinstance(right, (list, tuple)) and len(left) == len(right), where
        for index, (a, b) in enumerate(zip(left, right)):
            _assert_same_witness_value(a, b, f'{where}/{index}')
    else:
        np.testing.assert_array_equal(left, right, err_msg=where)


def port_drive_witness_leaves(sim, run, forward):
    """Equal witnesses on one device; on several, check the drives before excluding their eight run-only leaves.

    On one device both entries drive every port in turn and judge each drive.
    On several, forward judges its declared drive's port record; run also
    judges the passive port's separate drive. A witness has no drive-id field:
    attribution rests on the driver's loop order (rfx/probes/sparam_driver.py
    drives the impedance ports in registration order, one per_drive entry each).
    At the census's 150 steps the two entries are byte-identical (undetermined),
    so the driven/passive distinction is pinned at a determined record length
    in test_settling_witness_shared.py.
    """
    ports = [(i, port) for i, port in enumerate(sim._ports) if port.impedance != 0]
    port_ids = [f'port:{i}:mode:0' for i, _ in ports]
    for result in (run, forward):
        assert [record.id for record in result.sparam_time_records
                if record.kind == 'lumped'] == port_ids
    actual, expected = run.settling_witness, forward.settling_witness
    run_rows = [(i, row) for i, row in enumerate(actual['runs'])
                if row.get('route') == 's_channels']
    forward_rows = [row for row in expected['runs'] if row.get('route') == 's_channels']
    assert len(run_rows) == len(forward_rows) == 1
    if 'per_drive' in forward_rows[0]:
        assert len(forward_rows[0]['per_drive']) == len(ports)
        assert np.isfinite(np.asarray(forward.s_params)).all()
        assert actual.get('run_records_scored') is True and 'run_records_scored' not in expected
        _assert_same_witness_value({k: v for k, v in actual.items() if k != 'run_records_scored'}, expected, 'settling_witness')
        return ()
    row_index, run_row = run_rows[0]
    forward_row = forward_rows[0]
    assert 'per_drive' not in expected
    assert actual.get('run_records_scored') is True and 'run_records_scored' not in expected
    assert actual['scored_port_record_ids'] == [] and expected['scored_port_record_ids'] == port_ids
    assert [(row['id'], row['reason']) for row in actual['skipped_port_records']] == [
        (port_id, 'S not read') for port_id in port_ids]
    assert expected['skipped_port_records'] == []
    assert all('per_drive' not in row for row in expected['runs'])
    leaves = []
    places = ((('settling_witness', actual),) if 'per_drive' in actual else ()) + (
        (f'settling_witness/runs/{row_index}', run_row),)
    for prefix, witness in places:
        assert len(witness['per_drive']) == len(ports), prefix
        for column, ((_, port), port_id, drive) in enumerate(
                zip(ports, port_ids, witness['per_drive'], strict=True)):
            location = f'{prefix}/per_drive/{column}'
            assert drive['route'] == 's_channels', (location, port_id)
            assert drive['scored_port_record_ids'] == port_ids, (location, port_id)
            if port.excite:
                shared = drive.keys() & forward_row.keys()
                assert {'db', 'status', 'error_per_bin', 'share_per_bin'} <= shared, (location, shared)
                for key in shared:
                    _assert_same_witness_value(drive[key], forward_row[key],
                                               f'{location}/{key}: {port_id}')
            else:
                assert np.isnan(np.asarray(forward.s_params)[:, column]).all()
            if witness is run_row and 'per_drive' in actual:
                assert drive.keys() == actual['per_drive'][column].keys(), location
                for key in drive:
                    _assert_same_witness_value(drive[key], actual['per_drive'][column][key],
                                               f'{location}/{key}')
            leaves.extend(f'{location}/{key}' for key in ('error_per_bin', 'share_per_bin'))
    return tuple(leaves)


def port_s_pair(declaration, path, *, n_steps=150, entry_options=None, platform='cpu'):
    """Equal bin requests; run is the reference for every column, but on several devices forward leaves undriven ones empty."""
    options = dict(entry_options or {})
    sim = BUILDERS[declaration](path)
    run = invoke(sim, 'run', path, n_steps, options, platform=platform)
    if run.s_params is None:
        freqs = np.array([2e9, 5e9, 8e9])
        explicit = invoke(sim, 'run', path, n_steps,
                          dict(options, compute_s_params=True, s_param_freqs=freqs), platform=platform)
        forward = invoke(BUILDERS[declaration](path), 'forward', path, n_steps,
                         dict(options, port_s11_freqs=freqs), platform=platform)
        np.testing.assert_array_equal(explicit.s_params, forward.s_params)
        assert np.asarray(explicit.s_params).tobytes() == np.asarray(forward.s_params).tobytes()
        return None
    forward = invoke(BUILDERS[declaration](path), 'forward', path, n_steps,
                     dict(options, port_s11_freqs=np.asarray(run.freqs)), platform=platform)
    expected, actual = np.asarray(run.s_params), np.asarray(forward.s_params)
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(forward.freqs, run.freqs)
    if path == 'multi-device-uniform':
        undriven = [k for k, port in enumerate(p for p in sim._ports if p.impedance != 0) if not port.excite]
        assert np.isfinite(expected).all() and np.isnan(actual[:, undriven]).all()
        actual, expected = np.delete(actual, undriven, axis=1), np.delete(expected, undriven, axis=1)
    if 'graded' in path:
        assert np.isfinite(expected).all() and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4 * np.max(np.abs(expected)))
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4 * np.max(np.abs(expected)))
    return {'run': {'outcome': 'admitted', 'result': run},
            'forward': {'outcome': 'admitted', 'result': forward}}


def build_s_request_declaration(path, *, kind):
    """Explicit S declarations, independently of fields-only companion scenes."""
    if kind == 'soft':
        return BUILDERS['S-field'](path)
    if kind == 'plane-soft':
        sim = base_scene(path, source=False)
        sim.add_tfsf_source(closed_box=True)
        sim.add_source(SOURCE, 'ez')
        return sim
    if kind == 'soft-plane':
        sim = base_scene(path, source=False)
        sim.add_source(SOURCE, 'ez')
        sim.add_tfsf_source(closed_box=True)
        return sim
    if kind in ('msl', 'msl-only'):
        from tests.unit.sparams.test_mixed_port_sparam import _base_sim, _add_feed, _add_msl
        sim, y_c = _base_sim()
        if kind == 'msl':
            _add_feed(sim, y_c)
        _add_msl(sim, y_c)
        return sim
    assert kind == 'floquet'
    sim = base_scene(path, source=False, boundary=BoundarySpec(x='periodic', y='periodic', z='cpml'))
    sim.add_floquet_port(.003, freqs=np.array([10e9]), f0=10e9)
    sim.add_port(SOURCE, 'ez', impedance=50.)
    return sim


S_REQUEST_BUILDERS = {kind: partial(build_s_request_declaration, kind=kind)
                      for kind in ('soft', 'plane-soft', 'soft-plane', 'msl-only', 'msl', 'floquet')}
