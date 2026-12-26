"""Fresh-interpreter CPU byte readings for host assembly, in frozen reading order."""
from dataclasses import fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

SCENES = ('folds', 'f0_sheet', 'msl', 'graded', 'bar', 'pole_port', 'graded_stamped_edge')
OPERATIONS = {
    'folds': ['fills', 'painting', 'sheet fold', 'RLC fold', 'port scatter-adds',
              'port E-update coefficients', 'drive tables', 'per-slab component means'],
    'f0_sheet': ['sheet_update_coeffs'],
    'msl': ['MSL realization'],
    'graded': ['graded staging'],
    'bar': ['CPML extension', 'wire-port stamps', 'DFT planes'],
    'pole_port': ['graded port drive inside Debye and Lorentz material'],
    'graded_stamped_edge': ['graded stamped-edge drive beside dielectric box'],
}


def scene(name):
    """Exercise painting, sheet and RLC folds, port drives, poles and staging."""
    import numpy as np
    from rfx import Simulation, Box, GaussianPulse, DebyePole, LorentzPole
    pulse = GaussianPulse(f0=5e9, bandwidth=.8)
    if name == 'bar':
        sim = Simulation(freq_max=10e9, domain=(1.007, .047, .175), dx=.001,
                         boundary='cpml', cpml_layers=8, snap='declared')
        grid = sim._build_grid()
        assert grid.shape == (1024, 64, 192), grid.shape
        sim.add_port((.5, .024, .08), 'ez', impedance=50., waveform=pulse, extent=.003)
        sim.add_probe((.504, .024, .088), 'ez')
        sim.add_dft_plane_probe(axis='x', coordinate=.504, freqs=np.array([5e9]))
        return sim, 200
    extra = {'dx_profile': np.array([.001] * 7 + [.0009, .0011] * 5 + [.001] * 7)} if name in ('graded', 'pole_port', 'graded_stamped_edge') else {}
    sim = Simulation(freq_max=10e9, domain=(.024, .012, .012), dx=.001,
                     boundary='pec', cpml_layers=0, snap='declared', **extra)
    if name == 'msl':
        sim.add_material('substrate', eps_r=3.66)
        sim.add(Box((0., 0., 0.), (.024, .012, .001)), material='substrate')
        sim.add(Box((.001, .005, .001), (.023, .007, .002)), material='pec')
        sim.add_msl_port(position=(.002, .006, 0.), width=.002, height=.001,
                         direction='+x', impedance=50., waveform=pulse)
    else:
        position = ((.010, .006, .006) if name == 'pole_port' else
                    (.008, .006, .006) if name == 'graded_stamped_edge' else (.006, .006, .006))
        sim.add_port(position, 'ez', impedance=50., waveform=pulse)
        if name in ('folds', 'graded', 'pole_port', 'graded_stamped_edge'):
            poles = {}
            if name in ('folds', 'pole_port'):
                omega = 2 * np.pi * 8e9
                poles = dict(debye_poles=[DebyePole(delta_eps=1., tau=1e-11)],
                             lorentz_poles=[LorentzPole(omega_0=omega, delta=2*np.pi*1e9, kappa=omega**2)])
            sim.add_material('dielectric', eps_r=3., **poles)
            sim.add(Box((.008, .003, .003), (.018, .009, .009)), material='dielectric')
        if name == 'graded_stamped_edge':
            sim.add_lumped_rlc(position, 'ez', R=113., C=2.3e-14, topology='parallel')
        if name in ('folds', 'f0_sheet'):
            sim.add_thin_conductor(Box((.012, .003, .003), (.012, .009, .009)),
                                   sigma_bulk=1000., thickness=1e-5,
                                   **({'surface_impedance_f0': 5e9} if name == 'f0_sheet' else {}))
        if name == 'folds':
            sim.add_lumped_rlc((.019, .005, .006), 'ez', R=50.)
            sim.add_port((.020, .006, .004), 'ez', impedance=150., waveform=pulse, extent=.003)
    sim.add_probe((.013, .005, .007), 'ez')
    sim.add_dft_plane_probe(axis='x', coordinate=.015, freqs=np.array([5e9]))
    return sim, 32


def leaves(value, path='', ancestors=()):
    """Read result containers without following weak references or cycles."""
    import jax
    import numpy as np
    if isinstance(value, (jax.Array, np.ndarray)):
        yield path, np.asarray(value)
        return
    if id(value) in ancestors:
        return
    ancestors = (*ancestors, id(value))
    if is_dataclass(value) and not isinstance(value, type):
        items = ((f.name, getattr(value, f.name)) for f in fields(value))
    elif hasattr(value, '_fields'):
        items = ((key, getattr(value, key)) for key in value._fields)
    elif isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (tuple, list)):
        items = enumerate(value)
    else:
        if value is None or isinstance(value, (str, bool, int, float, complex)):
            yield path, value
        return
    for key, child in items:
        yield from leaves(child, f'{path}.{key}', ancestors)


def child(name, count, target, source):
    """Dump all arrays before hashing their dtype, shape and exact bytes."""
    sys.path.insert(0, source)
    import jax
    import numpy as np
    import rfx
    devices = jax.devices('cpu')
    with jax.default_device(devices[1]):
        sim, steps = scene(name)
        inclusion = []

        def observe(frame, event, value):
            if (event != 'return' or frame.f_code.co_name != 'assemble_cells'
                    or frame.f_globals.get('__name__') != 'rfx.model.materials' or value is None):
                return
            from rfx._internal._grid_metric import field_index
            grid = frame.f_locals['grid']
            cell = tuple(field_index(grid, sim._ports[0].position, 'ez'))
            window = tuple(slice(max(0, i - 1), i + 1) for i in cell)
            material, debye, lorentz = value[:3]
            masks = {}
            for family, spec in (('debye', debye), ('lorentz', lorentz)):
                if spec is None:
                    masks[family] = []
                    continue
                poles, occupied = spec
                occupied = occupied if isinstance(occupied, (tuple, list)) else [occupied] * len(poles)
                masks[family] = [(np.ones(grid.shape, bool) if m is None else np.asarray(m))[window].tolist()
                                 for m in occupied]
            inclusion.append(dict(cell=cell, shape=grid.shape,
                widths=[np.asarray(grid.cells(a)).tolist() for a in range(3)],
                epsilon_cell=float(np.asarray(material.eps_r)[cell]),
                epsilon_window=np.asarray(material.eps_r)[window].tolist(), masks=masks))

        previous_profile = sys.getprofile()
        if name in ('pole_port', 'graded_stamped_edge'):
            sys.setprofile(observe)
        try:
            result = sim.run(n_steps=steps, compute_s_params=False, skip_preflight=True,
                             devices=devices[1:3] if count == 2 else devices[1:2])
        finally:
            sys.setprofile(previous_profile)
        if name in ('pole_port', 'graded_stamped_edge'):
            assert inclusion, 'material inclusion was not observed'
        values = dict(leaves(result))
        arrays = {key: value for key, value in values.items() if isinstance(value, np.ndarray)}
        np.savez(target + '.npz', **arrays)
        hashes = {key: (str(value.dtype), list(value.shape), hashlib.sha256(value.tobytes()).hexdigest())
                  for key, value in arrays.items()}
        statics = {key: repr(value) for key, value in values.items() if key not in arrays}
        Path(target + '.json').write_text(json.dumps(dict(arrays=hashes, statics=statics, rfx_file=rfx.__file__,
                                                                    operations=OPERATIONS[name], inclusion=inclusion)))


def test_h_bytes():
    """Read repeatability, cross-k, one-device preservation, then two-device preservation."""
    root = Path(__file__).resolve().parents[3]
    base_identity = os.environ['RFX_COMPARISON_BASE']
    assert len(base_identity) == 40 and all(c in '0123456789abcdef' for c in base_identity)
    resolved = subprocess.check_output(['git', 'rev-parse', '--verify', base_identity + '^{commit}'], cwd=root, text=True).strip()
    assert resolved == base_identity
    print('COMPARISON_BASE ' + base_identity, flush=True)
    env = dict(os.environ, JAX_PLATFORMS='cpu', XLA_FLAGS='--xla_force_host_platform_device_count=3')
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        archive = temp / 'base.tar'
        with archive.open('wb') as stream:
            subprocess.run(['git', 'archive', base_identity, 'rfx'], stdout=stream, check=True, cwd=root)
        base = temp / 'base'
        base.mkdir()
        with tarfile.open(archive) as stream:
            stream.extractall(base, filter='data')
        table = []
        for name in SCENES:
            rows = {}
            for label, source in (('base-a', base), ('base-b', base), ('new', root)):
                for count in (1, 2):
                    target = str(temp / f'{name}-{label}-{count}')
                    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--child',
                                          name, str(count), target, str(source)],
                                         cwd=temp, env=env, capture_output=True, text=True, timeout=2400)
                    if run.returncode:
                        rows[f'{label}-{count}'] = dict(error=run.stdout + run.stderr)
                    else:
                        row = json.loads(Path(target + '.json').read_text())
                        imported = Path(row['rfx_file']).resolve()
                        expected = (source / 'rfx').resolve()
                        assert imported.is_relative_to(expected), (label, imported, expected)
                        rows[f'{label}-{count}'] = row
            def compare(left, right, *, statics=True):
                if 'error' in left or 'error' in right:
                    return dict(read=True, held=False, error='child failed')
                different = [key for key in sorted(left['arrays'].keys() | right['arrays'].keys())
                             if left['arrays'].get(key) != right['arrays'].get(key)]
                static_differences = ([key for key in sorted(left['statics'].keys() | right['statics'].keys())
                                       if left['statics'].get(key) != right['statics'].get(key)] if statics else [])
                return dict(read=True, held=not different and not static_differences,
                            arrays_differ=different, statics_differ=static_differences)

            readings = {}
            for count in (1, 2):
                readings[f'1-k{count}'] = compare(rows[f'base-a-{count}'], rows[f'base-b-{count}'])
            used_at_k = {str(k): readings[f'1-k{k}']['held'] for k in (1, 2)}
            if all(used_at_k.values()):
                readings['2'] = compare(rows['base-a-1'], rows['base-a-2'], statics=False)
            else:
                readings['2'] = dict(read=False, held=None)
            used = readings['2']['read'] and readings['2']['held']
            readings['3'] = compare(rows['new-1'], rows['base-a-1'])
            if used:
                readings['4'] = compare(rows['new-2'], rows['base-a-2'])
            else:
                readings['4'] = dict(read=False, held=None)
            if name in ('pole_port', 'graded_stamped_edge'):
                readings['same-request-new-k2-vs-base-k2'] = compare(rows['new-2'], rows['base-a-2'])
            table.append(dict(scene=name, readings=readings, used_at_k=used_at_k, used=used,
                              operations=OPERATIONS[name],
                              operations_status='compared' if used else 'cannot judge', rows=rows))
            print('H_BYTES ' + json.dumps(table[-1]), flush=True)
        assert all(row['readings']['3']['held'] for row in table), 'reading 3 failed'
        assert all(row['readings']['4']['held'] for row in table if row['used']), 'reading 4 failed'
        assert all(row['used'] for row in table if row['scene'] in SCENES[:5]), 'moved operations cannot be judged'
        assert all(row['readings']['same-request-new-k2-vs-base-k2']['held']
                   for row in table if row['scene'] in SCENES[5:]), 'added-case same-request reading failed'



if __name__ == '__main__':
    child(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
