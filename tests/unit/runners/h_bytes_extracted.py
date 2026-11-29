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

BASE = 'a60bb9650664bf3e76861c3520b252289b7c0e09'
SCENES = ('folds', 'f0_sheet', 'msl', 'graded', 'bar')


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
    extra = {'dx_profile': np.array([.001] * 7 + [.0009, .0011] * 5 + [.001] * 7)} if name == 'graded' else {}
    sim = Simulation(freq_max=10e9, domain=(.024, .012, .012), dx=.001,
                     boundary='pec', cpml_layers=0, snap='declared', **extra)
    if name == 'msl':
        sim.add_material('substrate', eps_r=3.66)
        sim.add(Box((0., 0., 0.), (.024, .012, .001)), material='substrate')
        sim.add(Box((.001, .005, .001), (.023, .007, .002)), material='pec')
        sim.add_msl_port(position=(.002, .006, 0.), width=.002, height=.001,
                         direction='+x', impedance=50., waveform=pulse)
    else:
        sim.add_port((.006, .006, .006), 'ez', impedance=50., waveform=pulse)
        if name in ('folds', 'graded'):
            poles = {}
            if name == 'folds':
                omega = 2 * np.pi * 8e9
                poles = dict(debye_poles=[DebyePole(delta_eps=1., tau=1e-11)],
                             lorentz_poles=[LorentzPole(omega_0=omega, delta=2*np.pi*1e9, kappa=omega**2)])
            sim.add_material('dielectric', eps_r=3., **poles)
            sim.add(Box((.008, .003, .003), (.018, .009, .009)), material='dielectric')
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
    devices = jax.devices('cpu')
    with jax.default_device(devices[1]):
        sim, steps = scene(name)
        result = sim.run(n_steps=steps, compute_s_params=False, skip_preflight=True,
                         devices=devices[1:3] if count == 2 else devices[1:2])
        values = dict(leaves(result))
        arrays = {key: value for key, value in values.items() if isinstance(value, np.ndarray)}
        np.savez(target + '.npz', **arrays)
        hashes = {key: (str(value.dtype), list(value.shape), hashlib.sha256(value.tobytes()).hexdigest())
                  for key, value in arrays.items()}
        statics = {key: repr(value) for key, value in values.items() if key not in arrays}
        Path(target + '.json').write_text(json.dumps(dict(arrays=hashes, statics=statics)))


def test_h_bytes():
    """Read repeatability, cross-k, one-device preservation, then two-device preservation."""
    root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, JAX_PLATFORMS='cpu', XLA_FLAGS='--xla_force_host_platform_device_count=3')
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        archive = temp / 'base.tar'
        with archive.open('wb') as stream:
            subprocess.run(['git', 'archive', BASE, 'rfx'], stdout=stream, check=True, cwd=root)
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
                                         cwd=temp, env=env, capture_output=True, text=True, timeout=900)
                    if run.returncode:
                        rows[label, count] = dict(error=run.stdout + run.stderr)
                    else:
                        rows[label, count] = json.loads(Path(target + '.json').read_text())
            readings = []
            readings.append(all(rows['base-a', k] == rows['base-b', k] and 'error' not in rows['base-a', k]
                                for k in (1, 2)))
            readings.append(readings[0] and rows['base-a', 1]['arrays'] == rows['base-a', 2]['arrays'])
            readings.append(readings[1] and rows['new', 1] == rows['base-a', 1])
            readings.append(readings[2] and rows['new', 2] == rows['base-a', 2])
            table.append(dict(scene=name, readings=readings, rows=rows))
            print('H_BYTES ' + json.dumps(table[-1]), flush=True)
        assert all(all(row['readings']) for row in table), [(r['scene'], r['readings']) for r in table]


if __name__ == '__main__':
    child(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
