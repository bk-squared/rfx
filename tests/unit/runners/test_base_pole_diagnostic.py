"""Observe a fixed graded pole-port request in two fresh CPU interpreters."""
from dataclasses import fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback


COMPONENTS = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')
PORT = (10, 6, 6)


EXPECTED = {'1': {'.state.ex': ['float32', [25, 13, 13], '4aac0c049d9f79bb9ac419c1d2e00232df8befb46fce66c43ad82bb526600c27'], '.state.ey': ['float32', [25, 13, 13], 'b0d7195a61ea435871af2c53cb5c4dd83934e48ee54953e84aeb1d60d46bc13d'], '.state.ez': ['float32', [25, 13, 13], '9bd6d71939bd94b8ccaa8334d1e330c36d06d66056481a9aee0e4d07b6bc6263'], '.state.hx': ['float32', [25, 13, 13], '02fe176dd0febd50c612098d28126d58b8a22f5aa9adfe86f10d543b7bd6c7c4'], '.state.hy': ['float32', [25, 13, 13], '18b91415a96f3e27ca8b1054d3121a9d42bd8107fc9e6c2bb0e4159dc30f97ff'], '.state.hz': ['float32', [25, 13, 13], 'c0dccfd5f26b95789b251f584bd00efe156891303b8416116f87ca4c3310cd25'], '.state.step': ['int32', [], '8d71b3faab8201459ad37ef499beb336ba88bdcfa0f51ee6f0a46ec3192d750a'], '.time_series': ['float32', [32, 1], '0c81aead4fdd80adac4bc208a0b5ae51cc6c6e5c16652c31303f0bf24eb05f4d'], '.dft_planes.ez_x_0.accumulator': ['complex64', [1, 13, 13], '5ce0fa095603e1849bbdf8a9142cb83464231bd505ca814514e91eba428b2b54'], '.dft_planes.ez_x_0.freqs': ['float32', [1], '453033952d300dd7f2b9391207c828fff4c8391cd1625308995489434ebe5e76'], '.grid.dx_arr': ['float32', [25], '73162dc38f32d3a3e522155e9bc69609a07af2b7746a9e93ea06af2171318a52'], '.grid.dy_arr': ['float32', [13], '64a2ad8c96979b217a0e32628c5efe60a77278b0b186903f82d5643ea02d31d6'], '.grid.dz': ['float32', [13], '64a2ad8c96979b217a0e32628c5efe60a77278b0b186903f82d5643ea02d31d6'], '.grid.inv_dx': ['float32', [25], '7fcf73321fca411a354051d19b2b969f54544f59b7b1f078fbc9cc82d37c6575'], '.grid.inv_dy': ['float32', [13], '47f80229cfb1989db719366e73b133286447606faa0c831588f4e175c793c228'], '.grid.inv_dz': ['float32', [13], '47f80229cfb1989db719366e73b133286447606faa0c831588f4e175c793c228'], '.grid.inv_dx_h': ['float32', [25], 'c351f33965df783a9eb5539b2768eb488c3eeb7a85c67df59c93ee9c47c65623'], '.grid.inv_dy_h': ['float32', [13], '038a70ad3d9777097e7aba304553c97d17909fa423def4da5cc7743ec16bdb18'], '.grid.inv_dz_h': ['float32', [13], '038a70ad3d9777097e7aba304553c97d17909fa423def4da5cc7743ec16bdb18'], '.grid.dx_arr_f64': ['float64', [25], '6726296e7551fa3faaa04e072e76e18a4e0993f50b1cc68867483a1515ab235f'], '.grid.dy_arr_f64': ['float64', [13], '8f2c7927b7c57d562b1b7e27a4b7c9b56b39532f9f2e013682bf9fcf8340f00a'], '.grid.dz_f64': ['float64', [13], '8f2c7927b7c57d562b1b7e27a4b7c9b56b39532f9f2e013682bf9fcf8340f00a'], '.settling_witness.share_per_bin': ['float64', [1], 'af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc'], '.settling_witness.error_per_bin': ['float64', [1], 'af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc'], '.settling_witness.echo_bound.D': ['float32', [], 'b1a04008a4902db69bfd9819e9b38a302a44247aec5837824b13221183b7987b'], '.settling_witness.echo_bound.g': ['float32', [], 'e00e5eb9444182f352323374ef4e08ebcb784725fdd4fd612d7730540b3e0c8c'], '.settling_witness.echo_bound.n_max': ['float32', [], '44cd5027e4304ed5781d3e53195f57fed9227ec69766d146467663267d08dd2a'], '.settling_witness.echo_bound.tau_max': ['float32', [], '5aba2b65d7a1d8a878917c14e5ea0954851fdadcb6113d2f406e69af320e36db'], '.sparam_time_records.0.samples': ['float32', [32, 3], 'af1a0221f05fa546c051be9d71bfa28ed67b61898a0259aa339286e13f854602'], '.settling_echo_bound.D': ['float32', [], 'b1a04008a4902db69bfd9819e9b38a302a44247aec5837824b13221183b7987b'], '.settling_echo_bound.g': ['float32', [], 'e00e5eb9444182f352323374ef4e08ebcb784725fdd4fd612d7730540b3e0c8c'], '.settling_echo_bound.n_max': ['float32', [], '44cd5027e4304ed5781d3e53195f57fed9227ec69766d146467663267d08dd2a'], '.settling_echo_bound.tau_max': ['float32', [], '5aba2b65d7a1d8a878917c14e5ea0954851fdadcb6113d2f406e69af320e36db']}, '2': {'.state.ex': ['float32', [25, 13, 13], '1083e97be8b216a7005e15136b001054807094b2ea218c18f0583aff3b03a2ef'], '.state.ey': ['float32', [25, 13, 13], 'bd25aa08bce05c51bc2394294848e5fb3da39bbb76b00df5f3283bbe9ff255b2'], '.state.ez': ['float32', [25, 13, 13], '0f6a0316c3b9913c79e8a6366e21be78e0b43ecfbf4e7df3c4b6eb731803c738'], '.state.hx': ['float32', [25, 13, 13], 'e076a8a9f3348e6e8acd3a866c6696f4bca301c24069eabd9c150c0ca727d3e9'], '.state.hy': ['float32', [25, 13, 13], 'b26745e23149faab1e463227fb4af69bf276b1bcc0dab8bfca52c1a6cc4a3d6b'], '.state.hz': ['float32', [25, 13, 13], '2187673e820a846e04ebbc8886da95a9d6a5e58f556008f21b657d6e0ea17fba'], '.state.step': ['int32', [], '8d71b3faab8201459ad37ef499beb336ba88bdcfa0f51ee6f0a46ec3192d750a'], '.time_series': ['float32', [32, 1], '0c81aead4fdd80adac4bc208a0b5ae51cc6c6e5c16652c31303f0bf24eb05f4d'], '.dft_planes.ez_x_0.accumulator': ['complex64', [1, 13, 13], 'a34664059eca1b7c0f7ea1ce1790568b4e6de8184bf9640e2a18ee9fab9391ef'], '.dft_planes.ez_x_0.freqs': ['float32', [1], '453033952d300dd7f2b9391207c828fff4c8391cd1625308995489434ebe5e76'], '.grid.dx_arr': ['float32', [25], '73162dc38f32d3a3e522155e9bc69609a07af2b7746a9e93ea06af2171318a52'], '.grid.dy_arr': ['float32', [13], '64a2ad8c96979b217a0e32628c5efe60a77278b0b186903f82d5643ea02d31d6'], '.grid.dz': ['float32', [13], '64a2ad8c96979b217a0e32628c5efe60a77278b0b186903f82d5643ea02d31d6'], '.grid.inv_dx': ['float32', [25], '7fcf73321fca411a354051d19b2b969f54544f59b7b1f078fbc9cc82d37c6575'], '.grid.inv_dy': ['float32', [13], '47f80229cfb1989db719366e73b133286447606faa0c831588f4e175c793c228'], '.grid.inv_dz': ['float32', [13], '47f80229cfb1989db719366e73b133286447606faa0c831588f4e175c793c228'], '.grid.inv_dx_h': ['float32', [25], 'c351f33965df783a9eb5539b2768eb488c3eeb7a85c67df59c93ee9c47c65623'], '.grid.inv_dy_h': ['float32', [13], '038a70ad3d9777097e7aba304553c97d17909fa423def4da5cc7743ec16bdb18'], '.grid.inv_dz_h': ['float32', [13], '038a70ad3d9777097e7aba304553c97d17909fa423def4da5cc7743ec16bdb18'], '.grid.dx_arr_f64': ['float64', [25], '6726296e7551fa3faaa04e072e76e18a4e0993f50b1cc68867483a1515ab235f'], '.grid.dy_arr_f64': ['float64', [13], '8f2c7927b7c57d562b1b7e27a4b7c9b56b39532f9f2e013682bf9fcf8340f00a'], '.grid.dz_f64': ['float64', [13], '8f2c7927b7c57d562b1b7e27a4b7c9b56b39532f9f2e013682bf9fcf8340f00a'], '.settling_witness.share_per_bin': ['float64', [1], 'af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc'], '.settling_witness.error_per_bin': ['float64', [1], 'af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc'], '.settling_witness.echo_bound.D': ['float32', [], 'b1a04008a4902db69bfd9819e9b38a302a44247aec5837824b13221183b7987b'], '.settling_witness.echo_bound.g': ['float32', [], 'e00e5eb9444182f352323374ef4e08ebcb784725fdd4fd612d7730540b3e0c8c'], '.settling_witness.echo_bound.n_max': ['float32', [], '44cd5027e4304ed5781d3e53195f57fed9227ec69766d146467663267d08dd2a'], '.settling_witness.echo_bound.tau_max': ['float32', [], '5aba2b65d7a1d8a878917c14e5ea0954851fdadcb6113d2f406e69af320e36db'], '.sparam_time_records.0.samples': ['float32', [32, 3], '7b62c6411d6ed8bb7c31b1f0d32cb9b02d4d1de5a19d0eb4ab2f545fbb136397'], '.settling_echo_bound.D': ['float32', [], 'b1a04008a4902db69bfd9819e9b38a302a44247aec5837824b13221183b7987b'], '.settling_echo_bound.g': ['float32', [], 'e00e5eb9444182f352323374ef4e08ebcb784725fdd4fd612d7730540b3e0c8c'], '.settling_echo_bound.n_max': ['float32', [], '44cd5027e4304ed5781d3e53195f57fed9227ec69766d146467663267d08dd2a'], '.settling_echo_bound.tau_max': ['float32', [], '5aba2b65d7a1d8a878917c14e5ea0954851fdadcb6113d2f406e69af320e36db']}}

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


def array_items(value, path=''):
    """Traverse coefficient operands without converting tracing values."""
    if hasattr(value, 'dtype') and hasattr(value, 'shape'):
        yield path, value
    elif hasattr(value, '_fields'):
        for name in value._fields:
            yield from array_items(getattr(value, name), path + '.' + name)
    elif isinstance(value, dict):
        for name, child in value.items():
            yield from array_items(child, path + '.' + str(name))
    elif isinstance(value, (tuple, list)):
        for name, child in enumerate(value):
            yield from array_items(child, path + '.' + str(name))


def descriptor(a):
    """Describe exact logical array bytes in C traversal order."""
    return [str(a.dtype), list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]


def child(count, target, source):
    """Run once, preserving observations even when a correspondence check fails."""
    sys.path.insert(0, source)
    import jax
    import numpy as np
    import rfx
    raw, metadata, events, final = {}, {}, [], {}
    seen_scans = []
    info = dict(count=count, argv=sys.argv, executable=sys.executable,
                environment={k: os.environ.get(k) for k in ('JAX_PLATFORMS', 'XLA_FLAGS')},
                rfx_file=rfx.__file__, status='running')
    devices = jax.devices('cpu')
    info['devices'] = [str(d) for d in devices]
    original_scan, original_profile = jax.lax.scan, sys.getprofile()

    def emit(label, values, step=None, rank=None):
        items = list(array_items(values))
        paths = [p for p, _ in items]
        site = dict(label=label, paths=paths,
                    operands=[dict(path=p, dtype=str(a.dtype), shape=list(a.shape),
                                   placement=str(getattr(a, 'sharding', 'traced')))
                              for p, a in items])
        events.append(site)
        def receive(n, r, *arrays):
            n, r = int(n), int(r)
            prefix = f'{label}/step{n}/rank{r}'
            for path, array in zip(paths, arrays):
                key = prefix + path
                assert key not in raw, ('duplicate observation', key)
                raw[key] = np.array(array)
                metadata[key] = dict(step=n, rank=r, device=site['operands'] if r < 0 else [str(d) for d in devices[1:count+1]] if label == 'fields' else str(devices[r + 1]),
                                     path=path, label=label)
        jax.debug.callback(receive, -1 if step is None else step,
                           -1 if rank is None else rank, *(a for _, a in items))

    def rank_at(frame):
        while frame is not None:
            if (frame.f_globals.get('__name__') == 'rfx.stepping.slab_wrap'
                    and frame.f_code.co_name == 'local'):
                return frame.f_locals['rank']
            frame = frame.f_back
        return 0

    def profile(frame, event, value):
        module, name = frame.f_globals.get('__name__'), frame.f_code.co_name
        local = frame.f_locals
        if event == 'return' and value is not None:
            if ((module == 'rfx.stepping.graded_setup' and name == '_build_nu_scan')
                    or (module == 'rfx.stepping.slab_setup' and name == 'build_setup')):
                if count == 2:
                    layout = local['layout']
                    info['layout'] = {n: getattr(layout, n) for n in
                        ('nx', 'n_devices', 'ghost_width', 'nx_per_rank', 'nx_local', 'pad_x', 'owned')}
                emit('setup', dict(debye=value.invariants['debye_coeffs'],
                                   lorentz=value.invariants['lorentz_coeffs'], waves=value.src_waveforms))
            elif module == 'rfx.model.source_coefficients' and name == 'source_table' and count == 1:
                if 'cb' in local and local['cb'] is not None:
                    emit('source_cb', {'value': local['cb']})
            elif module == 'rfx.stepping.slab_setup' and name == 'slab_drive_columns' and count == 2:
                emit('source_cb', {'value': local['cb']})
            elif module == 'rfx.model.dispersive_poles' and name == 'mixed_e_component_coeffs':
                parent = frame.f_back
                if (parent.f_globals.get('__name__') == 'rfx.stepping.graded_setup'
                        and parent.f_code.co_name == '_update_e_nu_dispersive'):
                    emit('mixed.' + COMPONENTS[local['comp']], dict(zip(
                        ('ca', 'cb', 'cc_debye', 'cc_lorentz'), value)),
                        parent.f_locals['state'].step, rank_at(parent))
        elif event == 'call':
            if module == 'rfx.stepping.graded_setup' and name == '_update_e_nu_dispersive':
                emit('ade', dict(debye=local['debye'][0], lorentz=local['lorentz'][0]),
                     local['state'].step, rank_at(frame))
            elif module == 'rfx.core.drives' and name == 'inject_drives':
                emit('injection', dict(wave=local['wave_t'], nodes=local['drives'].nodes,
                                      coef=local['drives'].coef, wave_id=local['drives'].wave_id),
                     local['state'].step, rank_at(frame))

    def scan(fn, init, xs=None, *args, **kwargs):
        if (isinstance(init, dict) and 'fdtd' in init and isinstance(xs, tuple)
                and xs[0].shape == (32,)):
            seen_scans.append(dict(fields=list(init['fdtd'].ex.shape), xs=[list(a.shape) for a in xs]))
            def body(carry, x):
                result, output = fn(carry, x)
                emit('fields', {c: getattr(result['fdtd'], c) for c in COMPONENTS}, result['fdtd'].step, 0)
                return result, output
            return original_scan(body, init, xs, *args, **kwargs)
        return original_scan(fn, init, xs, *args, **kwargs)

    try:
        assert len(devices) == 3
        assert Path(rfx.__file__).resolve().is_relative_to(Path(source).resolve() / 'rfx')
        with jax.default_device(devices[1]):
            sim, steps = scene('pole_port')
            jax.lax.scan = scan
            sys.setprofile(profile)
            try:
                result = sim.run(n_steps=steps, compute_s_params=False, skip_preflight=True,
                                 devices=devices[1:3] if count == 2 else devices[1:2])
                jax.block_until_ready(result.state)
                jax.effects_barrier()
            finally:
                sys.setprofile(original_profile)
                jax.lax.scan = original_scan
            values = dict(leaves(result))
            final = {k: v for k, v in values.items() if isinstance(v, np.ndarray)}
            info['statics'] = {k: repr(v) for k, v in values.items() if k not in final}
            info['arrays'] = {k: descriptor(v) for k, v in final.items()}
            info['correspondence'] = {k: dict(expected=EXPECTED[str(count)].get(k), actual=info['arrays'].get(k),
                equal=EXPECTED[str(count)].get(k) == info['arrays'].get(k))
                for k in EXPECTED[str(count)].keys() | info['arrays'].keys()}
            from rfx.snapshots import field_sample_coords
            info['coordinates'] = {c: {a: v.tolist() for a, v in field_sample_coords(result.grid, c).items()}
                                   for c in COMPONENTS}
            info['dt'] = float(result.dt)
            port_record = result.sparam_time_records[0]
            info['port_record'] = dict(id=port_record.id, kind=port_record.kind,
                channels=list(port_record.channels), identity=port_record.identity)
            plane = result.dft_planes['ez_x_0']
            info['plane'] = {name: getattr(plane, name) for name in
                             ('component', 'axis', 'index', 'region')}
        assert len(seen_scans) == 1, seen_scans
        assert len(info['correspondence']) == 33 and all(v['equal'] for v in info['correspondence'].values()), 'final descriptor mismatch'
        for step in range(1, 33):
            for component in COMPONENTS:
                assert f'fields/step{step}/rank0.{component}' in raw
            for rank in range(count):
                assert f'ade/step{step-1}/rank{rank}.debye.alpha' in raw
                assert f'injection/step{step}/rank{rank}.wave' in raw
                for component in COMPONENTS[:3]:
                    assert f'mixed.{component}/step{step-1}/rank{rank}.cb' in raw
        for component in COMPONENTS:
            last = raw[f'fields/step32/rank0.{component}']
            if count == 2:
                layout = info['layout']
                last = last.reshape((count, layout['nx_local']) + last.shape[1:])
                last = last[:, layout['ghost_width']:-layout['ghost_width']].reshape((-1,) + last.shape[2:])[:layout['nx']]
            assert descriptor(last) == descriptor(final['.state.' + component]), ('gather mapping', component)
        info['status'] = 'complete'
    except BaseException:
        info['status'] = 'STOP'
        info['error'] = traceback.format_exc()
        raise
    finally:
        sys.setprofile(original_profile)
        jax.lax.scan = original_scan
        np.savez_compressed(str(target) + '.final.npz', **final)
        np.savez_compressed(str(target) + '.observed.npz', **raw)
        info.update(events=events, observations=metadata, scans=seen_scans,
                    observed_arrays={k: descriptor(v) for k, v in raw.items()})
        Path(str(target) + '.json').write_text(json.dumps(info, indent=2))


def scalar(value):
    """Serialize real, complex and nonfinite operands explicitly."""
    import numpy as np
    if np.iscomplexobj(value):
        return dict(real=scalar(value.real), imag=scalar(value.imag))
    v = value.item() if hasattr(value, 'item') else value
    return v if not isinstance(v, float) or np.isfinite(v) else str(v)


def comparison(a, b, coordinate=None):
    """Compute widened b-a and symmetric signed-zero float32 ULP distances."""
    import numpy as np
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    wide = np.complex128 if np.iscomplexobj(a) else np.float64
    delta = b.astype(wide) - a.astype(wide)
    finite = np.isfinite(a) & np.isfinite(b) & np.isfinite(delta)
    absdiff, denominator = np.abs(delta), np.abs(a.astype(wide))
    relative = np.zeros(a.shape, np.float64)
    np.divide(absdiff, denominator, out=relative, where=denominator != 0)
    relative[(denominator == 0) & (absdiff != 0)] = np.inf
    def witnesses(values, valid):
        selected = values[valid]
        if not selected.size:
            return dict(value=None, operands=[])
        peak = np.max(selected)
        indices = np.argwhere(valid & (values == peak))
        if len(indices) > 64:
            return dict(value=scalar(peak), indices=indices.tolist(), operands='indexed raw operand arrays', coordinates='indexed coordinate mapping')
        return dict(value=scalar(peak), operands=[dict(index=i.tolist(), a=scalar(a[tuple(i)]),
            b=scalar(b[tuple(i)]), signed_difference=scalar(delta[tuple(i)]),
            coordinate=coordinate(tuple(i)) if coordinate else None) for i in indices])
    peak_a = float(np.max(denominator[finite])) if np.any(finite) else None
    result = dict(dtype=str(a.dtype), shape=list(a.shape), unequal=int(np.count_nonzero(a != b)),
        nonfinite=[dict(index=i.tolist(), a=scalar(a[tuple(i)]), b=scalar(b[tuple(i)]))
                   for i in np.argwhere(~finite)],
        absolute=witnesses(absdiff, finite), pointwise_relative=witnesses(relative, finite),
        peak_a=peak_a)
    maxabs = result['absolute']['value']
    result['peak_relative'] = None if maxabs is None else scalar(maxabs / peak_a) if peak_a else (0. if maxabs == 0 else 'inf')
    result['ulp'] = {}
    if a.dtype in (np.dtype('float32'), np.dtype('complex64')):
        for name, x, y in (('real', a.real, b.real), ('imag', a.imag, b.imag)) if np.iscomplexobj(a) else (('real', a, b),):
            def ordered(v):
                bits = np.ascontiguousarray(v).view(np.uint32).astype(np.int64).reshape(v.shape)
                return np.where(bits & 0x80000000, 0x80000000 - (bits & 0x7fffffff), 0x80000000 + bits)
            distance = np.abs(ordered(y) - ordered(x))
            result['ulp'][name] = witnesses(distance, np.isfinite(x) & np.isfinite(y))
    return result, delta


def json_scalar(value):
    """Convert NumPy scalars to JSON-native scalars; refuse every other type."""
    import numpy as np
    if isinstance(value, np.generic):
        native = value.item()
        if type(native) in (str, int, float, bool, type(None)):
            return native
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def analyze(folder, rows):
    """Compare final arrays, all completed fields, drives and consumed ADE operands."""
    import numpy as np
    finals = [np.load(folder / f'k{k}.final.npz') for k in (1, 2)]
    observed = [np.load(folder / f'k{k}.observed.npz') for k in (1, 2)]
    deltas, report = {}, dict(final={}, fields={}, consumed={}, static={}, chronology=[])
    coords = rows[0]['coordinates']
    def spatial(component, prefix=()):
        def at(index):
            cell = (*prefix, *index)[-3:]
            return dict(component=component, cell=list(cell), metres=[coords[component][a][int(i)] for a, i in zip('xyz', cell)])
        return at
    def record(group, key, a, b, coordinate=None):
        stats, diff = comparison(a, b, coordinate)
        report[group][key] = stats
        deltas[group + '/' + key] = diff
        deltas[group + '/' + key + '/a'] = a
        deltas[group + '/' + key + '/b'] = b
        stats['operand_storage'] = 'differences.npz:' + group + '/' + key + '/{a,b}'
        return stats
    for key in finals[0].files:
        component = key.rsplit('.', 1)[-1]
        coordinate = spatial(component) if key.startswith('.state.') and component in COMPONENTS else None
        if key == '.dft_planes.ez_x_0.accumulator':
            plane = rows[0]['plane']['index']
            coordinate = lambda i: dict(frequency_Hz=scalar(finals[0]['.dft_planes.ez_x_0.freqs'][i[0]]),
                plane_axis='x', requested_plane_m=.015, plane_node_m=coords['ez']['x'][plane],
                metres=[coords['ez']['x'][plane], coords['ez']['y'][i[1]], coords['ez']['z'][i[2]]])
        if key in ('.time_series', '.sparam_time_records.0.samples'):
            def coordinate(i, key=key):
                channel = rows[0]['port_record']['channels'][i[1]] if 'sparam' in key else 'ez'
                offset = .5 if channel.startswith('I') else 1.
                return dict(step=int(i[0])+1, time_s=(float(i[0])+offset)*rows[0]['dt'],
                    column=int(i[1]), channel=channel, sample_stage='pre-injection' if channel == 'V_ref' else 'post-injection',
                    record=rows[0]['port_record'] if 'sparam' in key else 'point probe ez at (.013,.005,.007)')
        record('final', key, finals[0][key], finals[1][key], coordinate)
    layout = rows[1]['layout']
    owner = PORT[0] // layout['nx_per_rank']
    local_cell = (PORT[0] % layout['nx_per_rank'] + layout['ghost_width'], *PORT[1:])
    def global_field(a):
        shaped = a.reshape((2, layout['nx_local']) + a.shape[1:])
        return shaped[:, layout['ghost_width']:-layout['ghost_width']].reshape((-1,) + a.shape[1:])[:layout['nx']]
    def port_value(a, many, packed=False):
        if not many:
            return np.asarray(a[(...,) + PORT]) if a.ndim >= 3 else np.asarray(a)
        if a.ndim == 3:
            return np.asarray(a.reshape((2, layout['nx_local']) + a.shape[1:])[(owner,) + local_cell])
        if a.ndim == 4:
            return np.asarray(a.reshape((2, -1) + a.shape[1:])[(owner, slice(None)) + local_cell])
        return np.asarray(a)
    near = np.zeros(finals[0]['.state.ex'].shape, bool)
    near[tuple(slice(max(0, p-1), min(n, p+2)) for p, n in zip(PORT, near.shape))] = True
    for component in COMPONENTS:
        series = []
        for step in range(1, 33):
            a = observed[0][f'fields/step{step}/rank0.{component}']
            b = global_field(observed[1][f'fields/step{step}/rank0.{component}'])
            stats = record('fields', f'{component}/{step}', a, b, spatial(component))
            stats['port'] = dict(a=scalar(a[PORT]), b=scalar(b[PORT]), signed_difference=scalar(float(b[PORT])-float(a[PORT])))
            for region, mask in (('neighborhood', near), ('outside', ~near)):
                cells = np.argwhere(mask)
                stats[region] = comparison(a[mask], b[mask], lambda i: spatial(component)(tuple(cells[i[0]])))[0]
                storage = f'fields/{component}/{step}/{region}'
                deltas[storage + '/a'], deltas[storage + '/b'] = a[mask], b[mask]
                deltas[storage + '/cells'] = cells
                stats[region]['operand_storage'] = 'differences.npz:' + storage + '/{a,b,cells}'
            series.append(stats['absolute']['value'])
        report['fields'][component + '/series'] = dict(max_absolute=series,
            first_unequal_step=next((n+1 for n in range(32) if report['fields'][f'{component}/{n+1}']['unequal']), None),
            last=series[-1], record_peak=max(series),
            increases=[n+1 for n in range(1,32) if series[n] > series[n-1]],
            decreases=[n+1 for n in range(1,32) if series[n] < series[n-1]])
    for path in [p.removeprefix('setup/step-1/rank-1') for p in observed[0].files if p.startswith('setup/step-1/rank-1')]:
        a, b = (o['setup/step-1/rank-1' + path] for o in observed)
        if path == '.waves':
            a, b = a[:, 0], b[:, owner]
        else:
            a, b = port_value(a, False), port_value(b, True)
        stats = record('static', path, a, b)
        stats['port_cell'] = list(PORT)
        stats['port_coordinates'] = {c: spatial(c)(PORT) for c in COMPONENTS[:3]}
    ca = observed[0]['source_cb/step-1/rank-1.value']
    cb = observed[1]['source_cb/step-1/rank-1.value'][owner, 0]
    record('static', 'source_cb', np.asarray(ca).reshape(()), np.asarray(cb).reshape(()))
    for step in range(32):
        for label in ('ade', 'mixed.ex', 'mixed.ey', 'mixed.ez'):
            prefix = f'{label}/step{step}/rank0'
            paths = [p.removeprefix(prefix) for p in observed[0].files if p.startswith(prefix + '.')]
            for path in paths:
                a = observed[0][prefix + path]
                b = observed[1][f'{label}/step{step}/rank{owner}' + path]
                a, b = port_value(a, False), np.asarray(b[(...,) + local_cell])
                stats = record('consumed', f'{step+1}/{label}{path}', a, b)
                stats.update(port_cell=list(PORT), owner=owner, local_cell=list(local_cell),
                    component=COMPONENTS[int(path.rsplit('.',1)[-1])] if path.rsplit('.',1)[-1].isdigit() else label.removeprefix('mixed.') if label.startswith('mixed.') else 'shared electric components',
                    coefficient_time_step=step+1, operand_path=path,
                    port_coordinates={c: spatial(c)(PORT) for c in COMPONENTS[:3]})
        a = observed[0][f'injection/step{step+1}/rank0.wave']
        b = observed[1][f'injection/step{step+1}/rank{owner}.wave']
        record('consumed', f'{step+1}/drive', a, b,
               lambda i: dict(step=step+1, source_time_s=step*rows[0]['dt'], port_cell=list(PORT), component='ez'))
    static_order = ['source_cb', *[p for p in report['static'] if p != 'source_cb']]
    report['first_static_difference'] = next((p for p in static_order if report['static'][p]['unequal']), None)
    for step in range(1,33):
        for name in [p for p in report['consumed'] if p.startswith(f'{step}/')]:
            if report['consumed'][name]['unequal']:
                report['chronology'].append(dict(step=step, phase='ADE before injection' if not name.endswith('/drive') else 'source injection', array=name))
        for component in COMPONENTS:
            if report['fields'][f'{component}/{step}']['unequal']:
                report['chronology'].append(dict(step=step, phase='completed outer field step', array=component))
    report['first_step_difference'] = next(iter(report['chronology']), None)
    report['mapping'] = dict(layout=layout, owner=owner, local_port_cell=local_cell,
        static_order=static_order, field_coordinates=coords, port_record=rows[0]['port_record'], plane=rows[0]['plane'])
    np.savez_compressed(folder / 'differences.npz', **deltas)
    (folder / 'comparisons.json').write_text(json.dumps(report, indent=2, allow_nan=False, default=json_scalar))
    return report


def test_base_pole_diagnostic():
    """Archive only the declared BASE and stop before any subsequent run on failure."""
    root = Path(__file__).resolve().parents[3]
    base_identity = os.environ['RFX_COMPARISON_BASE']
    assert subprocess.check_output(['git', 'rev-parse', base_identity + '^{commit}'], cwd=root, text=True).strip() == base_identity
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD^'], cwd=root, text=True).strip() == base_identity
    folder = root / '.pytest_cache/base-pole-diagnostic-20261130/payload'
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'diagnostic.py').write_bytes(Path(__file__).read_bytes())
    archive = folder / 'base-rfx.tar'
    with archive.open('wb') as output:
        subprocess.run(['git', 'archive', base_identity, 'rfx'], stdout=output, check=True, cwd=root)
    source = folder / 'base'
    source.mkdir()
    with tarfile.open(archive) as stream:
        stream.extractall(source, filter='data')
    env = dict(os.environ, JAX_PLATFORMS='cpu', XLA_FLAGS='--xla_force_host_platform_device_count=3')
    identity = dict(base=base_identity, head=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                    base_rfx_tree=subprocess.check_output(['git','rev-parse',base_identity+':rfx'], text=True).strip(),
                    environment={k: env[k] for k in ('JAX_PLATFORMS','XLA_FLAGS')}, children=[])
    rows = []
    for count in (1, 2):
        argv = [sys.executable, str(Path(__file__).resolve()), str(count), str(folder / f'k{count}'), str(source)]
        identity['children'].append(dict(argv=argv))
        (folder / 'identity.json').write_text(json.dumps(identity, indent=2))
        run = subprocess.run(argv, cwd=folder, env=env, capture_output=True, text=True)
        (folder / f'k{count}.stdout.log').write_text(run.stdout)
        (folder / f'k{count}.stderr.log').write_text(run.stderr)
        identity['children'][-1]['rc'] = run.returncode
        (folder / 'identity.json').write_text(json.dumps(identity, indent=2))
        assert run.returncode == 0, run.stdout + run.stderr
        rows.append(json.loads((folder / f'k{count}.json').read_text()))
        assert rows[-1]['status'] == 'complete'
    report = analyze(folder, rows)
    (folder / 'hashes.json').write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.iterdir() if p.is_file()}, indent=2))
    print(json.dumps(dict(correspondences=[len(r['correspondence']) for r in rows],
        first_static_difference=report['first_static_difference'], first_step_difference=report['first_step_difference'])), file=sys.stderr)


if __name__ == '__main__':
    child(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
