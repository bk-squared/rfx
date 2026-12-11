"""Run only on the pinned parent: two fresh-process field captures per fixture."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

PARENT = 'bb8656f6c94ab1e44ada0e17a8229d1559c7ac0d'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', choices=['uniform.1', 'uniform.2', 'graded.1', 'graded.2'])
    args = parser.parse_args()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if revision != PARENT:
        parser.error('capture is permitted only on the pinned parent, never on head')
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        parser.error('the parent worktree must be clean')
    flags = os.environ.get('XLA_FLAGS', '')
    device_flag = '--xla_force_host_platform_device_count'
    if device_flag not in flags and (not flags.strip() or flags.lstrip().startswith('--')):
        os.environ['XLA_FLAGS'] = f'{flags} {device_flag}=2'.strip()
    os.environ['JAX_ENABLE_X64'] = 'false'
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker is None:
        for name in ('uniform', 'graded'):
            for replica in (1, 2):
                subprocess.run([sys.executable, __file__, '--fixture', str(args.fixture.resolve()),
                                '--output', str(args.output.resolve()), '--worker', f'{name}.{replica}'], check=True)
        return
    sys.path.insert(0, os.getcwd())
    spec = importlib.util.spec_from_file_location('small_loss_fixture', args.fixture)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import numpy as np
    name, replica = args.worker.split('.')
    module._check_comparator()
    snapshot = module._lossless_snapshot(name == 'graded')
    destination = args.output / f'{args.worker}.npz'
    if destination.exists():
        parser.error('capture already exists; preserve it')
    np.savez(destination, **snapshot)
    metadata = dict(provenance=module._provenance(), digest=module._digest(snapshot))
    (args.output / f'{args.worker}.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if replica == '2':
        first_metadata = json.loads((args.output / f'{name}.1.json').read_text())
        if first_metadata != metadata:
            parser.error('the two parent processes have different inputs, provenance or output words')
        with np.load(args.output / f'{name}.1.npz') as first:
            module._assert_bytes(snapshot, first)
        (args.output / f'{name}.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
