"""Isolated two-device matrix worker; environment is set by the parent."""
import json
import sys
import traceback

import jax

from .builders import BUILDERS
from .execution import execute
from .generation import generate


def main():
    platform = sys.argv[1] if len(sys.argv) > 1 else 'cpu'
    devices = jax.local_devices()
    assert jax.process_count() == 1
    assert len(devices) >= 2 and all(d.platform == platform for d in devices)
    if platform == 'cpu':
        assert len(devices) == 2
    cells = {cell.id: cell for cell in generate(BUILDERS)}
    for line in sys.stdin:
        try:
            request = json.loads(line)
            report = execute(cells[request['cell']])
            report['platform'] = devices[0].platform
            print(json.dumps(report), flush=True)
        except Exception:
            print(json.dumps({'worker_error': traceback.format_exc()}), flush=True)


if __name__ == '__main__':
    main()
