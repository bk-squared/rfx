import sys

import jax
import jaxlib
import numpy

print("python", sys.version.split()[0], "jax", jax.__version__, "jaxlib", jaxlib.__version__, "numpy", numpy.__version__)
mode = sys.argv[1]
if mode not in {"supported", "newest"}:
    raise SystemExit(f"Unknown JAX install mode: {mode!r}")
if mode == "supported" and (
    sys.version_info[:2] != (3, 12) or (jax.__version__, jaxlib.__version__) != ("0.11.1", "0.11.1")
):
    raise SystemExit("Expected the Python 3.12 supported JAX and jaxlib pair 0.11.1")
