set -euo pipefail
head=$(git rev-parse HEAD)
echo "Checked out $head for release ${RELEASE_SHA:?}"
test "$head" = "$RELEASE_SHA"
test "$head" = "$GITHUB_SHA"
bash scripts/ci/cap_xla_cpu.sh
extras=dev,cad
if [[ "$GITHUB_JOB" == docs-blocks ]]; then extras+=,visualization; fi
python -m pip install -e ".[$extras]"
python - <<'PY'
import sys
import jax
import jaxlib
import numpy

print("python", sys.version.split()[0], "jax", jax.__version__, "jaxlib", jaxlib.__version__, "numpy", numpy.__version__)
if sys.version_info[:2] != (3, 12) or (jax.__version__, jaxlib.__version__) != ("0.11.1", "0.11.1"):
    raise SystemExit("Expected the Python 3.12 supported JAX and jaxlib pair 0.11.1")
PY
python -m pip check
