set -euo pipefail
head=$(git rev-parse HEAD)
echo "Checked out $head for release ${RELEASE_SHA:?}"
test "$head" = "$RELEASE_SHA"
test "$head" = "$GITHUB_SHA"
bash scripts/ci/cap_xla_cpu.sh
extras=dev,cad
if [[ "$GITHUB_JOB" == docs-blocks ]]; then extras+=,visualization; fi
python -m pip install -e ".[$extras]"
python scripts/ci/record_jax.py supported
python -m pip check
