#!/bin/sh
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo"
export JAX_PLATFORMS=cpu
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
python=${PYTHON:-/tmp/c20-venv/bin/python}
driver=scripts/diagnostics/coax_chain_battery_measure.py
mode=solve
if [ "${1:-}" = assemble ]; then mode=assemble; shift; fi
if [ "${1:-}" = --layout-only ]; then exec "$python" "$driver" --layout-only; fi
out=
dut=
rung=
run_id=
fixture=tests/fixtures/coax_chain_battery/fixture.json
stored=$fixture
while [ "$#" -gt 0 ]; do
    case "$1" in
        --out) out=$2; shift 2 ;;
        --dut) dut=$2; shift 2 ;;
        --rung) rung=$2; shift 2 ;;
        --run-id) run_id=$2; shift 2 ;;
        --fixture-out) fixture=$2; shift 2 ;;
        --stored-fixture) stored=$2; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ -n "$out" ] || { echo "--out DIRECTORY is required" >&2; exit 2; }
if [ "$mode" = assemble ]; then
    [ -z "$dut$rung" ] || { echo "assemble takes no DUT or rung" >&2; exit 2; }
    exec "$python" "$driver" --assemble --out "$out" --stored-fixture "$stored" --fixture-out "$fixture"
fi
case "$dut" in thru|bead) ;; *) echo "--dut thru|bead is required" >&2; exit 2 ;; esac
case "$rung" in 4|6|9) ;; *) echo "--rung 4|6|9 is required" >&2; exit 2 ;; esac
exec "$python" "$driver" --stage solve --dut "$dut" --rung "$rung" --out "$out" --run-id "${run_id:-$(basename "$out")}"
