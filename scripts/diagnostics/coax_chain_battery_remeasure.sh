#!/bin/sh
set -eu
out=${1:?usage: coax_chain_battery_remeasure.sh OUTPUT_DIRECTORY [RUN_ID]}
run_id=${2:-$(basename "$out")}
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo"
export JAX_PLATFORMS=cpu
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
python=${PYTHON:-/tmp/c20-venv/bin/python}
driver=scripts/diagnostics/coax_chain_battery_measure.py
run() { "$python" "$driver" --out "$out" --run-id "$run_id" "$@"; }
run --layout-only
run --stage pilot --rung 4
for rung in 4 6 9; do
    for dut in bead thru short open r25 r100; do
        run --stage solve --rung "$rung" --dut "$dut"
    done
done
for dut in bead thru short open r25 r100; do
    run --stage solve --rung 9 --dut "$dut" --record-units 24 --tag double
done
run --stage identity --rung 4
run --stage adfd-twoport --rung 4
run --stage adfd-oneport --rung 4
run --stage plane --rung 6
run --assemble --fixture-out tests/fixtures/coax_chain_battery/fixture.json
