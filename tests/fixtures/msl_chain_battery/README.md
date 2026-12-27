# msl_chain_battery — what is in `fixture.json`

One artifact. The
reduced v2.0 battery for the microstrip family, run against
`Simulation.compute_msl_s_matrix` with `mode="laplace"` ports and the RAW S that
`enforce_passivity=False` returns, referred to the feed planes.

The board's sheets end where they are drawn. At each cell size (100, 50 and 25 µm) the x and y
cells come from `rfx.mesh_edges.edge_aware_profiles` (non-uniform, graded) under
`snap="strict"`, with the last metal node 0.35 cell inside each drawn free
edge. The driver asserts, before any step, that the trace, the stub's width and
its open end follow from these nodes within 1 nm, that the stub joins the trace
over its whole width, and that the port planes and probe ladders are the
declared ones. The thru is built on the notch's cells.

The records state every free edge 0.35 cell past its last metal node. The size
report has since stated it by the shape of the cells (#3678): 0.375 cell at the
strip's sides and 0.354 at the stub's end on the 100 µm mesh, so the same board
now reads 604.4 µm across the strip instead of 600 µm. The nodes, the metal and
the solved S are the same. `board_differences` compares these edges within 0.05
cell and every other recorded value within rounding.

The measurement is `tests/_msl_chain_battery.py`: one stage
per cluster job, each writing its own JSON, and `--assemble` joining them into
this file. Every solve record has the same drive and record length (40 source
periods); the assembler refuses records that differ. Each entry's `provenance`
names the commit and run it was measured at.

Two tests read this file. The 100 µm drift lock,
`tests/locks/test_msl_chain_battery_drift.py`, solves that mesh again on a GPU
and holds it to the stored S.
`tests/unit/sparams/test_msl_chain_battery_board.py` builds the same board in CI
and compares it with the record without a solve. No CI test judges the ladder, the 50 and 25 µm
entries or the 25 µm column power. The tolerances are the v2.0 bar, carried in the fixture's `bar`
block.

## Top-level keys

| key | what it holds |
|---|---|
| `board` | the declared board, in metres: substrate, trace, stub, margins, band |
| `bar` | the v2.0 numbers each comparison is judged against |
| `battery_drive` | the drive and record length every solve shares, and where each was chosen from |
| `solves` | one entry per (device, cell size): complex S, the curves, the realized geometry the driver asserted before solving, the verbatim preflight text, every warning, the per-bin settling and reliability (`settling_db`, `reliable`, `sigma_max_excess`, `beta_railed`), wall time and peak memory |
| `ladder` | the three cell sizes side by side: notch frequency, its successive differences and their ratio, dB distance to the finest rung inside and outside the notch core, the thru's reflection floor, max column power, median `Re(Z0)`, and per-rung booleans against the bar |
| `identity` | the no-op `eps_override` call against the plain call at 100 µm |
| `adfd` | reverse-mode AD against a float64-loss central finite difference at 100 µm, with the comparator's ULP span recorded before its verdict |
| `plane` | two runs at 50 µm differing only in `n_probe_offset`: their magnitudes, and the rotation of `angle(S11)` and `angle(S21)` against 0 (S is at the feed planes, which the probe ladder does not move), with the probe-plane value `2 beta Delta` beside it as context and `|S21|` at each largest rotation's bin |
| `pilot` | the 20-period drive comparison the battery's drive was chosen from |
| `referee_context` | committed openEMS / Palace / rfx notch records on a DIFFERENT board (254 µm against this battery's 300 µm substrate). Context; nothing is compared against them |

## Analytic notch references

Each notch entry carries the quarter-wave closed form at the declared size
(`f_notch_analytic_hz`), at the realized size (`f_notch_analytic_realized_hz`),
at the solved sheet size (`f_notch_analytic_solved_hz`), and with the stub
length taken from the trace's centreline (`f_notch_analytic_centreline_hz`). The
records count a free edge 0.35 cell past its last node, which is where it is
drawn, so the first three agree. None
includes the open-end extension, so none is the physical notch; they place the
notch and do not grade it.

## No verdict sentence lives here

The fixture holds measurements and the pre-declared thresholds beside them,
plus a boolean per comparison. What the numbers mean is written where a person
signs it, not in the artifact.
