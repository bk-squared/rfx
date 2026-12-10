"""The coaxial line's open end is passive and settled.

An open-circuited lossless coaxial line reflects what it receives and no more,
|Gamma| <= 1, and once the line has rung down its reflection no longer changes
when the record is lengthened. The one-port lane as shipped before issue 1218
absorbed on z only, which left the line inside a closed PEC can: the field
leaving the open end was held between the shell and the can's walls and coupled
back, so the open read |Gamma| above 1 and moved with the record. Absorbing on
all three axes puts the line in open space.

The C20-admitted scene is the chain battery's PTFE-filled SMA line at four
annulus cells (0.355 mm cells), on an 8 x 8 x 35 mm board. The declared band
is 4--20 GHz, below the 25.1686 GHz TE11 cutoff; all 81 read bins (4--12 GHz)
are inside it. The realized cap-to-reference line is 94 cells, above L_min =
91 cells. Twelve and 24 traversals give 3100 and 6100 steps. The unchanged
bars are max |Gamma| <= 1.02 on both records and a largest per-bin magnitude
shift below 0.0259 (one tenth of the 2 dB magnitude gate at |Gamma| = 1).

CPU re-sweep after C20 (Mac Studio, JAX CPU, float32), with the same driver,
read bins and bars; z-only is forced inside run_reflection_record:

  board mm  band GHz  traversals  steps        xyz peaks          shift     z-only peaks       shift
  8/8/35    4--20     12/24       3100/6100    0.999889/0.999828   0.000531  1.008758/1.037491  0.046527
  8/8/32    4--18     12/24       2800/5600    0.999896/0.999707   0.000950  1.008831/1.034168  0.047813
  8/8/40    2--20      6/12       1800/3500    1.028867/0.999980   0.031260  1.026321/1.005762  0.032809

The 40 mm short-record scene fails even with xyz absorption and is rejected.
The chosen 35 mm scene passes xyz and fails z-only on both the long-record
peak and the shift, with margins 0.017491 and 0.020634 respectively. Its
measured two-record wall times were 136 s (xyz) and 175 s (z-only), with other
CPU checks running concurrently. The final pytest took 228 s (xyz) and
175 s (z-only). A further 7 x 7 x 32 mm pair at 4--18 GHz was interrupted
after the chosen scene was confirmed; it has no completed pair measurement.
These are record-invariance regression
measurements; a passing pole-tail witness is not asserted by this oracle.

Admission-only sweep at freq_min = 4 GHz (additional cells needed; '-' means
admitted, not solved):

  freq_max GHz    board z mm: 25   28   30   32   35   36
  12.1                        35   27   21   15    7    4
  14 / 16                     27   19   13    7    -    -
  18                          20   12    6    -    -    -
  20                          25   17   11    5    -    -
  22                          35   27   21   15    7    4

At the default lower band edge, 35 mm at 2--20 GHz needs one more cell;
30/32 mm at 2.4--24 GHz need 56/50 more cells. The refused 30 mm/24 GHz
scene was also tried at 6/12 traversals, with the same admission failure.
Raising the lower band edge to 4 GHz admits the chosen 35 mm scene without
moving any read bin or loosening the layout tolerance. The live step counts
are asserted before solving so a later board change cannot silently replace
this defect-sensitive case. Lane: unmarked, before merge.
"""
from __future__ import annotations

import numpy as np

from tests import _chain_battery_drift as drift

DRIVER = "scripts/diagnostics/coax_chain_battery_measure.py"
RUNG = 4
BOARD_M = (0.008, 0.008, 0.035)
RECORD_UNITS = (12.0, 24.0)
RECORD_STEPS = (3100, 6100)
MAX_ABS_GAMMA = 1.02
DOUBLING_SHIFT_MAX = (10 ** (2.0 / 20.0) - 1.0) / 10.0


def test_the_open_end_is_passive_and_settled(monkeypatch):
    driver = drift.load_driver(DRIVER)
    monkeypatch.setattr(driver, "FREQ_MAX", 20e9)
    gammas = {}
    for units, want_steps in zip(RECORD_UNITS, RECORD_STEPS):
        sim = driver.build_sim(RUNG, "open", domain=BOARD_M)
        sim._coaxial_ports[0] = sim._coaxial_ports[0]._replace(freq_min=4e9)
        n_steps = driver.record_steps(sim._build_grid(), units)
        assert n_steps == want_steps, (
            f"{units:g} traversals of this board are {n_steps} steps today, "
            f"{want_steps} when the configuration was chosen: the board moved")
        res = driver.solve_one_port(sim, "open", n_steps=n_steps)
        g = np.asarray(res.s11)
        assert np.all(np.isfinite(g)), f"the {units:g}-traversal record is not finite"
        gammas[units] = g

    freqs = np.asarray(res.freqs, dtype=float)
    for units, g in gammas.items():
        k = int(np.argmax(np.abs(g)))
        assert np.abs(g[k]) <= MAX_ABS_GAMMA, (
            f"the open end reflects |Gamma| = {np.abs(g[k]):.5f} at {freqs[k] / 1e9:.2f} GHz "
            f"on the {units:g}-traversal record, above {MAX_ABS_GAMMA}: a lossless open "
            "returned more than it received")
    d = np.abs(np.abs(gammas[RECORD_UNITS[1]]) - np.abs(gammas[RECORD_UNITS[0]]))
    k = int(np.argmax(d))
    assert d[k] < DOUBLING_SHIFT_MAX, (
        f"doubling the record moved |Gamma| by {d[k]:.5f} at {freqs[k] / 1e9:.2f} GHz "
        f"(bound {DOUBLING_SHIFT_MAX:.5f}): the reflection had not settled")
