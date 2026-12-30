# X-band inset-fed patch: campaign data of rfx, openEMS and Palace

Scripts, configurations and raw results behind the four-solver patch comparison
in Sec. III-A of *"rfx: An End-to-End Differentiable 3-D FDTD Simulator for RF
and Microwave Engineering"* (IEEE T-MTT). The geometry, the protocol and the
results of all four solvers are in the
[four-solver record](https://github.com/bk-squared/rfx/blob/main/docs/crossval/patch_xband_4solver.md);
`REPRODUCE.md` gives the commands.

The files are those of July 2026. This branch was removed in a clean-up in
November 2026 and put back in December 2026 with the changes listed at the end.

## Correction, December 2026

July's Palace configuration left one face of the shielded box open, the face
under the feed's end. Palace read 9.199 GHz; with the box closed it reads
9.229 GHz on the same mesh and 9.269 GHz on the finest of three. July's
configuration and output are kept here as they were run, beside the closed
configuration. See `palace_patch/README.md`.

## Results

| Quantity | File |
|---|---|
| rfx, shielded resonance, 9.131 GHz | `evidence/rfx_cf_shielded-harminv_dx197um.json` |
| openEMS, shielded resonance, 9.194 GHz | printed at run time; see the note below |
| Palace, shielded resonance, box open as in July, 9.199 GHz | `evidence/palace_eig_shielded.csv` |
| rfx, S11, dip at 9.250 GHz | `evidence/rfx_cf_s11_dx197um.json` |
| openEMS, S11, dip at 9.2625 GHz | `evidence/openems_xband_inset_2.4mm.json` |
| Palace, S11, dip at 9.05 GHz | `evidence/palace_port-S.csv` |

- **openEMS, shielded.** The 9.194 GHz comes from the ring-down of the port
  voltage and was printed by the run. The stored
  `evidence/openems_xband_inset_2.4mm_shielded.json` holds a different quantity,
  a voltage ratio in a closed box, whose minimum lies near 9.77 GHz.
- **rfx at 98.5 µm.** `evidence/rfx_cf_s11_dx98um.json` exceeds |S11| = 1 (1.358)
  and is not used in any comparison.
- **Dip depth** is not comparable between solvers with different ports or losses.
- `verdicts.json` lists the hypotheses tested during the campaign, with the
  numbers and the files that decided them. The remaining files in `evidence/`
  belong to its rows.

## Scripts

| Script | Role |
|---|---|
| `rfx_patch_xband_canonical_frame.py` | rfx: S11 and shielded resonance |
| `openems_patch_inset_xband.py` | openEMS: S11 and shielded resonance |
| `palace_patch/` | Palace: mesh generator and configurations |
| `plot_3solver_s11.py` | overlays the three S11 curves |
| `rfx_patch_inset_xband.py`, `rfx_inset_harminv.py`, `rfx_inset_drive_probe.py` | earlier rfx model, superseded; kept for the rows of `verdicts.json` that cite it |

## Changes from the July branch

- The CST result files are not included at present.
- Trials on other patches (2.1 and 2.4 GHz) and the material-calibration code
  are left out; the comparison does not use them.
- `verdicts.json` holds the X-band rows of the three solvers.
- `REPRODUCE.md` is a new English text with the same commands. Notes for use
  inside the lab were removed.
- The plot script names the Palace curve by its port.
- The numerical results in `evidence/` are unchanged.
