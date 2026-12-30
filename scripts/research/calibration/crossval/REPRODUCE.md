# Reproducing the rfx, openEMS and Palace runs

```bash
git clone -b research/calibration-inverse https://github.com/bk-squared/rfx.git
cd rfx && pip install -e .
cd scripts/research/calibration/crossval
```

The clone holds rfx as of July 2026, the version these scripts were written for.
Keep JAX in single precision (do not set `JAX_ENABLE_X64`). To see the stored
curves without running a solver:

```bash
python plot_3solver_s11.py
```

## rfx

```bash
python rfx_patch_xband_canonical_frame.py --mode s11               # S11, 7-12 GHz
python rfx_patch_xband_canonical_frame.py --mode shielded-harminv  # shielded resonance
```

Results go to `out_canonical_frame/`. The default cell is 197 µm; a GPU is
advisable.

## openEMS

Version 0.0.35 with its Python bindings.

```bash
python openems_patch_inset_xband.py --inset-mm 2.4 --margin-y 10             # S11
python openems_patch_inset_xband.py --inset-mm 2.4 --margin-y 10 --shielded  # shielded resonance
```

Results go to `out_xband/`. In the shielded run only the printed resonances are
meaningful, since S11 is not defined in a closed box.

## Palace

Version 0.16.0.

```bash
cd palace_patch
pip install gmsh
python mesh_patch.py
palace -np 16 patch_s11.json                     # driven S11, 8-12 GHz
palace -np 16 patch_eigen_shielded.json          # July's box, one face open: 9.199 GHz
palace -np 16 patch_eigen_shielded_closed.json   # box closed: 9.229 GHz
```

Results go to `postpro/`. The S11 on record was computed with `LossTan` 0.001;
the configuration here has 0.
