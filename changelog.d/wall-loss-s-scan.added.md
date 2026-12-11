The one-device lumped/wire S-matrix scan (`run(compute_s_params=True)`, uniform and graded meshes) now admits `add_wall_loss(...)`, so S from a model with lossy PEC solids or faces carries their conductor loss instead of being refused.
Rs stays frozen at `f0`: each result carrying S states it in a `wall_loss_band_centre_rs` diagnostic (f0, and √(f0/f) at the read band's ends).
A PEC-slab cavity read through a wire port's S11 gives its unloaded Q within 0.2 % of the closed form on three meshes. The scan with `devices=` still refuses wall loss.
