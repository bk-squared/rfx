### Added — subpixel smoothing for materials with Debye or Lorentz poles (#PR)

- Use `subpixel_smoothing=True` in `run()` or `forward()` for off-grid layers with fixed scalar poles, including
  `constant_loss_tangent` laminates, on one uniform or graded float32 Yee mesh.
- For a four-pole laminate at 8–12 GHz with both faces 0.4 cell off a mesh plane, the largest absolute error in
  complex reflection or transmission fell from 0.2002 to 0.0257 at 1 mm, from 0.0956 to 0.0064 at 0.5 mm and
  from 0.0465 to 0.0016 at 0.25 mm, the larger of the uniform and the graded mesh.
- With smoothing, the Courant check reads the smoothed edges and faces, and a current-moment monitor must cover every
  edge that holds part of a body, also without poles. Echo estimates include shifted poles and in-band conductivity.
- Keep inputs concrete and at least one physical cell centre in each visible pole material. End Lorentz
  and Drude bodies at the domain face. Strong loss, pole mixtures and damping have limits on cut edges.
