import sys, json
import numpy as np
from rfx import Simulation, Box

C0 = 299792458.0
DZ = 1e-3
L_MIN = 141
F = np.linspace(1.5e9, 4.5e9, 11)


def short_sim():
    sim = Simulation(freq_max=4.5e9, domain=(.024, .024, (L_MIN + 6) * DZ), dx=DZ,
                     boundary='cpml', cpml_layers=8, snap='declared')
    short = Box((0., 0., 3 * DZ), (.024, .024, 4 * DZ))
    sim.add(short, material='pec')
    sim.add_coaxial_port((.012, .012, 4 * DZ), face='top', pin_length=DZ, pin_radius=1e-3,
                         outer_radius=6e-3, freq_min=1.5e9, layout_tolerance=1e-3, terminates=short)
    return sim


def calc_sim():
    sim = Simulation(freq_max=4.5e9, domain=(.024, .024, (L_MIN + 6) * DZ), dx=DZ,
                     boundary='cpml', cpml_layers=8, snap='declared')
    sim.add_coaxial_port((.012, .012, 4 * DZ), face='top', pin_length=0., pin_radius=1e-3,
                         outer_radius=6e-3, freq_min=1.5e9, layout_tolerance=1e-3)
    return sim


def test_diag_short_1mm():
  out = {}
  for steps in (4300, 8600, 17200):
      run = short_sim().run(n_steps=steps, s_param_freqs=F, skip_preflight=True)
      s_run = np.asarray(run.s_params).reshape(-1)
      c = calc_sim().compute_coaxial_line_reflection(termination='short', n_steps=steps, freqs=F,
                                                     layout_tolerance=1e-3)
      dt = 0.99 * DZ / (C0 * np.sqrt(3.0))
      by = 2 / DZ * np.arcsin(np.sqrt(2.1) * DZ / (C0 * dt) * np.sin(np.pi * F * dt))
      g = np.asarray(c.gamma)
      rec = dict(run_abs_err=(abs(s_run) - 1).tolist(), calc_abs_err=(abs(np.asarray(c.s11).reshape(-1)) - 1).tolist(),
                 re_gamma=g.real.tolist(), im_gamma_minus_beta_yee=(g.imag - by).tolist(),
                 recurrence_residual=np.asarray(c.recurrence_residual).tolist(),
                 fit_residual=np.asarray(c.fit_residual).tolist(), settling_db=c.settling_db, status=c.status)
      out[steps] = rec
      print('STEPS', steps, json.dumps(rec), flush=True)
      print('steps', steps, 'run max', np.max(abs(abs(s_run) - 1)), 'calc max',
            np.max(abs(abs(np.asarray(c.s11)) - 1)), 'settling', c.settling_db, file=sys.stderr, flush=True)
  print('ALL', json.dumps(out))
