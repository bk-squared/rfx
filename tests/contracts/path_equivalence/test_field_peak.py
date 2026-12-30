"""Field-scale comparison without solver runs (2026-10-06 decision)."""
import numpy as np

from .comparison import compare
from .execution import _tree


def check(a, b, name, kind, *, paired_impedance=None):
    report = dict(failures=[], measurements=[])
    _tree(a, b, name, kind, report, paired_impedance=paired_impedance)
    return report


def test_large_e_does_not_hide_flux_or_ntff_h_error():
    a = dict(e1_dft=np.array([1e9]), e2_dft=np.array([1.]),
             h1_dft=np.array([1e-8]), h2_dft=np.array([1e-8]))
    b = dict(a, h2_dft=np.array([1.05e-8]))
    report = check(a, b, 'flux_monitors.surface', 'accumulated')
    assert len(report['failures']) == 1
    assert 'h2_dft:' in report['failures'][0]
    face_a = np.array([[[[1e9, 1., 1e-8, 1e-8]]]], dtype=np.complex64)
    face_b = face_a.copy()
    face_b[..., 3] *= 1.05
    report = check(dict(x_lo=face_a), dict(x_lo=face_b), 'ntff_data', 'accumulated')
    assert len(report['failures']) == 1
    assert 'x_lo.H:' in report['failures'][0]
    compare(face_a, face_b, record='old-mixed-face', kind='accumulated', measurements=[])
