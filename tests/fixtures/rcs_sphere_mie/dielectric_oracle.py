"""Float64 nonmagnetic dielectric Mie series, independent of rfx.

S1,S2 and m use Bohren-Huffman exp(-iwt), h^(1) outgoing convention.
The BH field is i S exp(ikr)/(kr); conjugation gives F=-i conj(S)/k
for exp(+jwt). Incident propagation to centre c contributes exp(-ik k_hat.c)
and outgoing translation contributes exp(+ik s_hat.c). Referencing both
fields at x0 therefore gives exp(+ik (s_hat-k_hat).(c-x0)). Translating
only the sphere by d multiplies F by exp(+ik (s_hat-k_hat).d).
"""

import numpy as np
from scipy.special import spherical_jn, spherical_yn


def coefficients(x, m, n_max=None):
    """BH a_n,b_n for relative refractive index m and size x=ka."""
    if n_max is None:
        n_max = int(np.ceil(x + 4 * x ** (1 / 3) + 2)) + 10
    n = np.arange(1, n_max + 1)
    j, dj = spherical_jn(n, x), spherical_jn(n, x, True)
    y, dy = spherical_yn(n, x), spherical_yn(n, x, True)
    jm, djm = spherical_jn(n, m * x), spherical_jn(n, m * x, True)
    psi, dp = x * j, j + x * dj
    pm, dpm = m * x * jm, jm + m * x * djm
    xi, dxi = x * (j + 1j * y), j + 1j * y + x * (dj + 1j * dy)
    a = (m * pm * dp - psi * dpm) / (m * pm * dxi - xi * dpm)
    b = (pm * dp - m * psi * dpm) / (pm * dxi - m * xi * dpm)
    return a, b


def mie_S1_S2(x, m, angle, n_max=None):
    """Complex BH amplitudes, broadcasting over scattering angles."""
    a, b = coefficients(x, m, n_max)
    u = np.cos(np.asarray(angle, dtype=np.float64))
    previous, current = np.zeros_like(u), np.ones_like(u)
    s1 = np.zeros_like(u, dtype=np.complex128)
    s2 = s1.copy()
    for n, (an, bn) in enumerate(zip(a, b), 1):
        tau = n * u * current - (n + 1) * previous
        factor = (2 * n + 1) / (n * (n + 1))
        s1 += factor * (an * current + bn * tau)
        s2 += factor * (an * tau + bn * current)
        previous, current = current, ((2 * n + 1) * u * current - (n + 1) * previous) / n
    return s1, s2


def scattering_amplitude(k, radius, eps, directions, k_hat, e_hat, centre, x0):
    """F_theta,F_phi for paired global observation unit directions (...,3).

    eps is relative permittivity in exp(+jwt); a passive imaginary part
    is negative. At axial directions the incident E fixes the scattering
    plane continuously; the final vector is independent of that choice.
    """
    s = np.asarray(directions, dtype=np.float64)
    kh, eh = np.asarray(k_hat, dtype=float), np.asarray(e_hat, dtype=float)
    u = np.clip(s @ kh, -1, 1)
    perp = np.cross(kh, s)
    length = np.linalg.norm(perp, axis=-1, keepdims=True)
    perp = np.where(length > 1e-12, perp / np.maximum(length, 1e-300), np.cross(kh, eh))
    parallel_in = np.cross(perp, kh)
    parallel_out = np.cross(perp, s)
    s1, s2 = mie_S1_S2(k * radius, np.sqrt(complex(eps).conjugate()), np.arccos(u))
    vector = (-1j / k) * (np.conj(s1)[..., None] * (perp @ eh)[..., None] * perp
                          + np.conj(s2)[..., None] * (parallel_in @ eh)[..., None] * parallel_out)
    vector *= np.exp(1j * k * ((s - kh) @ (np.asarray(centre) - np.asarray(x0))))[..., None]
    theta = np.arccos(np.clip(s[..., 2], -1, 1))
    phi = np.arctan2(s[..., 1], s[..., 0])
    th = np.stack((np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)), axis=-1)
    ph = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
    return np.sum(vector * th, axis=-1), np.sum(vector * ph, axis=-1)


def derivative(k, radius, eps, directions, k_hat, e_hat, centre, x0):
    """Central dF/d(eps), h=1e-6, admitted only with its h=1e-5 witness."""
    def central(h):
        high = np.asarray(scattering_amplitude(k, radius, eps + h, directions, k_hat, e_hat, centre, x0))
        low = np.asarray(scattering_amplitude(k, radius, eps - h, directions, k_hat, e_hat, centre, x0))
        return (high - low) / (2 * h)
    fine, coarse = central(1e-6), central(1e-5)
    assert np.max(np.abs(fine - coarse)) <= 1e-7 * np.max(np.abs(fine)), 'Mie derivative unusable'
    return fine


def validate_oracle():
    """Pure assertions: extinction, lossless energy, Rayleigh phase, and the optical theorem on F."""
    for x, m in ((0.3, 1.5), (np.pi, 2.), (2., 1.4 + .1j)):
        a, b = coefficients(x, m)
        n = np.arange(1, len(a) + 1)
        qext = 2 / x ** 2 * np.sum((2 * n + 1) * (a + b).real)
        forward = mie_S1_S2(x, m, 0.)[0]
        assert abs(4 / x ** 2 * forward.real - qext) < 1e-10
        if np.imag(m) == 0:
            u, weights = np.polynomial.legendre.leggauss(100)
            s1, s2 = mie_S1_S2(x, m, np.arccos(u))
            qscatter = np.sum(weights * (abs(s1) ** 2 + abs(s2) ** 2)) / x ** 2
            assert abs(qscatter - qext) < 1e-10
    k, radius = 1., .001
    rayleigh = scattering_amplitude(k, radius, 4., [[1., 0., 0.]], [1, 0, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0])[0][0]
    assert abs(rayleigh / (-radius ** 3 * .5) - 1) < 1e-6
    kh = np.array([.3, .4, np.sqrt(.75)])
    eh = np.cross(kh, [1., 0., 0.]) / np.linalg.norm(np.cross(kh, [1., 0., 0.]))
    u, w = np.polynomial.legendre.leggauss(80)
    polar, azimuth = np.meshgrid(np.arccos(u), np.arange(160) * np.pi / 80, indexing='ij')
    sphere = np.stack((np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)), -1)
    th, ph = np.arccos(kh[2]), np.arctan2(kh[1], kh[0])
    theta_hat = np.array([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)])
    phi_hat = np.array([-np.sin(ph), np.cos(ph), 0.])
    for eps, lossy in ((4., False), (4. - .5j, True)):
        ft, fp = scattering_amplitude(2 * np.pi, .5, eps, sphere, kh, eh, [0, 0, 0], [0, 0, 0])
        scattered = np.sum(np.outer(w, np.full(160, np.pi / 80)) * (abs(ft) ** 2 + abs(fp) ** 2))
        ftk, fpk = scattering_amplitude(2 * np.pi, .5, eps, kh[None], kh, eh, [0, 0, 0], [0, 0, 0])
        extinct = -2 * np.imag(eh @ (ftk[0] * theta_hat + fpk[0] * phi_hat))
        assert (extinct > 1.5 * scattered) if lossy else abs(extinct / scattered - 1) < 1e-10
    s = np.array([[1., 0., 0.], [0., .6, .8], [-1., 0., 0.]])
    kh, eh = np.array([1., 0., 0.]), np.array([0., 0., 1.])
    shift = np.array([.1, -.2, .3])
    derivative(3., 1., 4., s, kh, eh, shift, [0, 0, 0])


if __name__ == '__main__':
    validate_oracle()
    print('dielectric Mie oracle PASS')
