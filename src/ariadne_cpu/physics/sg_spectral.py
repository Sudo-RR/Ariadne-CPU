"""Spectral data of the sine-Gordon Lax operator on a periodic box. Independent of Ariadne (no tokenizer imports).

Equation (as `klein_gordon`): phi_tt - phi_xx + sin(phi) = 0. In light-cone variables xi = (x + t)/2,
eta = (t - x)/2 it reads phi_{xi eta} = -sin(phi), with the AKNS zero-curvature pair (verified symbolically in
`tests/test_sg_spectral.py`)

    psi_xi  = A psi,   A = [[-i z, -a/2], [a/2, i z]],                    a = phi_xi = phi_t + phi_x
    psi_eta = B psi,   B = -(i / (4 z)) [[cos phi, sin phi], [sin phi, -cos phi]].

Since d/dx = (d/dxi - d/deta)/2, the spatial (laboratory-frame) Lax operator is psi_x = U psi with U = (A - B)/2.
U is traceless and 2 pi-periodic in phi, so fields with zero topological charge have periodic U and the monodromy
M(z) = P exp int U dx has an isospectral discriminant Delta(z) = tr M(z) under the sine-Gordon flow (not under phi^4).

Spectrum: in the vacuum U = diag(-1, 1) (i/2)(z - 1/(4z)), so the continuous spectrum is the real z axis. A kink or
antikink of velocity v is the bound state z = (i/2) sqrt((1 - v)/(1 + v)) (rest: i/2; a boost by rapidity theta maps
z -> z e^{-theta}); a breather at rest of frequency w is the pair z = (+-w + i sqrt(1 - w^2))/2 on |z| = 1/2.

Numerics: the same 4th-order two-Gauss-point Magnus integrator as `spectral` (now for a complex traceless U),
fields between samples by exact Fourier interpolation; the periodic/antiperiodic eigenvalues by a linearised
quadratic eigenvalue problem in a Fourier basis (`eigenvalues`), independent of the Magnus monodromy.
"""
from __future__ import annotations

import math

import numpy as np

from ariadne_cpu.physics.kdv import PeriodicGrid, fourier_eval

_G = (0.5 - math.sqrt(3) / 6, 0.5 + math.sqrt(3) / 6)
_A = math.sqrt(3) / 12


def U_matrix(z, cphi, sphi, a):
    """U(z) for field values (cos phi, sin phi, a = phi_t + phi_x), broadcast: (..., ) x (n_z,) -> (..., n_z, 2, 2)."""
    z = np.asarray(z, np.complex128)
    c, s, a = (np.asarray(v, np.float64)[..., None] for v in (cphi, sphi, a))
    w = 1j / (4.0 * z)
    u11 = 0.5 * (-1j * z + w * c)
    u12 = 0.5 * (-0.5 * a + w * s)
    u21 = 0.5 * (0.5 * a + w * s)
    return np.stack([np.stack([u11, u12], -1), np.stack([u21, -u11], -1)], -2)


def _expm_traceless(Om):
    """exp of traceless 2x2 complex matrices: cosh(s) I + sinh(s)/s O, s^2 = -det O."""
    s2 = -(Om[..., 0, 0] * Om[..., 1, 1] - Om[..., 0, 1] * Om[..., 1, 0])
    s = np.sqrt(s2)
    small = np.abs(s) < 1e-8
    ss = np.where(small, 1.0, s)
    C = np.where(small, 1.0 + s2 / 2, np.cosh(ss))
    S = np.where(small, 1.0 + s2 / 6, np.sinh(ss) / ss)
    eye = np.eye(2, dtype=np.complex128)
    return C[..., None, None] * eye + S[..., None, None] * Om


def _gauss_fields(phi, a, L, n_cells, x_start):
    h = L / n_cells
    x0 = x_start + h * np.arange(n_cells)
    xs = np.stack([x0 + _G[0] * h, x0 + _G[1] * h], -1).reshape(-1)
    p = fourier_eval(phi, L, xs)
    av = fourier_eval(a, L, xs)
    return h, (p[..., 0::2], av[..., 0::2]), (p[..., 1::2], av[..., 1::2])


def patch_transfers(phi, a, L, z, n_patches=32, cells_per_patch=32, x_start=None):
    """Transfer matrices across n_patches equal intervals (default start -L/2):
    phi, a (..., N) -> (..., n_patches, n_z, 2, 2), with M = T_{n-1} ... T_0."""
    phi = np.asarray(phi, np.float64)
    a = np.asarray(a, np.float64)
    x_start = -L / 2 if x_start is None else x_start
    h, (p1, a1), (p2, a2) = _gauss_fields(phi, a, L, n_patches * cells_per_patch, x_start)
    z = np.atleast_1d(np.asarray(z, np.complex128))
    shp = phi.shape[:-1] + (n_patches, cells_per_patch)
    p1, a1, p2, a2 = (v.reshape(shp) for v in (p1, a1, p2, a2))
    T = np.broadcast_to(np.eye(2, dtype=np.complex128), shp[:-1] + (z.size, 2, 2)).copy()
    for j in range(cells_per_patch):
        U1 = U_matrix(z, np.cos(p1[..., j]), np.sin(p1[..., j]), a1[..., j])
        U2 = U_matrix(z, np.cos(p2[..., j]), np.sin(p2[..., j]), a2[..., j])
        Om = 0.5 * h * (U1 + U2) + _A * h * h * (U2 @ U1 - U1 @ U2)
        T = _expm_traceless(Om) @ T
    return T


def ordered_product(T):
    M = T[..., 0, :, :, :]
    for p in range(1, T.shape[-4]):
        M = T[..., p, :, :, :] @ M
    return M


def monodromy(phi, a, L, z, n_cells=1024):
    return ordered_product(patch_transfers(phi, a, L, z, n_patches=32, cells_per_patch=max(1, n_cells // 32)))


def discriminant(phi, a, L, z, n_cells=1024):
    M = monodromy(phi, a, L, z, n_cells)
    return M[..., 0, 0] + M[..., 1, 1]


def quasi_momentum(delta, L):
    """q = arccosh(Delta / 2) / L (complex principal branch)."""
    return np.arccosh(np.asarray(delta, np.complex128) / 2) / L


def light_cone_a(phi, phit, L):
    """a = phi_t + phi_x with a spectral x-derivative (phi of zero topological charge, periodic)."""
    from ariadne_cpu.physics.kdv import derivative
    return np.asarray(phit, np.float64) + derivative(np.asarray(phi, np.float64), L, 1)


def eigenvalues(phi, a, L, n_modes=None):
    """Periodic and antiperiodic eigenvalues z of psi_x = U(z) psi (all of them, complex), via the quadratic
    eigenvalue problem obtained by multiplying by z:

        z^2 (-i/2) s3 psi + z (A0/2 - d/dx) psi + (i/8) Bm psi = 0,
        A0 = [[0, -a/2], [a/2, 0]],  Bm = [[cos, sin], [sin, -cos]],

    in the Fourier basis exp(i (k_m + theta) x), |m| <= M (default N // 4), linearised to a 4(2M+1) companion
    problem. Returns (z, flags) with flags +1 periodic, -1 antiperiodic."""
    phi = np.asarray(phi, np.float64)
    return eigenvalues_from_coefficients(np.cos(phi), np.sin(phi), a, L, n_modes)


def eigenvalues_from_coefficients(cphi, sphi, a, L, n_modes=None):
    """As `eigenvalues`, from grid samples of cos phi, sin phi and a (e.g. of a lifted field)."""
    a = np.asarray(a, np.float64)
    N = a.size
    g = PeriodicGrid(L, N)
    M = N // 4 if n_modes is None else int(n_modes)

    def coeffs(f):
        c = np.fft.fft(f) * np.exp(-1j * g.k * g.x[0]) / N
        if N % 2 == 0:
            c[N // 2] *= 0.5
        return c

    m = np.arange(-M, M + 1)
    d = (m[:, None] - m[None, :]) % N
    Cc, Cs, Ca = (coeffs(np.asarray(f, np.float64))[d] for f in (cphi, sphi, a))      # convolution (Toeplitz) matrices
    n = 2 * M + 1
    Id = np.eye(n)
    Z = np.zeros((n, n))
    s3 = np.block([[Id, Z], [Z, -Id]])
    A0 = np.block([[Z, -Ca / 2], [Ca / 2, Z]])
    Bm = np.block([[Cc, Cs], [Cs, -Cc]])
    out, flags = [], []
    for theta, flag in ((0.0, 1), (math.pi / L, -1)):
        k = 2 * math.pi / L * m + theta
        D = np.block([[np.diag(1j * k), Z], [Z, np.diag(1j * k)]])
        Q2 = -0.5j * s3
        Q1 = 0.5 * A0 - D
        Q0 = 0.125j * Bm
        # z^2 Q2 + z Q1 + Q0 = 0; Q2 invertible: companion [[0, I], [-Q2^-1 Q0, -Q2^-1 Q1]]
        Q2i = np.linalg.inv(Q2)
        nn = 2 * n
        comp = np.block([[np.zeros((nn, nn)), np.eye(nn)], [-Q2i @ Q0, -Q2i @ Q1]])
        ev = np.linalg.eigvals(comp)
        out.append(ev)
        flags.append(np.full(ev.size, flag))
    return np.concatenate(out), np.concatenate(flags)


def bound_states(phi, a, L, im_min=0.02, n_modes=None, tol=None):
    """Discrete eigenvalues in the upper half plane, Im z > im_min, as complex numbers sorted by imaginary part
    (descending). On a finite periodic box each line eigenvalue appears as a periodic/antiperiodic pair a distance
    ~exp(-L ...) apart; pairs closer than tol (default 1e-6 * |z|... merged) are merged into their mean."""
    z, _ = eigenvalues(phi, a, L, n_modes)
    z = z[np.isfinite(z) & (z.imag > im_min)]
    z = z[np.argsort(-z.imag)]
    out = []
    for v in z:
        t = 1e-3 * abs(v) if tol is None else tol
        if out and min(abs(v - w) for w in out) < t:
            continue
        out.append(v)
    return np.asarray(out, np.complex128)


def kink_eigenvalue(v):
    return 0.5j * math.sqrt((1 - v) / (1 + v))


def breather_eigenvalues(omega):
    s = math.sqrt(1 - omega * omega)
    return np.array([0.5 * (omega + 1j * s), 0.5 * (-omega + 1j * s)])
