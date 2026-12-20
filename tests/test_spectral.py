"""SC0 (docs/curve_hypothesis.md): validity of the spectral-curve reference, before any representation is scored."""
import math

import numpy as np
import pytest

from ariadne_cpu.integrable import spectral_probe as S
from ariadne_cpu.physics import kdv
from ariadne_cpu.physics import kdv_bbm as kb
from ariadne_cpu.physics import spectral as sp

L = 40.0
X = kdv.PeriodicGrid(L, 256).x


@pytest.mark.parametrize("kappa", [0.5, 0.8, 1.2])
def test_one_soliton_bound_state(kappa):
    """SC0 (i): the KdV soliton 2 kappa^2 sech^2(kappa x) has the single bound state -kappa^2 (to 1e-6)."""
    e, _ = sp.hill_edges(kb.solitary(X, kappa, 0.0, 1.3, L), L)
    c = sp.curve_coordinates(e, 0.01, 8)
    assert len(c["kappas"]) == 1
    assert abs(e[0] + kappa ** 2) < 1e-6 and abs(e[1] + kappa ** 2) < 1e-6


def test_isospectral_kdv():
    """SC0 (ii): band edges of a KdV trajectory (2 solitons + radiating bump) drift by <= 1e-6 relative."""
    u0 = kb.solitary(X, 1.1, 0, -10, L) + kb.solitary(X, 0.6, 0, 12, L) + 0.3 * np.exp(-0.5 * ((X - 3) / 1.2) ** 2)
    U = kb.solve(u0, L, np.linspace(0, 10, 11), 0.0, dt=1e-3)
    E = np.array([sp.hill_edges(r, L)[0][:24] for r in U])
    rel = np.abs(E - E[0]).max(0) / np.maximum(np.abs(E[0]), 1e-3)
    assert rel.max() <= 1e-6


def test_isospectrality_fails_for_bbm():
    """Control: the same initial data under E_0.2 changes its KdV curve by far more than KdV's drift."""
    u0 = kb.solitary(X, 1.1, 0.2, -10, L) + kb.solitary(X, 0.6, 0.2, 12, L)
    U = kb.solve(u0, L, np.linspace(0, 10, 11), 0.2, dt=1e-3)
    E = np.array([sp.hill_edges(r, L)[0][:24] for r in U])
    assert np.abs(E - E[0]).max() > 1e-3


def test_hill_edges_are_discriminant_roots():
    """SC0 (iii): at every Hill edge Delta = +2 (periodic) or -2 (antiperiodic), to 1e-6 in lambda."""
    u = kb.solitary(X, 1.0, 0, -5, L) + kb.solitary(X, 0.6, 0, 8, L) + 0.2 * np.exp(-0.5 * ((X - 1) / 1.5) ** 2)
    e, f = sp.hill_edges(u, L)
    lam = e[:20]
    h = 1e-7
    D = sp.discriminant(u, L, lam, n_cells=4096)
    dD = (sp.discriminant(u, L, lam + h, n_cells=4096) - sp.discriminant(u, L, lam - h, n_cells=4096)) / (2 * h)
    assert np.all(np.abs(D - 2 * f[:20]) <= 1e-6 * np.abs(dD) + 1e-8)


def test_bbm_solitary_wave_is_not_reflectionless():
    """SC0 (iv): the E_eps solitary wave is a Poschl-Teller well, nu (nu + 1) = 2 D, with bound states
    -beta^2 (nu - n)^2 (eps = 0.9, kappa = 1.2: three of them)."""
    kappa, eps = 1.2, 0.9
    D = 1 + eps * (4 * kappa ** 2 - 1)
    nu = (-1 + math.sqrt(1 + 8 * D)) / 2
    b = kappa / math.sqrt(D)
    want = np.array([-b * b * (nu - n) ** 2 for n in range(math.ceil(nu))])
    e, _ = sp.hill_edges(kb.solitary(X, kappa, eps, 0.0, L), L)
    bands = 0.5 * (e[0::2] + e[1::2])
    got = np.sort(bands[bands < -0.05])
    assert len(got) == len(want) == 3
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_patch_composition_is_exact():
    u = kb.solitary(X, 0.9, 0, 3, L) + 0.1 * np.sin(2 * np.pi * 3 * X / L)
    R = S.patch_residuals(u[None])
    D = sp.discriminant(u[None], L, S.LAM)
    np.testing.assert_allclose(S.compose(R)[0], sp.quasi_momentum(D, L)[0], atol=1e-10)


def test_free_space():
    """u = 0: zero residuals, Delta = 2 cos(sqrt(lam) L), q purely imaginary for lam > 0."""
    u = np.zeros((1, 128))
    R = S.patch_residuals(u)
    assert np.abs(R).max() < 1e-12
    lam = S.LAM_C
    D = sp.discriminant(u, L, lam)[0]
    np.testing.assert_allclose(D, 2 * np.cos(np.sqrt(lam) * L), atol=1e-8)
    q = sp.quasi_momentum(D, L)
    assert np.abs(q.real).max() < 1e-6


def test_spectral_codebook_roundtrip():
    """Option B mechanics: codes of training patches decode to residuals whose composition tracks the truth."""
    from ariadne_cpu.integrable import controls
    from ariadne_cpu.integrable import spectral_codebook as SC
    x = kdv.PeriodicGrid(L, 128).x
    ws = []
    for j in range(4):
        t = (np.arange(128) + 0.5) * 0.05
        ws.append(np.stack([kb.solitary(x, 0.6 + 0.15 * j, 0.0, -8 + 4 * j, L, tt) for tt in t], 1))
    R = np.concatenate([SC.window_residuals(w).reshape(-1, 4, len(S.LAM), 2, 2) for w in ws])
    P = np.concatenate([controls.raw_patches(w)[(np.arange(32)[None] * 32 + S.BLOCKS[:, None]).reshape(-1)]
                        for w in ws])
    cb = SC.SpectralCodebook.fit(R, P, n1=256, n2=64)
    a1, a2 = cb.encode_window(ws[1])
    q = cb.curve(a1, a2)
    truth = S.row_curves(ws[1].T[S.ROWS])["q"]
    assert np.median(np.abs(q - truth)) < 0.02
    rows = SC.probed_field_rows(cb, a1, a2)
    assert rows.shape == (32, 128)
    assert np.abs(rows - ws[1].T[S.ROWS]).max() < 0.5
