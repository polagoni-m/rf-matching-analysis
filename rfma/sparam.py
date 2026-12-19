"""S-parameter utilities written from the definitions (checked against scikit-rf in tests).

* port-impedance renormalisation through the Z matrix (real reference impedances);
* passivity (largest singular value), reciprocity (|S - S^T|), causality (energy of the
  impulse response at negative time after band-limited IFFT);
* single-ended to mixed-mode conversion for an arbitrary port pairing;
* T-parameter de-embedding of known 2-port fixtures;
* time-domain reflectometry (step response -> impedance profile);
* multiline extraction of eps_eff and loss from two line lengths.
"""
from __future__ import annotations

import numpy as np

C0 = 299_792_458.0


# ---------------------------------------------------------------- renormalisation

def s_to_z(s, z0):
    n = s.shape[-1]
    z0 = np.broadcast_to(np.asarray(z0, dtype=float), (n,))
    sq = np.diag(np.sqrt(z0))
    eye = np.eye(n)
    return sq @ (eye + s) @ np.linalg.inv(eye - s) @ sq


def z_to_s(z, z0):
    n = z.shape[-1]
    z0 = np.broadcast_to(np.asarray(z0, dtype=float), (n,))
    isq = np.diag(1 / np.sqrt(z0))
    zn = isq @ z @ isq
    eye = np.eye(n)
    return (zn - eye) @ np.linalg.inv(zn + eye)


def renormalize(s, z_old, z_new):
    """Renormalise S from real port impedances z_old to z_new (power-wave = pseudo-wave for real Z)."""
    return z_to_s(s_to_z(s, z_old), z_new)


# ------------------------------------------------------------------ quality checks

def passivity_margin(s):
    """Largest singular value of S per frequency; a passive network has sigma_max <= 1."""
    return np.linalg.svd(s, compute_uv=False)[..., 0]


def reciprocity_error(s):
    return np.max(np.abs(s - np.swapaxes(s, -1, -2)), axis=(-1, -2))


def impulse_response(x, f, n_fft=None, window=True):
    """Impulse response of a frequency response x(f) sampled on a uniform grid starting near DC.

    The spectrum is completed to DC by linear extrapolation of magnitude and phase,
    windowed (Kaiser beta 6) and made Hermitian; returns (t, h) centred on t = 0.
    """
    f = np.asarray(f)
    df = f[1] - f[0]
    nlow = int(round(f[0] / df))
    if nlow > 0:
        fl = np.arange(nlow) * df
        mag = np.interp(fl, f, np.abs(x), left=np.abs(x[0]))
        ph = np.unwrap(np.angle(x))
        slope = (ph[1] - ph[0]) / df
        phl = ph[0] + slope * (fl - f[0])
        x = np.concatenate([mag * np.exp(1j * phl), x])
        x[0] = x[0].real
    m = len(x)
    if window:
        x = x * np.kaiser(2 * m, 6.0)[m:]
    n_fft = n_fft or 2 * (m - 1)
    h = np.fft.irfft(x, n_fft)
    t = np.fft.fftfreq(n_fft, df)
    order = np.argsort(t)
    return t[order], h[order] * n_fft * df


def causality_metric(x, f, t_guard=None):
    """Fraction of impulse-response energy before t = -t_guard (0 for a causal response)."""
    t, h = impulse_response(x, f)
    if t_guard is None:
        t_guard = 3.0 / (2 * f[-1])  # a few samples of window spreading
    e = h**2
    return float(e[t < -t_guard].sum() / e.sum())


# ------------------------------------------------------------------- mixed mode

def mixed_mode_matrix(pairs, n_ports):
    """M such that S_mm = M S_se M^-1, port order [d1..dk, c1..ck]; pairs are (p, n) 0-based."""
    k = len(pairs)
    M = np.zeros((2 * k, n_ports))
    for i, (p, q) in enumerate(pairs):
        M[i, p], M[i, q] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        M[k + i, p], M[k + i, q] = 1 / np.sqrt(2), 1 / np.sqrt(2)
    return M


def se_to_mm(s, pairs):
    M = mixed_mode_matrix(pairs, s.shape[-1])
    return M @ s @ M.T  # M is orthogonal


def mm_to_se(smm, pairs):
    M = mixed_mode_matrix(pairs, smm.shape[-1])
    return M.T @ smm @ M


# -------------------------------------------------------------------- de-embedding

def s2t(s):
    s11, s12, s21, s22 = s[..., 0, 0], s[..., 0, 1], s[..., 1, 0], s[..., 1, 1]
    t = np.empty_like(s)
    t[..., 0, 0] = -(s11 * s22 - s12 * s21) / s21
    t[..., 0, 1] = s11 / s21
    t[..., 1, 0] = -s22 / s21
    t[..., 1, 1] = 1 / s21
    return t


def t2s(t):
    t11, t12, t21, t22 = t[..., 0, 0], t[..., 0, 1], t[..., 1, 0], t[..., 1, 1]
    s = np.empty_like(t)
    s[..., 0, 0] = t12 / t22
    s[..., 0, 1] = (t11 * t22 - t12 * t21) / t22
    s[..., 1, 0] = 1 / t22
    s[..., 1, 1] = -t21 / t22
    return s


def cascade_s(*ss):
    t = s2t(ss[0])
    for s in ss[1:]:
        t = t @ s2t(s)
    return t2s(t)


def deembed(total, left, right):
    """DUT = left^-1 * total * right^-1 in T-parameters."""
    return t2s(np.linalg.inv(s2t(left)) @ s2t(total) @ np.linalg.inv(s2t(right)))


# ----------------------------------------------------------------------- TDR

def tdr_impedance(s11, f, z0=50.0, rise_window=True):
    """Step-response impedance profile Z(t) from S11 (one-way time axis is t/2)."""
    t, h = impulse_response(s11, f, window=rise_window)
    dt = t[1] - t[0]
    step = np.cumsum(h) * dt
    step = np.clip(step, -0.999, 0.999)
    return t, z0 * (1 + step) / (1 - step)


# ----------------------------------------------------------------- multiline

def multiline_eeff_loss(s21_short, s21_long, f, dl):
    """eps_eff and loss per metre from two lines of different length (connectors cancel).

    eps_eff = (dphi c0 / (2 pi f dl))^2, loss_dB/m = -20 log10(|S21_long| / |S21_short|) / dl
    """
    dphi = np.unwrap(np.angle(s21_short)) - np.unwrap(np.angle(s21_long))
    eeff = (dphi * C0 / (2 * np.pi * np.asarray(f) * dl)) ** 2
    loss = -20 * np.log10(np.abs(s21_long) / np.abs(s21_short)) / dl
    return eeff, loss
