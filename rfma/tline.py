"""Transmission-line theory: RLGC lines, input impedance, reflection and standing waves.

Conventions follow Pozar, *Microwave Engineering*, 4th ed., chapter 2:
V(z) = V0+ (e^{-gamma z} + Gamma_L e^{+gamma z}), load at z = 0, source side at z = -l.
"""
from __future__ import annotations

import numpy as np

C0 = 299_792_458.0
MU0 = 4e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0**2)
ETA0 = MU0 * C0


def rlgc_z0_gamma(R, L, G, C, f):
    """Characteristic impedance and propagation constant of an RLGC line.

    Z0 = sqrt((R + jwL) / (G + jwC)), gamma = sqrt((R + jwL)(G + jwC)) = alpha + j beta.
    """
    w = 2 * np.pi * np.asarray(f, dtype=float)
    Zs = R + 1j * w * L
    Yp = G + 1j * w * C
    z0 = np.sqrt(Zs / Yp)
    gamma = np.sqrt(Zs * Yp)
    gamma = np.where(gamma.real < 0, -gamma, gamma)  # principal branch, alpha >= 0
    return z0, gamma


def gamma_load(zl, z0=50.0):
    """Reflection coefficient of a load ZL on a line of impedance Z0 (open: ZL = inf)."""
    zl = np.asarray(zl, dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (zl - z0) / (zl + z0)
    return np.where(np.isinf(zl), 1.0 + 0j, g)


def z_from_gamma(gamma, z0=50.0):
    gamma = np.asarray(gamma, dtype=complex)
    return z0 * (1 + gamma) / (1 - gamma)


def zin(zl, z0, gamma, length):
    """Input impedance of a line of length l terminated in ZL.

    Zin = Z0 (ZL + Z0 tanh(gamma l)) / (Z0 + ZL tanh(gamma l)); for a lossless line
    pass gamma = j*beta. An open load (ZL = inf) gives Zin = Z0 / tanh(gamma l).
    """
    t = np.tanh(np.asarray(gamma) * length)
    zl = np.asarray(zl, dtype=complex)
    if np.all(np.isinf(zl)):
        return z0 / t
    return z0 * (zl + z0 * t) / (z0 + zl * t)


def zin_lossless(zl, z0, theta):
    """Lossless input impedance, theta = beta*l in radians."""
    return zin(zl, z0, 1j, theta)


def gamma_at(gamma_l, gamma_prop, d):
    """Reflection coefficient a distance d towards the source: Gamma(d) = Gamma_L e^{-2 gamma d}."""
    return gamma_l * np.exp(-2 * gamma_prop * d)


def vswr(gamma):
    m = np.abs(gamma)
    with np.errstate(divide="ignore"):
        return (1 + m) / (1 - m)


def return_loss_db(gamma):
    """Return loss as a positive number of dB: RL = -20 log10 |Gamma|."""
    return -20 * np.log10(np.abs(gamma))


def mismatch_loss_db(gamma):
    """Mismatch loss, -10 log10(1 - |Gamma|^2) dB."""
    return -10 * np.log10(1 - np.abs(gamma) ** 2)


def gamma_from_vswr(s):
    return (s - 1) / (s + 1)


def standing_wave(gamma_l, beta, z, alpha=0.0, v0=1.0):
    """|V(z)| along the line for z <= 0 measured from the load."""
    g = alpha + 1j * beta
    z = np.asarray(z, dtype=float)
    return np.abs(v0 * (np.exp(-g * z) + gamma_l * np.exp(g * z)))


def voltage_min_distance(gamma_l, beta):
    """Distance from the load to the first voltage minimum, (theta_Gamma + pi) / (2 beta)."""
    return (np.angle(gamma_l) + np.pi) / (2 * beta)


# ---------------------------------------------------------------- ABCD algebra

def abcd_line(z0, gamma, length):
    """ABCD matrix of a uniform line, shape (..., 2, 2)."""
    gl = np.asarray(np.asarray(gamma) * length, dtype=complex)
    ch, sh = np.cosh(gl), np.sinh(gl)
    z0 = np.broadcast_to(np.asarray(z0, dtype=complex), gl.shape)
    m = np.empty(gl.shape + (2, 2), dtype=complex)
    m[..., 0, 0] = ch
    m[..., 0, 1] = z0 * sh
    m[..., 1, 0] = sh / z0
    m[..., 1, 1] = ch
    return m


def abcd_series(z):
    z = np.asarray(z, dtype=complex)
    m = np.zeros(z.shape + (2, 2), dtype=complex)
    m[..., 0, 0] = 1
    m[..., 0, 1] = z
    m[..., 1, 1] = 1
    return m


def abcd_shunt(y):
    y = np.asarray(y, dtype=complex)
    m = np.zeros(y.shape + (2, 2), dtype=complex)
    m[..., 0, 0] = 1
    m[..., 1, 0] = y
    m[..., 1, 1] = 1
    return m


def abcd_to_s(abcd, z0=50.0):
    """ABCD (..., 2, 2) to S-parameters for a real reference impedance z0 (Pozar table 4.2)."""
    A, B, C, D = abcd[..., 0, 0], abcd[..., 0, 1], abcd[..., 1, 0], abcd[..., 1, 1]
    den = A + B / z0 + C * z0 + D
    s = np.empty_like(abcd)
    s[..., 0, 0] = (A + B / z0 - C * z0 - D) / den
    s[..., 0, 1] = 2 * (A * D - B * C) / den
    s[..., 1, 0] = 2 / den
    s[..., 1, 1] = (-A + B / z0 - C * z0 + D) / den
    return s


def zin_from_abcd(abcd, zl):
    A, B, C, D = abcd[..., 0, 0], abcd[..., 0, 1], abcd[..., 1, 0], abcd[..., 1, 1]
    zl = np.asarray(zl, dtype=complex)
    if np.all(np.isinf(zl)):
        return A / C
    return (A * zl + B) / (C * zl + D)


def cascade(*mats):
    out = mats[0]
    for m in mats[1:]:
        out = out @ m
    return out
