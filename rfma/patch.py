"""Rectangular microstrip patch antenna: transmission-line-model design (Balanis, *Antenna
Theory* 4th ed., sec. 14.2) and the analytic estimates later compared with an FDTD run.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.special import j0, sici

from .tline import C0, ETA0


@dataclass
class PatchDesign:
    f0: float
    er: float
    h: float
    W: float
    L: float
    eeff: float
    dL: float
    G1: float
    G12: float
    R_edge: float
    y0_50: float  # feed inset from the radiating edge for 50 ohm, m
    bw_vswr2: float  # fractional bandwidth estimate (VSWR < 2)
    D0_dbi: float  # two-slot directivity estimate


def patch_width(f0, er):
    """Width for efficient radiation, Balanis eq. 14-6."""
    return C0 / (2 * f0) * np.sqrt(2 / (er + 1))


def patch_eeff(W, h, er):
    """Balanis eq. 14-1 (W/h > 1)."""
    return (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 * h / W)


def patch_dl(W, h, eeff):
    """Fringing length extension, Hammerstad form (Balanis eq. 14-2)."""
    return 0.412 * h * (eeff + 0.3) * (W / h + 0.264) / ((eeff - 0.258) * (W / h + 0.8))


def slot_conductance(W, f0):
    """Single radiating-slot conductance, Balanis eqs. 14-12/14-13 (integral form)."""
    k0 = 2 * np.pi * f0 / C0
    X = k0 * W
    Si = sici(X)[0]
    I1 = -2 + np.cos(X) + X * Si + np.sin(X) / X
    return I1 / (120 * np.pi**2)


def mutual_conductance(W, L, f0):
    """Mutual conductance between the two slots, Balanis eq. 14-18a."""
    k0 = 2 * np.pi * f0 / C0

    def integrand(th):
        s = np.sin(th)
        c = np.cos(th)
        if abs(c) < 1e-12:
            return 0.0
        return (np.sin(k0 * W / 2 * c) / c) ** 2 * j0(k0 * L * s) * s**3

    val, _ = quad(integrand, 0, np.pi, limit=200)
    return val / (120 * np.pi**2)


def two_slot_directivity(W, Le, f0):
    """Directivity of two radiating slots over an infinite ground (Balanis eq. 14-56), Le = L + 2 dL."""
    k0 = 2 * np.pi * f0 / C0

    def integ(phi, th):
        s, c = np.sin(th), np.cos(th)
        if abs(c) < 1e-12:
            a = k0 * W / 2
        else:
            a = np.sin(k0 * W / 2 * c) / c
        return (a**2) * s**3 * np.cos(k0 * Le / 2 * s * np.sin(phi)) ** 2

    from scipy.integrate import dblquad

    i2, _ = dblquad(integ, 0, np.pi, 0, np.pi)
    D = (2 * np.pi * W / (C0 / f0)) ** 2 * np.pi / i2  # = 4 pi F_max^2 / integral(F^2 dOmega)
    return 10 * np.log10(D)


def design_patch(f0, er, h, z_feed=50.0, W=None):
    W = patch_width(f0, er) if W is None else W
    eeff = patch_eeff(W, h, er)
    dL = patch_dl(W, h, eeff)
    L = C0 / (2 * f0 * np.sqrt(eeff)) - 2 * dL
    G1 = slot_conductance(W, f0)
    G12 = mutual_conductance(W, L, f0)
    R_edge = 1 / (2 * (G1 + G12))
    y0 = L / np.pi * np.arccos(np.sqrt(z_feed / R_edge))
    lam0 = C0 / f0
    bw = 3.771 * (er - 1) / er**2 * (h / lam0) * (W / L)  # Jackson & Alexopoulos 1991, VSWR < 2
    D0 = two_slot_directivity(W, L + 2 * dL, f0)
    return PatchDesign(f0, er, h, W, L, eeff, dL, G1, G12, R_edge, y0, bw, D0)


def inset_resistance(R_edge, y0, L):
    """Input resistance at distance y0 from the radiating edge, Rin = R_edge cos^2(pi y0 / L)."""
    return R_edge * np.cos(np.pi * y0 / L) ** 2


ETA = ETA0
