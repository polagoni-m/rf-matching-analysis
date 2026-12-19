"""Low-pass prototypes and a microstrip stepped-impedance low-pass filter (Pozar ch. 8).

The stepped-impedance design maps prototype g-values to short line sections:
shunt C (low-Z line):  beta l = g_k * Z_low / R0
series L (high-Z line): beta l = g_k * R0 / Z_high          (Pozar eq. 8.86)
and the analytic response cascades the dispersive, lossy microstrip sections from
`microstrip.py` (step discontinuities and open-end effects are not modelled; the FDTD
run includes them).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import tline as tl
from .microstrip import Substrate, microstrip, microstrip_synthesize


def butterworth_g(n):
    return np.array([2 * np.sin((2 * k - 1) * np.pi / (2 * n)) for k in range(1, n + 1)] + [1.0])


def chebyshev_g(n, ripple_db):
    """Equal-ripple prototype g1..g_{N+1} (Matthaei, Young & Jones sec. 4.05; Pozar table 8.4)."""
    beta = np.log(1 / np.tanh(ripple_db / 17.37))
    gam = np.sinh(beta / (2 * n))
    a = [np.sin((2 * k - 1) * np.pi / (2 * n)) for k in range(1, n + 1)]
    b = [gam**2 + np.sin(k * np.pi / n) ** 2 for k in range(1, n + 1)]
    g = [2 * a[0] / gam]
    for k in range(2, n + 1):
        g.append(4 * a[k - 2] * a[k - 1] / (b[k - 2] * g[-1]))
    gn1 = 1.0 if n % 2 else 1 / np.tanh(beta / 4) ** 2
    return np.array(g + [gn1])


@dataclass
class Section:
    kind: str  # 'C' (low-Z) or 'L' (high-Z)
    z0: float
    w: float  # m
    length: float  # m


def stepped_impedance_lpf(g, fc, sub: Substrate, z_low=20.0, z_high=110.0, r0=50.0):
    """Sections (first element a shunt C) for a stepped-impedance LPF with cutoff fc."""
    wl, wh = microstrip_synthesize(z_low, sub), microstrip_synthesize(z_high, sub)
    secs = []
    for k, gk in enumerate(g[:-1]):
        if k % 2 == 0:
            beta = microstrip(wl, sub, [fc]).beta[0]
            secs.append(Section("C", z_low, wl, gk * z_low / r0 / beta))
        else:
            beta = microstrip(wh, sub, [fc]).beta[0]
            secs.append(Section("L", z_high, wh, gk * r0 / z_high / beta))
    return secs


def lpf_sparams(sections, sub: Substrate, f, r0=50.0, lossless=False):
    """S-parameters of cascaded microstrip sections referenced to r0 at both ends."""
    f = np.asarray(f, dtype=float)
    m = np.broadcast_to(np.eye(2, dtype=complex), f.shape + (2, 2)).copy()
    for s in sections:
        r = microstrip(s.w, sub, f)
        gam = 1j * r.beta if lossless else r.gamma
        m = m @ tl.abcd_line(r.z0, gam, s.length)
    return tl.abcd_to_s(m, r0)


def prototype_lpf_s21_db(g, f, fc, ripple_db=None):
    """Ideal lumped prototype insertion loss (Chebyshev if ripple_db given, else Butterworth)."""
    n = len(g) - 1
    x = np.asarray(f) / fc
    if ripple_db is None:
        il = 10 * np.log10(1 + x ** (2 * n))
    else:
        eps2 = 10 ** (ripple_db / 10) - 1
        tn = np.where(np.abs(x) <= 1, np.cos(n * np.arccos(np.clip(x, -1, 1))),
                      np.cosh(n * np.arccosh(np.maximum(np.abs(x), 1))))
        il = 10 * np.log10(1 + eps2 * tn**2)
    return -il
