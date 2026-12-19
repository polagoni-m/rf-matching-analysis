"""Quasi-static and dispersive models for microstrip and coplanar waveguide.

Microstrip
  * static Z0 / eps_eff: Hammerstad & Jensen, "Accurate models for microstrip computer-aided
    design", IEEE MTT-S Digest 1980, with their strip-thickness correction;
  * dispersion of eps_eff: Kirschning & Jansen, Electronics Letters 18(6), 1982;
  * dispersion of Z0: power-current form Z0(f) = Z0 sqrt(e0/ef) (ef-1)/(e0-1)
    (Bianco et al.; simpler than the full Kirschning-Jansen Z0 model, stated as a limitation);
  * losses: dielectric (Pozar eq. 3.198), conductor Rs/(Z0 W) (Pozar eq. 3.199) with the
    Hammerstad surface-roughness factor;
  * synthesis: Wheeler/Pozar closed form (eq. 3.197) as a start, refined by root finding
    on the Hammerstad-Jensen analysis.

Coplanar waveguide (no lower ground): conformal mapping on a finite-height substrate
(Simons, *Coplanar Waveguide Circuits, Components and Systems*, 2001, sec. 2.2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipk

from .tline import C0, ETA0, MU0


@dataclass(frozen=True)
class Substrate:
    name: str
    er: float  # relative permittivity (design value)
    tand: float  # loss tangent
    h: float  # dielectric height, m
    t: float = 35e-6  # copper thickness, m
    sigma: float = 5.8e7  # conductor conductivity, S/m
    rough: float = 0.0  # rms surface roughness, m


# FR-4: typical datasheet-class values at ~1 GHz (Isola 370HR-class Dk 4.2-4.5, Df ~0.02).
FR4 = Substrate("FR-4 1.6 mm", er=4.4, tand=0.02, h=1.6e-3, t=35e-6, rough=1.0e-6)
# Rogers RO4003C datasheet: design Dk 3.55, Df 0.0027 @ 10 GHz, 0.813 mm (32 mil) core.
RO4003C = Substrate("RO4003C-type 0.813 mm", er=3.55, tand=0.0027, h=0.813e-3, t=35e-6, rough=0.5e-6)


# --------------------------------------------------------------------- microstrip

def _z01(u):
    """Hammerstad-Jensen impedance of a zero-thickness strip in air."""
    fu = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    return ETA0 / (2 * np.pi) * np.log(fu / u + np.sqrt(1 + (2 / u) ** 2))


def _eeff0(u, er):
    a = 1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)


def microstrip_static(w, h, er, t=0.0):
    """Static (quasi-TEM) Z0 and eps_eff of a microstrip, Hammerstad-Jensen 1980."""
    u = w / h
    if t > 0:
        tn = t / h
        du1 = tn / np.pi * np.log(1 + 4 * np.e / (tn * (1 / np.tanh(np.sqrt(6.517 * u))) ** 2))
        dur = 0.5 * (1 + 1 / np.cosh(np.sqrt(er - 1))) * du1
        u1, ur = u + du1, u + dur
    else:
        u1 = ur = u
    e_r = _eeff0(ur, er)
    z0 = _z01(ur) / np.sqrt(e_r)
    eeff = e_r * (_z01(u1) / _z01(ur)) ** 2
    return z0, eeff


def kirschning_jansen_eeff(f, w, h, er, eeff0):
    """Frequency-dependent eps_eff (Kirschning & Jansen 1982), valid to ~60 GHz for h <= 0.13 lambda."""
    u = w / h
    fn = np.asarray(f, dtype=float) * 1e-9 * h * 1e3  # GHz * mm
    p1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fn) ** 20) * u - 0.065683 * np.exp(-8.7513 * u)
    p2 = 0.33622 * (1 - np.exp(-0.03442 * er))
    p3 = 0.0363 * np.exp(-4.6 * u) * (1 - np.exp(-((fn / 38.7) ** 4.97)))
    p4 = 1 + 2.751 * (1 - np.exp(-((er / 15.916) ** 8)))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    return er - (er - eeff0) / (1 + p)


def skin_depth(f, sigma=5.8e7):
    return 1 / np.sqrt(np.pi * np.asarray(f, dtype=float) * MU0 * sigma)


def roughness_factor(f, rough, sigma=5.8e7):
    """Hammerstad roughness correction K = 1 + (2/pi) atan(1.4 (Delta/delta_s)^2)."""
    if rough <= 0:
        return np.ones_like(np.asarray(f, dtype=float))
    return 1 + 2 / np.pi * np.arctan(1.4 * (rough / skin_depth(f, sigma)) ** 2)


@dataclass
class MicrostripResult:
    f: np.ndarray
    z0: np.ndarray  # dispersive characteristic impedance (real), ohm
    eeff: np.ndarray  # dispersive effective permittivity
    alpha_c: np.ndarray  # conductor loss, Np/m
    alpha_d: np.ndarray  # dielectric loss, Np/m
    beta: np.ndarray  # rad/m
    z0_static: float
    eeff_static: float

    @property
    def gamma(self):
        return self.alpha_c + self.alpha_d + 1j * self.beta

    @property
    def loss_db_per_m(self):
        return 8.685889638 * (self.alpha_c + self.alpha_d)


def microstrip(w, sub: Substrate, f, dispersion=True):
    """Full microstrip analysis over frequency: Z0(f), eps_eff(f), alpha_c, alpha_d, beta."""
    f = np.atleast_1d(np.asarray(f, dtype=float))
    z0s, e0 = microstrip_static(w, sub.h, sub.er, sub.t)
    if dispersion:
        ef = kirschning_jansen_eeff(f, w, sub.h, sub.er, e0)
        z0 = z0s * np.sqrt(e0 / ef) * (ef - 1) / (e0 - 1)
    else:
        ef = np.full_like(f, e0)
        z0 = np.full_like(f, z0s)
    k0 = 2 * np.pi * f / C0
    alpha_d = k0 * sub.er * (ef - 1) * sub.tand / (2 * np.sqrt(ef) * (sub.er - 1))
    rs = np.sqrt(np.pi * f * MU0 / sub.sigma)
    alpha_c = rs / (z0 * w) * roughness_factor(f, sub.rough, sub.sigma)
    beta = k0 * np.sqrt(ef)
    return MicrostripResult(f, z0, ef, alpha_c, alpha_d, beta, float(z0s), float(e0))


def wheeler_synthesis(z0, er):
    """Closed-form W/h for a target Z0 (Pozar eq. 3.197, zero thickness)."""
    A = z0 / 60 * np.sqrt((er + 1) / 2) + (er - 1) / (er + 1) * (0.23 + 0.11 / er)
    B = 377 * np.pi / (2 * z0 * np.sqrt(er))
    wh = 8 * np.exp(A) / (np.exp(2 * A) - 2)
    if wh >= 2:
        wh = 2 / np.pi * (B - 1 - np.log(2 * B - 1) + (er - 1) / (2 * er) * (np.log(B - 1) + 0.39 - 0.61 / er))
    return wh


def microstrip_synthesize(z0_target, sub: Substrate, f=None):
    """Strip width W giving the target Z0 (static, or at frequency f if given), Hammerstad-Jensen."""

    def err(w):
        if f is None:
            return microstrip_static(w, sub.h, sub.er, sub.t)[0] - z0_target
        return microstrip(w, sub, [f]).z0[0] - z0_target

    w0 = wheeler_synthesis(z0_target, sub.er) * sub.h
    lo, hi = w0 / 4, w0 * 4
    return brentq(err, lo, hi, xtol=1e-14)


# ------------------------------------------------------------------- coplanar WG

def _kk(k):
    """Ratio K(k)/K(k') using scipy's parameter m = k^2."""
    return ellipk(k**2) / ellipk(1 - k**2)


def cpw_static(s, g, h, er):
    """Z0 and eps_eff of a CPW (centre width s, gaps g) on a substrate of height h, no lower ground."""
    a, b = s / 2, s / 2 + g
    k0 = a / b
    k1 = np.sinh(np.pi * a / (2 * h)) / np.sinh(np.pi * b / (2 * h))
    eeff = 1 + (er - 1) / 2 * _kk(k1) / _kk(k0)
    z0 = 30 * np.pi / np.sqrt(eeff) / _kk(k0)
    return z0, eeff


def cpw_synthesize(z0_target, g, sub: Substrate):
    """Centre-conductor width for a target Z0 with fixed gap g."""
    return brentq(lambda s: cpw_static(s, g, sub.h, sub.er)[0] - z0_target, 1e-6, 50e-3, xtol=1e-14)


def guided_wavelength(f, eeff):
    return C0 / (np.asarray(f) * np.sqrt(eeff))
