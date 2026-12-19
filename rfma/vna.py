"""Synthetic two-port VNA error model and calibration (all data generated here: no instrument).

Error model: two error boxes X (port 1) and Y (port 2) give the 8-term model; adding the
forward/reverse switch terms (Gamma_f, Gamma_r) of the receiver makes it equivalent to the
12-term model. Raw "measurements" of SOLT/TRL standards and a DUT are produced by embedding
the true networks, terminating with switch terms, adding receiver noise and optional drift.
Calibration uses scikit-rf (SOLT = TwelveTerm, EightTerm, NIST multiline TRL); a one-port
OSL solver is written out here explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skrf as rf
from skrf.calibration import terminate
from skrf.network import two_port_reflect


def _smooth(f, rng, mag_db, spread_db, phase_deg, n_poly=3):
    """Smooth random complex function of frequency: polynomial magnitude/phase ripple."""
    x = (f - f.mean()) / (f.max() - f.min())
    m = mag_db + spread_db * np.polynomial.polynomial.polyval(x, rng.normal(0, 1, n_poly))
    p = phase_deg + 180 * np.polynomial.polynomial.polyval(x, rng.normal(0, 1, n_poly))
    return 10 ** (m / 20) * np.exp(1j * np.deg2rad(p))


def make_error_box(freq: rf.Frequency, rng, directivity_db=-32, match_db=-18, cable_delay=1.2e-9,
                   cable_loss_db_ghz=0.6):
    """Random but physically shaped error box [[e00, e01], [e10, e11]] (reciprocal: e01 = e10)."""
    f = freq.f
    e00 = _smooth(f, rng, directivity_db, 3, rng.uniform(-180, 180))
    e11 = _smooth(f, rng, match_db, 3, rng.uniform(-180, 180))
    loss = 10 ** (-cable_loss_db_ghz * np.sqrt(f / 1e9) / 20)
    track = loss * np.exp(-2j * np.pi * f * cable_delay) * _smooth(f, rng, -0.5, 0.3, 0.0)
    s = np.empty((len(f), 2, 2), complex)
    s[:, 0, 0], s[:, 1, 1] = e00, e11
    s[:, 0, 1] = s[:, 1, 0] = np.sqrt(track)
    return rf.Network(frequency=freq, s=s, name="errbox")


@dataclass
class VNAModel:
    X: rf.Network
    Y: rf.Network
    gamma_f: rf.Network
    gamma_r: rf.Network
    noise: float = 1e-3  # complex receiver noise std on each raw S value (about -60 dB)

    def measure(self, dut: rf.Network, rng, drift=None):
        """Raw measured 2-port: terminate(X ** DUT ** Y_flipped, switch terms) + noise.

        drift: optional dict with 'phase_deg' and 'mag_db' applied to the port-2 cable tracking,
        modelling cable movement/temperature between calibration and DUT measurement.
        """
        Y = self.Y.copy()
        if drift:
            k = 10 ** (drift.get("mag_db", 0) / 40) * np.exp(1j * np.deg2rad(drift.get("phase_deg", 0)) / 2)
            Y.s[:, 0, 1] *= k
            Y.s[:, 1, 0] *= k
        raw = terminate(self.X ** dut ** Y.flipped(), self.gamma_f, self.gamma_r)
        n = self.noise * (rng.normal(size=raw.s.shape) + 1j * rng.normal(size=raw.s.shape)) / np.sqrt(2)
        raw.s = raw.s + n
        return raw


def make_vna(freq, seed=1, noise=1e-3):
    rng = np.random.default_rng(seed)
    X = make_error_box(freq, rng)
    Y = make_error_box(freq, rng, cable_delay=1.5e-9)
    gf = rf.Network(frequency=freq, s=_smooth(freq.f, rng, -22, 2, rng.uniform(-180, 180)), name="gf")
    gr = rf.Network(frequency=freq, s=_smooth(freq.f, rng, -22, 2, rng.uniform(-180, 180)), name="gr")
    return VNAModel(X, Y, gf, gr, noise)


# -------------------------------------------------------------- standard definitions

@dataclass
class KitDefinition:
    """Coaxial-style cal kit model (Keysight-style polynomial fringing C and offset delays)."""

    open_c0: float = 50e-15
    open_c1: float = 10e-27  # F/Hz
    open_delay: float = 30e-12
    short_l0: float = 10e-12
    short_delay: float = 30e-12
    load_r: float = 50.0
    load_l: float = 0.0  # series inductance of the load, H
    z0: float = 50.0

    def ideals(self, freq: rf.Frequency):
        f = freq.f
        w = 2 * np.pi * f
        med = rf.media.DefinedGammaZ0(freq, z0_port=self.z0, z0=self.z0)
        c = self.open_c0 + self.open_c1 * f
        zo = 1 / (1j * w * c)
        g_open = (zo - self.z0) / (zo + self.z0) * np.exp(-2j * w * self.open_delay)
        zs = 1j * w * self.short_l0
        g_short = (zs - self.z0) / (zs + self.z0) * np.exp(-2j * w * self.short_delay)
        zl = self.load_r + 1j * w * self.load_l
        g_load = (zl - self.z0) / (zl + self.z0)
        one = lambda g, n: rf.Network(frequency=freq, s=g, name=n)  # noqa: E731
        o, s, l_ = one(g_open, "open"), one(g_short, "short"), one(g_load, "load")
        thru = med.thru(name="thru")
        return {
            "short": two_port_reflect(s, s), "open": two_port_reflect(o, o),
            "load": two_port_reflect(l_, l_), "thru": thru,
            "open1": o, "short1": s, "load1": l_,
        }


# ------------------------------------------------------------------- one-port OSL

def one_port_osl(gm, ga):
    """Solve e00, e11, delta_e from three measured (gm) and actual (ga) reflections per frequency.

    Model: Gm = e00 + Ga Gm e11 - Ga delta_e  (linear in the three unknowns).
    gm, ga: arrays (3, nf). Returns e00, e11, de arrays (nf,).
    """
    nf = gm.shape[1]
    e = np.empty((3, nf), complex)
    for k in range(nf):
        A = np.stack([np.ones(3), ga[:, k] * gm[:, k], -ga[:, k]], axis=1)
        e[:, k] = np.linalg.solve(A, gm[:, k])
    return e[0], e[1], e[2]


def one_port_correct(gm, e00, e11, de):
    """Invert the 3-term model: Ga = (Gm - e00) / (Gm e11 - delta_e)."""
    return (gm - e00) / (gm * e11 - de)


def max_err(a: rf.Network, b: rf.Network):
    return float(np.max(np.abs(a.s - b.s)))
