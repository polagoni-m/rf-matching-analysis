"""Impedance-matching network design (Pozar, *Microwave Engineering* 4th ed., ch. 5).

Lumped: L-section (both topologies, both solutions), Q-controlled pi and T networks.
Distributed: single shunt stub (open or short), quarter-wave transformer, multi-section
binomial and Chebyshev transformers.
Realisation: E-series snapping, simple chip-component parasitic models (capacitor ESR/ESL,
inductor loss and shunt capacitance giving a self-resonant frequency), and a Monte-Carlo
tolerance analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np

from . import tline as tl

# ------------------------------------------------------------------ lumped elements


@dataclass
class Element:
    """One matching element. kind: 'L' or 'C'; place: 'series' or 'shunt'."""

    kind: str
    place: str
    value: float  # H or F
    tol: float = 0.0  # relative tolerance (e.g. 0.05) or absolute if tol_abs
    tol_abs: bool = False

    def describe(self):
        if self.kind == "L":
            return f"{self.place} L {self.value * 1e9:.3g} nH"
        return f"{self.place} C {self.value * 1e12:.3g} pF"


@dataclass
class Parasitics:
    """Representative 0402 chip-component parasitics (not a specific vendor part).

    Capacitor: R_esr + L_esl in series with C  -> series SRF = 1/(2 pi sqrt(L_esl C)).
    Inductor: (L + R_ac(f)) in parallel with C_p -> parallel SRF = 1/(2 pi sqrt(L C_p)).
    R_ac = omega L / Q_ref * sqrt(f / f_ref)  (Q grows ~ sqrt(f) below SRF; skin effect).
    """

    c_esr: float = 0.15
    c_esl: float = 0.35e-9
    l_q_ref: float = 40.0
    l_f_ref: float = 1e9
    l_cp: float = 0.08e-12
    enabled: bool = True


IDEAL = Parasitics(enabled=False)


def element_impedance(el: Element, f, par: Parasitics = IDEAL, value=None):
    w = 2 * np.pi * np.asarray(f, dtype=float)
    v = el.value if value is None else value
    if el.kind == "C":
        z = 1 / (1j * w * v)
        if par.enabled:
            z = z + par.c_esr + 1j * w * par.c_esl
        return z
    zl = 1j * w * v
    if par.enabled:
        r = w * v / par.l_q_ref * np.sqrt(np.asarray(f) / par.l_f_ref)
        zl = zl + r
        zc = 1 / (1j * w * par.l_cp)
        zl = zl * zc / (zl + zc)
    return zl


def srf(el: Element, par: Parasitics):
    if el.kind == "C":
        return 1 / (2 * np.pi * np.sqrt(par.c_esl * el.value))
    return 1 / (2 * np.pi * np.sqrt(el.value * par.l_cp))


def network_abcd(elements, f, par: Parasitics = IDEAL, values=None):
    """Cascade ABCD of elements listed from the source side to the load side."""
    f = np.atleast_1d(np.asarray(f, dtype=float))
    m = np.broadcast_to(np.eye(2, dtype=complex), f.shape + (2, 2)).copy()
    for i, el in enumerate(elements):
        z = element_impedance(el, f, par, None if values is None else values[..., i] if np.ndim(values) > 1 else values[i])
        m = m @ (tl.abcd_series(z) if el.place == "series" else tl.abcd_shunt(1 / z))
    return m


def input_gamma(elements, f, zl, zs=50.0, par: Parasitics = IDEAL, values=None):
    """Reflection coefficient seen by a source of impedance zs looking into network + load."""
    zin = tl.zin_from_abcd(network_abcd(elements, f, par, values), zl)
    return (zin - np.conj(zs)) / (zin + zs)


def reactance_to_element(x, place, f0, eps=1e-9):
    """Series reactance X or shunt susceptance B at f0 -> Element (None if X or B is ~0)."""
    w = 2 * np.pi * f0
    if abs(x) < (eps if place == "series" else eps * 1e-4):
        return None
    if place == "series":
        return Element("L", "series", x / w) if x > 0 else Element("C", "series", -1 / (w * x))
    return Element("C", "shunt", x / w) if x > 0 else Element("L", "shunt", -1 / (w * x))


# ------------------------------------------------------------------- L network


def _drop_none(els):
    return [e for e in els if e is not None]


@dataclass
class LSolution:
    topology: str  # 'shunt-first' (shunt B next to load) or 'series-first'
    X: float
    B: float
    elements: list = field(default_factory=list)  # source -> load order


def l_network(zl, z0, f0):
    """All L-section solutions matching zl to a real z0 (Pozar sec. 5.1).

    'shunt-at-load': shunt B across the load, series X towards the source (needs RL^2+XL^2 >= Z0 RL,
    i.e. outside the 1 + jx circle). 'series-at-load': series X next to the load, shunt B at the
    source side (needs RL <= Z0).
    """
    RL, XL = zl.real, zl.imag
    sols = []
    disc = RL**2 + XL**2 - z0 * RL
    if disc >= 0 and RL > 0:
        for sgn in (+1, -1):
            B = (XL + sgn * np.sqrt(RL / z0) * np.sqrt(disc)) / (RL**2 + XL**2)
            X = 1 / B + XL * z0 / RL - z0 / (B * RL)
            els = _drop_none([reactance_to_element(X, "series", f0), reactance_to_element(B, "shunt", f0)])
            sols.append(LSolution("shunt-at-load", X, B, els))
    if RL <= z0:
        for sgn in (+1, -1):
            X = sgn * np.sqrt(RL * (z0 - RL)) - XL
            B = sgn * np.sqrt((z0 - RL) / RL) / z0
            els = _drop_none([reactance_to_element(B, "shunt", f0), reactance_to_element(X, "series", f0)])
            sols.append(LSolution("series-at-load", X, B, els))
    return sols


# ------------------------------------------------------------- pi and T networks


def pi_network(zl, rs, f0, q):
    """Low-pass pi (shunt C - series L - shunt C) with loaded Q set by the virtual resistance.

    The load's parallel reactance is absorbed into the load-side shunt capacitor.
    Rv = R_high / (Q^2 + 1); requires Q > sqrt(R_high / R_low - 1).
    Returns elements source -> load.
    """
    yl = 1 / zl
    rlp = 1 / yl.real  # parallel-equivalent load resistance
    bl = yl.imag  # load susceptance
    rh = max(rs, rlp)
    rv = rh / (q**2 + 1)
    if rv >= min(rs, rlp):
        raise ValueError(f"Q={q} too low for pi match: need Q > {np.sqrt(rh / min(rs, rlp) - 1):.3f}")
    q1, q2 = np.sqrt(rs / rv - 1), np.sqrt(rlp / rv - 1)
    w = 2 * np.pi * f0
    b1 = q1 / rs  # source-side shunt C susceptance
    b2 = q2 / rlp - bl  # load-side shunt, minus what the load provides
    x = q1 * rv + q2 * rv  # series inductor reactance
    return [reactance_to_element(b1, "shunt", f0), Element("L", "series", x / w),
            reactance_to_element(b2, "shunt", f0)]


def t_network(zl, rs, f0, q):
    """High-pass-free low-pass T (series L - shunt C - series L) with loaded Q via Rv > R_high.

    The load's series reactance is absorbed into the load-side series element.
    """
    rl, xl = zl.real, zl.imag
    rl_ = max(rs, rl)
    rv = min(rs, rl) * (q**2 + 1)
    if rv <= rl_:
        raise ValueError(f"Q={q} too low for T match: need Q > {np.sqrt(rl_ / min(rs, rl) - 1):.3f}")
    q1, q2 = np.sqrt(rv / rs - 1), np.sqrt(rv / rl - 1)
    x1 = q1 * rs
    x2 = q2 * rl - xl
    bsh = q1 / rv + q2 / rv
    return [reactance_to_element(x1, "series", f0), reactance_to_element(bsh, "shunt", f0),
            reactance_to_element(x2, "series", f0)]


def loaded_q_min(zl, rs):
    rl = zl.real
    return np.sqrt(max(rs, rl) / min(rs, rl) - 1)


# ---------------------------------------------------------------- single stub


@dataclass
class StubSolution:
    d: float  # distance from load to stub, wavelengths
    l_open: float  # open-circuit stub length, wavelengths
    l_short: float  # short-circuit stub length, wavelengths
    B: float


def single_shunt_stub(zl, z0):
    """Shunt-stub solutions (Pozar sec. 5.2, eqs. 5.9-5.12); lengths in wavelengths."""
    RL, XL = zl.real, zl.imag
    y0 = 1 / z0
    if np.isclose(RL, z0):
        ts = [-XL / (2 * z0)]
    else:
        root = np.sqrt(RL * ((z0 - RL) ** 2 + XL**2) / z0)
        ts = [(XL + root) / (RL - z0), (XL - root) / (RL - z0)]
    out = []
    for t in ts:
        d = np.arctan(t) / (2 * np.pi) if t >= 0 else (np.pi + np.arctan(t)) / (2 * np.pi)
        B = (RL**2 * t - (z0 - XL * t) * (XL + z0 * t)) / (z0 * (RL**2 + (XL + z0 * t) ** 2))
        lo = -np.arctan(B / y0) / (2 * np.pi)
        lo = lo + 0.5 if lo < 0 else lo
        ls = np.arctan(y0 / B) / (2 * np.pi)
        ls = ls + 0.5 if ls < 0 else ls
        out.append(StubSolution(d, lo, ls, B))
    return out


def stub_gamma(sol: StubSolution, zl_f, z0, f, f0, stub="open", beta_scale=None):
    """|Gamma_in| vs frequency of a single-stub match built from ideal TEM lines.

    Electrical lengths scale with f/f0 (or with a supplied beta(f)/beta(f0) array).
    """
    s = np.asarray(f, dtype=float) / f0 if beta_scale is None else beta_scale
    th_d = 2 * np.pi * sol.d * s
    zd = tl.zin_lossless(zl_f, z0, th_d)
    th_s = 2 * np.pi * (sol.l_open if stub == "open" else sol.l_short) * s
    if stub == "open":
        ystub = 1j * np.tan(th_s) / z0
    else:
        ystub = -1j / (z0 * np.tan(th_s))
    zin = 1 / (1 / zd + ystub)
    return tl.gamma_load(zin, z0)


# ---------------------------------------------------------- quarter-wave / multi


def quarter_wave_z(z0, rl):
    return np.sqrt(z0 * rl)


def quarter_wave_bandwidth(z0, zl, gamma_m):
    """Fractional bandwidth of a single quarter-wave transformer (Pozar eq. 5.33, TEM)."""
    arg = gamma_m / np.sqrt(1 - gamma_m**2) * 2 * np.sqrt(z0 * zl) / abs(zl - z0)
    return 2 - 4 / np.pi * np.arccos(arg)


def binomial_impedances(z0, zl, n):
    """Section impedances of an N-section binomial transformer using ln(Z_{k+1}/Z_k) = 2 Gamma_k.

    With the ln approximation (Pozar eq. 5.53 with A = 2^-(N+1) ln(ZL/Z0)) the last impedance
    lands exactly on ZL.
    """
    a = 2.0 ** (-(n + 1)) * np.log(zl / z0)
    z = [z0]
    for k in range(n):
        z.append(z[-1] * np.exp(2 * a * comb(n, k)))
    return np.array(z[1:])


def binomial_bandwidth(z0, zl, n, gamma_m):
    a = abs(2.0 ** (-n) * (zl - z0) / (zl + z0))
    return 2 - 4 / np.pi * np.arccos(0.5 * (gamma_m / a) ** (1 / n))


def chebyshev_impedances(z0, zl, n, gamma_m):
    """N-section Chebyshev (equal-ripple) transformer, Pozar sec. 5.7 with the ln approximation.

    Gamma(theta) = A e^{-jN theta} T_N(sec(theta_m) cos theta); coefficients Gamma_k are
    found by projecting T_N(sec theta_m cos theta) onto cos((N-2k) theta).
    """
    lnr = np.log(zl / z0)
    sec_m = np.cosh(np.arccosh(abs(lnr / (2 * gamma_m))) / n)
    A = gamma_m * np.sign(lnr)
    th = np.linspace(0, np.pi, 4096, endpoint=False) + np.pi / 8192
    tn = np.cos(n * np.arccos(np.clip(sec_m * np.cos(th), -1, 1)))
    big = np.abs(sec_m * np.cos(th)) > 1
    xb = sec_m * np.cos(th[big])
    tn[big] = np.sign(xb) ** n * np.cosh(n * np.arccosh(np.abs(xb)))
    coef = {}
    for k in range(n + 1):
        m = n - 2 * k
        if m < 0:
            break
        c = 2 * np.mean(A * tn * np.cos(m * th))  # Fourier cosine coefficient
        if m == 0:
            c = c / 2
        coef[k] = c
    gam = np.zeros(n + 1)
    for k, c in coef.items():
        m = n - 2 * k
        g = c / 2 if m > 0 else c
        gam[k] = g
        gam[n - k] = g
    z = [z0]
    for k in range(n):
        z.append(z[-1] * np.exp(2 * gam[k]))
    return np.array(z[1:]), sec_m


def chebyshev_bandwidth(sec_m):
    return 2 - 4 / np.pi * np.arccos(1 / sec_m)


def multisection_gamma(z_sections, z0, zl, f, f0, beta_scale=None):
    """Exact input reflection of cascaded quarter-wave (at f0) ideal TEM sections."""
    s = np.asarray(f, dtype=float) / f0 if beta_scale is None else beta_scale
    theta = np.pi / 2 * s
    m = np.broadcast_to(np.eye(2, dtype=complex), np.shape(theta) + (2, 2)).copy()
    for zk in z_sections:
        m = m @ tl.abcd_line(zk, 1j * theta, 1.0)
    zin = tl.zin_from_abcd(m, np.broadcast_to(np.asarray(zl, dtype=complex), np.shape(theta)))
    return tl.gamma_load(zin, z0)


# --------------------------------------------------------- E-series and tolerance

E12 = np.array([1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2])
E24 = np.array([1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
                3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1])


def e_series_ladder(series=E24, decades=range(-14, -6)):
    return np.sort(np.concatenate([series * 10.0**d for d in decades]))


def snap(value, series=E24):
    ladder = e_series_ladder(series)
    return ladder[np.argmin(np.abs(np.log(ladder / value)))]


def snap_elements(elements, series=E24):
    return [Element(e.kind, e.place, snap(e.value, series), e.tol, e.tol_abs) for e in elements]


def default_tolerance(el: Element):
    """Typical chip tolerances: C < 10 pF +-0.1 pF (C0G), else +-2 %; L +-2 % (or +-0.1 nH < 5 nH)."""
    if el.kind == "C":
        return (0.1e-12, True) if el.value < 10e-12 else (0.02, False)
    return (0.1e-9, True) if el.value < 5e-9 else (0.02, False)


def with_tolerances(elements):
    out = []
    for e in elements:
        t, ab = default_tolerance(e)
        out.append(Element(e.kind, e.place, e.value, t, ab))
    return out


def retune_with_parasitics(elements, f0, zl, zs=50.0, par: Parasitics = Parasitics(), series=E24, span=3):
    """Pick E-series values (within +-span ladder steps) that minimise |Gamma(f0)| with parasitics."""
    ladder = e_series_ladder(series)
    idx = [int(np.argmin(np.abs(np.log(ladder / e.value)))) for e in elements]
    grids = [ladder[max(0, i - span): i + span + 1] for i in idx]
    mesh = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, len(elements))
    best, best_g = None, np.inf
    for vals in mesh:
        g = abs(input_gamma(elements, [f0], zl, zs, par, values=vals)[0])
        if g < best_g:
            best, best_g = vals, g
    return [Element(e.kind, e.place, v, e.tol, e.tol_abs) for e, v in zip(elements, best)], best_g


def monte_carlo(elements, f, zl_f, zs=50.0, par: Parasitics = Parasitics(), n=2000, seed=0,
                band=None, rl_spec_db=10.0):
    """Uniform-within-tolerance Monte-Carlo of |S11| vs frequency.

    Returns dict with the |Gamma| array (n, nf), RL at band edges/centre, yield vs spec.
    """
    rng = np.random.default_rng(seed)
    f = np.asarray(f, dtype=float)
    vals = np.empty((n, len(elements)))
    for i, e in enumerate(elements):
        u = rng.uniform(-1, 1, n)
        vals[:, i] = e.value + u * e.tol if e.tol_abs else e.value * (1 + u * e.tol)
    gam = np.empty((n, f.size))
    for k in range(n):
        gam[k] = np.abs(input_gamma(elements, f, zl_f, zs, par, values=vals[k]))
    rl = -20 * np.log10(gam)
    out = {"values": vals, "gamma": gam, "rl_db": rl}
    if band is not None:
        inb = (f >= band[0]) & (f <= band[1])
        worst = rl[:, inb].min(axis=1)
        out["worst_rl_in_band"] = worst
        out["yield"] = float(np.mean(worst >= rl_spec_db))
    return out


def bandwidth_at(f, gamma_mag, rl_db=10.0, f0=None):
    """Contiguous bandwidth around f0 (or the best point) where RL >= rl_db."""
    f = np.asarray(f)
    ok = -20 * np.log10(np.asarray(gamma_mag)) >= rl_db
    i0 = int(np.argmin(np.abs(f - f0))) if f0 is not None else int(np.argmin(gamma_mag))
    if not ok[i0]:
        return 0.0, np.nan, np.nan
    lo = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = i0
    while hi < len(f) - 1 and ok[hi + 1]:
        hi += 1
    return float(f[hi] - f[lo]), float(f[lo]), float(f[hi])
