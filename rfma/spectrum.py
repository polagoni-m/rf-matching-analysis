"""Simulated spectrum-analysis basics (all signals generated in software, no instrument).

* power units: a real voltage waveform v(t) across 50 ohm; P[dBm] = 10 log10(v_rms^2 / 50 / 1 mW);
* FFT "spectrum analyser" with a resolution bandwidth set by the window length
  (RBW = ENBW * fs / N), power or log (dB) averaging, and a video-bandwidth emulation;
* oscillator phase noise synthesised from an L(f) profile (dBc/Hz) and re-measured;
* memoryless polynomial amplifier: gain compression (P1dB) and two-tone IM3 / IP3 extraction;
* a nonlinear mixer and its m x LO +- n x RF spur table.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import get_window

R0 = 50.0
LOG_AVG_BIAS_DB = -10 * np.log10(np.exp(np.euler_gamma))  # -2.507 dB for averaged log noise


def dbm_to_vpk(p_dbm):
    return np.sqrt(2 * R0 * 1e-3 * 10 ** (np.asarray(p_dbm) / 10))


def vpk_to_dbm(vpk):
    return 10 * np.log10(np.asarray(vpk) ** 2 / (2 * R0) / 1e-3)


def tone(t, f, p_dbm, phase=0.0):
    return dbm_to_vpk(p_dbm) * np.cos(2 * np.pi * f * t + phase)


def enbw_bins(window="hann", n=4096):
    w = get_window(window, n)
    return n * np.sum(w**2) / np.sum(w) ** 2


# ------------------------------------------------------------------ the analyser

def spectrum(x, fs, rbw, window="hann", detector="power", max_segments=None):
    """Averaged spectrum in dBm per RBW. Segment length N = ENBW * fs / RBW (50 % overlap).

    detector: 'power' averages linear power (unbiased for noise); 'log' averages dB values
    (what a log-video-averaged analyser shows: noise reads 2.51 dB low).
    Returns (f, p_dbm, actual_rbw, n_segments).
    """
    eb = enbw_bins(window)
    n = int(round(eb * fs / rbw))
    n = max(16, min(n, len(x)))
    w = get_window(window, n)
    step = n // 2
    starts = range(0, len(x) - n + 1, step)
    if max_segments:
        starts = list(starts)[:max_segments]
    acc, k = None, 0
    for s in starts:
        X = np.fft.rfft(x[s:s + n] * w)
        # peak-amplitude scaling so a tone's peak reads its true power
        vpk = 2 * np.abs(X) / np.sum(w)
        p = vpk**2 / (2 * R0) / 1e-3  # mW
        val = 10 * np.log10(p + 1e-30) if detector == "log" else p
        acc = val if acc is None else acc + val
        k += 1
    acc = acc / k
    p_dbm = acc if detector == "log" else 10 * np.log10(acc + 1e-30)
    f = np.fft.rfftfreq(n, 1 / fs)
    return f, p_dbm, eb * fs / n, k


def video_filter(trace_db, rbw, vbw, df):
    """Emulate a video filter: single-pole smoothing of the detected trace along the sweep axis.

    In a swept analyser the trace is a time signal; here the frequency axis plays that role and
    the smoothing length is set so that an RBW-wide feature is filtered with bandwidth VBW.
    """
    if vbw >= rbw:
        return trace_db
    n_eff = (rbw / vbw) * max(rbw / df, 1.0)
    a = 1.0 / n_eff
    y = np.empty_like(trace_db)
    acc = trace_db[0]
    for i, v in enumerate(trace_db):
        acc = acc + a * (v - acc)
        y[i] = acc
    return y


def noise_density_dbm_hz(p_dbm_rbw, rbw, log_detector=False):
    """Convert a displayed noise level to dBm/Hz (adds the log-averaging correction if needed)."""
    return p_dbm_rbw - 10 * np.log10(rbw) - (LOG_AVG_BIAS_DB if log_detector else 0.0)


def thermal_noise(n, fs, density_dbm_hz, rng):
    """White Gaussian noise with a one-sided PSD of density_dbm_hz into 50 ohm."""
    p_w = 1e-3 * 10 ** (density_dbm_hz / 10) * fs / 2
    return rng.normal(0, np.sqrt(p_w * R0), n)


# ----------------------------------------------------------------- phase noise

def phase_noise_profile(points):
    """L(f) from (offset_Hz, dBc/Hz) points, log-linear interpolation."""
    fo = np.log10([p[0] for p in points])
    lv = np.array([p[1] for p in points])

    def L(f):
        return np.interp(np.log10(np.maximum(f, 1e-3)), fo, lv)

    return L


def synth_phase_noise(n, fs, L, rng):
    """Phase process phi(t) whose single-sideband L(f) = S_phi(f)/2 follows the profile."""
    f = np.fft.rfftfreq(n, 1 / fs)
    s_phi = 2 * 10 ** (L(np.maximum(f, f[1])) / 10)  # one-sided rad^2/Hz
    s_phi[0] = 0.0
    amp = np.sqrt(s_phi * fs * n / 2)  # so that the periodogram matches S_phi
    spec = amp * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) / np.sqrt(2)
    return np.fft.irfft(spec, n)


def integrated_jitter(L, f_lo, f_hi, f_carrier, n=4000):
    """RMS jitter from integrating L(f) over [f_lo, f_hi]: sigma_t = sqrt(2 int L) / (2 pi fc)."""
    f = np.logspace(np.log10(f_lo), np.log10(f_hi), n)
    lin = 10 ** (L(f) / 10)
    area = np.trapezoid(lin, f)
    return np.sqrt(2 * area) / (2 * np.pi * f_carrier)


# ------------------------------------------------------------------- amplifier

def amp_poly(x, a1, a2=0.0, a3=0.0):
    return a1 * x + a2 * x**2 + a3 * x**3


def poly_iip3_dbm(a1, a3):
    """Input IP3 of y = a1 x + a3 x^3: A_IP3 = sqrt(4/3 |a1/a3|) (Razavi, RF Microelectronics)."""
    return vpk_to_dbm(np.sqrt(4 / 3 * abs(a1 / a3)))


def poly_p1db_in_dbm(a1, a3):
    """Input 1 dB compression: A_1dB = sqrt(0.145 |a1/a3|)."""
    return vpk_to_dbm(np.sqrt(0.145 * abs(a1 / a3)))


def tone_power(f_axis, p_dbm, f0, halfwidth_bins=3):
    """Sum the power of the bins around f0 (window main lobe) and return dBm."""
    i = int(np.argmin(np.abs(f_axis - f0)))
    sl = slice(max(0, i - halfwidth_bins), i + halfwidth_bins + 1)
    return 10 * np.log10(np.sum(10 ** (p_dbm[sl] / 10)) / enbw_bins())


def two_tone(amp, p_in_dbm, f1, f2, fs, n, rng=None, noise_dbm_hz=None):
    """Two equal tones through amp; returns dict of fundamental and IM3 output powers (dBm)."""
    t = np.arange(n) / fs
    x = tone(t, f1, p_in_dbm) + tone(t, f2, p_in_dbm, 0.7)
    y = amp(x)
    if noise_dbm_hz is not None:
        y = y + thermal_noise(n, fs, noise_dbm_hz, rng)
    w = get_window("blackmanharris", n)
    X = np.fft.rfft(y * w)
    vpk = 2 * np.abs(X) / np.sum(w)
    p = vpk_to_dbm(vpk + 1e-30)
    fa = np.fft.rfftfreq(n, 1 / fs)

    def at(fq):
        i = int(np.argmin(np.abs(fa - fq)))
        return float(p[i])

    return {"p_fund": at(f1), "p_im3_low": at(2 * f1 - f2), "p_im3_high": at(2 * f2 - f1),
            "f": fa, "p": p}


def iip3_from_two_tone(p_in, p_fund, p_im3):
    """IIP3 = Pin + (P_fund - P_IM3) / 2 (all per tone, dBm)."""
    return p_in + (p_fund - p_im3) / 2


# ----------------------------------------------------------------------- mixer

def spur_table(f_rf, f_lo, max_order=5, f_max=None):
    """All |m f_LO + n f_RF| products with |m| + |n| <= max_order (m, n integers, not both 0)."""
    rows = []
    for m in range(0, max_order + 1):
        for n in range(-max_order, max_order + 1):
            if m == 0 and n <= 0:
                continue
            if abs(m) + abs(n) > max_order:
                continue
            fq = abs(m * f_lo + n * f_rf)
            if fq == 0 or (f_max and fq > f_max):
                continue
            rows.append((m, n, fq))
        for n in range(-max_order, max_order + 1):
            pass
    # include negative m equivalents through |.| already; deduplicate by frequency + order
    seen, out = set(), []
    for m, n, fq in sorted(rows, key=lambda r: (abs(r[0]) + abs(r[1]), r[2])):
        key = round(fq / 1e3)
        if key in seen:
            continue
        seen.add(key)
        out.append({"m_lo": m, "n_rf": n, "f_Hz": fq, "order": abs(m) + abs(n)})
    return out


def diode_mixer(x_rf, x_lo, coeffs=(0.0, 1.0, 0.5, 0.2, 0.08, 0.03)):
    """Memoryless power-series mixer y = sum_k c_k (x_rf + x_lo)^k (k = 0..5)."""
    s = x_rf + x_lo
    return sum(c * s**k for k, c in enumerate(coeffs))


def find_peaks_db(f, p, threshold_db, min_sep_hz):
    idx = np.argsort(p)[::-1]
    peaks = []
    for i in idx:
        if p[i] < threshold_db:
            break
        if all(abs(f[i] - f[j]) > min_sep_hz for j in peaks):
            peaks.append(i)
    return sorted(peaks)
