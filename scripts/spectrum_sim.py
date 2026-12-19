"""Simulated spectrum-analysis study (software signals only; no spectrum analyser used).

1. RBW: displayed noise level vs RBW, tone level independence, two-tone resolution
2. log vs power averaging (2.51 dB noise under-read) and video-bandwidth smoothing
3. oscillator phase noise: synthesised from an L(f) profile, re-measured, RMS jitter
4. amplifier: P1dB and two-tone IP3 extraction vs the polynomial's analytic values
5. mixer: spur table m*LO + n*RF and identification of every simulated spur
Writes results/spectrum/spectrum.json and results/plots/spectrum_*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rfma import spectrum as sa  # noqa: E402

OUT = ROOT / "results" / "spectrum"
PLOTS = ROOT / "results" / "plots"


def rnd(x, n=2):
    return float(np.round(x, n))


def rbw_study(rng):
    fs, n = 1.0e9, 2**21
    t = np.arange(n) / fs
    noise_density = -150.0  # dBm/Hz
    x = sa.tone(t, 100e6, -30.0) + sa.thermal_noise(n, fs, noise_density, rng)
    rows = []
    for rbw in (1e6, 300e3, 100e3, 30e3, 10e3):
        f, p, rbw_act, k = sa.spectrum(x, fs, rbw)
        _, plog, _, _ = sa.spectrum(x, fs, rbw, detector="log")
        nb = (f > 200e6) & (f < 400e6)
        rows.append({
            "rbw_Hz": rbw_act, "segments": k,
            "noise_power_avg_dBm": rnd(np.mean(p[nb])),
            "noise_log_avg_dBm": rnd(np.mean(plog[nb])),
            "noise_expected_dBm": rnd(noise_density + 10 * np.log10(rbw_act)),
            "tone_peak_dBm": rnd(p[np.argmin(np.abs(f - 100e6))], 3),
            "density_from_trace_dBm_Hz": rnd(sa.noise_density_dbm_hz(np.mean(p[nb]), rbw_act)),
        })
    r = np.array([[q["rbw_Hz"], q["noise_power_avg_dBm"]] for q in rows])
    slope = np.polyfit(np.log10(r[:, 0]), r[:, 1], 1)[0]
    bias = np.mean([q["noise_log_avg_dBm"] - q["noise_power_avg_dBm"] for q in rows])
    tones = [q["tone_peak_dBm"] for q in rows]

    # two tones 50 kHz apart: resolved if the dip between them is > 3 dB
    y = sa.tone(t, 100e6, -30.0) + sa.tone(t, 100.05e6, -30.0, 1.0) + sa.thermal_noise(n, fs, -150, rng)
    res = {}
    traces = {}
    for rbw in (100e3, 30e3, 10e3):
        f, p, ra, _ = sa.spectrum(y, fs, rbw)
        m = (f > 99.9e6) & (f < 100.15e6)
        i1, i2 = np.argmin(np.abs(f - 100e6)), np.argmin(np.abs(f - 100.05e6))
        dip = min(p[i1], p[i2]) - p[(i1 + i2) // 2] if i2 - i1 > 1 else 0.0
        res[f"{int(rbw / 1e3)}k"] = {"dip_dB": rnd(dip), "resolved": bool(dip > 3)}
        traces[rbw] = (f[m], p[m])

    # VBW: trace smoothing reduces the dB spread of the noise floor
    f, plog, ra, _ = sa.spectrum(x, fs, 100e3, detector="log", max_segments=1)
    nb = (f > 200e6) & (f < 400e6)
    vbw = {}
    for ratio in (1.0, 0.3, 0.1, 0.03):
        tr = sa.video_filter(plog, ra, ra * ratio, f[1] - f[0])
        vbw[str(ratio)] = rnd(np.std(tr[nb]), 3)
    out = {"noise_density_dBm_Hz": noise_density, "tone_dBm": -30.0, "rows": rows,
           "noise_slope_dB_per_decade_rbw": rnd(slope, 3), "log_avg_bias_dB": rnd(bias, 3),
           "log_avg_bias_theory_dB": rnd(sa.LOG_AVG_BIAS_DB, 3),
           "tone_level_spread_dB": rnd(max(tones) - min(tones), 3),
           "two_tone_50kHz_resolution": res, "vbw_ratio_vs_noise_std_dB": vbw}
    return out, traces


def phase_noise_study(rng):
    fs, n, fc = 200e6, 2**22, 50e6
    prof = [(1e3, -70), (1e4, -95), (1e5, -115), (1e6, -135), (1e7, -145), (2e7, -145), (4e7, -220), (1e8, -220)]
    L = sa.phase_noise_profile(prof)
    phi = sa.synth_phase_noise(n, fs, L, rng)
    t = np.arange(n) / fs
    x = sa.dbm_to_vpk(0.0) * np.cos(2 * np.pi * fc * t + phi)
    f, p, rbw, k = sa.spectrum(x, fs, 1e3, window="blackmanharris")
    pc = p[np.argmin(np.abs(f - fc))]
    meas = {}
    for off in (1e4, 3e4, 1e5, 1e6, 1e7):
        sel = (f > fc + off * 0.9) & (f < fc + off * 1.1)
        lm = 10 * np.log10(np.mean(10 ** (p[sel] / 10))) - pc - 10 * np.log10(rbw)
        meas[f"{off:.0e}"] = {"spec_dBc_Hz": rnd(float(L(off)), 1), "measured_dBc_Hz": rnd(lm, 2)}
    # RMS jitter: integrate the profile vs band-limit the synthesised phase itself
    j_prof = sa.integrated_jitter(L, 1e4, 1e7, fc)
    P = np.fft.rfft(phi)
    fr = np.fft.rfftfreq(n, 1 / fs)
    P[(fr < 1e4) | (fr > 1e7)] = 0
    j_sim = np.std(np.fft.irfft(P, n)) / (2 * np.pi * fc)
    out = {"carrier_Hz": fc, "rbw_Hz": rnd(rbw, 1), "segments": k, "profile": prof, "offsets": meas,
           "rms_jitter_1e4_1e7_profile_fs": rnd(j_prof * 1e15, 1),
           "rms_jitter_1e4_1e7_synth_fs": rnd(j_sim * 1e15, 1),
           "note": "profile rolled off above 20 MHz offset so sidebands do not alias past fs/2"}
    return out, (f - fc, p - pc - 10 * np.log10(rbw), L)


def amplifier_study():
    a1 = 10.0  # 20 dB voltage gain
    iip3_target = -5.0
    A = sa.dbm_to_vpk(iip3_target)
    a3 = -4 / 3 * a1 / A**2
    a2 = 0.3
    amp = lambda x: sa.amp_poly(x, a1, a2, a3)  # noqa: E731
    fs, n = 1.024e9, 2**16
    t = np.arange(n) / fs
    pins = np.arange(-40.0, -1.0, 1.0)
    pout = []
    for pin in pins:
        y = amp(sa.tone(t, 100e6, pin))
        X = np.fft.rfft(y) / n * 2
        pout.append(sa.vpk_to_dbm(np.abs(X[int(100e6 / fs * n)])))
    pout = np.array(pout)
    gain = pout - pins
    g0 = gain[0]
    drop = g0 - gain
    k = int(np.argmax(drop >= 1.0))  # first point past 1 dB compression (cubic model folds over later)
    p1 = pins[k - 1] + (1.0 - drop[k - 1]) * (pins[k] - pins[k - 1]) / (drop[k] - drop[k - 1])
    two = []
    for pin in (-40.0, -35.0, -30.0, -25.0, -20.0, -15.0, -10.0):
        r = sa.two_tone(amp, pin, 100e6, 101e6, fs, n)
        two.append({"pin_dBm": pin, "p_fund_dBm": rnd(r["p_fund"], 3), "p_im3_dBm": rnd(r["p_im3_low"], 3),
                    "iip3_extracted_dBm": rnd(sa.iip3_from_two_tone(pin, r["p_fund"], r["p_im3_low"]), 3)})
    lo = [q for q in two if q["pin_dBm"] <= -25]
    slope = np.polyfit([q["pin_dBm"] for q in lo], [q["p_im3_dBm"] for q in lo], 1)[0]
    out = {"model": "y = a1 x + a2 x^2 + a3 x^3", "a1": a1, "a2": a2, "a3": rnd(a3, 4),
           "small_signal_gain_dB": rnd(g0, 3),
           "iip3_analytic_dBm": rnd(sa.poly_iip3_dbm(a1, a3), 3),
           "p1db_in_analytic_dBm": rnd(sa.poly_p1db_in_dbm(a1, a3), 3),
           "p1db_in_simulated_dBm": rnd(p1, 3),
           "iip3_minus_p1db_dB": rnd(sa.poly_iip3_dbm(a1, a3) - p1, 3),
           "im3_slope_dB_per_dB": rnd(slope, 3), "two_tone": two}
    r = sa.two_tone(amp, -25.0, 100e6, 101e6, fs, n)
    return out, (pins, pout, r)


def mixer_study():
    fs, n = 40.96e9, 2**16
    t = np.arange(n) / fs
    f_rf, f_lo = 2.45e9, 2.2e9
    y = sa.diode_mixer(sa.tone(t, f_rf, -30.0), sa.tone(t, f_lo, 7.0))
    w = np.hanning(n)
    X = np.fft.rfft(y * w)
    p = sa.vpk_to_dbm(2 * np.abs(X) / np.sum(w) + 1e-30)
    f = np.fft.rfftfreq(n, 1 / fs)
    table = sa.spur_table(f_rf, f_lo, max_order=5, f_max=fs / 2)
    pk = sa.find_peaks_db(f, p, -120.0, 5e6)
    pk = [i for i in pk if f[i] > 1e6]
    ident, rows = 0, []
    for i in pk:
        cand = [s for s in table if abs(s["f_Hz"] - f[i]) < 1.5 * fs / n]
        if cand:
            ident += 1
            c = min(cand, key=lambda s: s["order"])
            rows.append({"f_MHz": rnd(f[i] / 1e6, 3), "p_dBm": rnd(p[i], 1), "m_lo": c["m_lo"], "n_rf": c["n_rf"]})
        else:
            rows.append({"f_MHz": rnd(f[i] / 1e6, 3), "p_dBm": rnd(p[i], 1), "m_lo": None, "n_rf": None})
    i_if = int(np.argmin(np.abs(f - 250e6)))
    out = {"f_rf_GHz": 2.45, "p_rf_dBm": -30.0, "f_lo_GHz": 2.2, "p_lo_dBm": 7.0,
           "mixer": "power series sum c_k (v_rf + v_lo)^k, c = (0, 1, 0.5, 0.2, 0.08, 0.03)",
           "if_MHz": 250.0, "if_dBm": rnd(p[i_if], 2), "conversion_gain_dB": rnd(p[i_if] + 30.0, 2),
           "peaks_above_-120dBm": len(pk), "peaks_identified": ident,
           "strongest": sorted(rows, key=lambda r: -r["p_dBm"])[:12]}
    return out, (f, p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rbw, traces = rbw_study(rng)
    pn, (fo, lmeas, L) = phase_noise_study(rng)
    amp, (pins, pout, r2) = amplifier_study()
    mix, (fm, pm) = mixer_study()
    res = {"note": "all signals simulated in software; no spectrum analyser was used",
           "rbw_vbw": rbw, "phase_noise": pn, "amplifier": amp, "mixer": mix}
    (OUT / "spectrum.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for rb, (f, p) in traces.items():
        ax[0, 0].plot((f - 100e6) / 1e3, p, label=f"RBW {rb / 1e3:.0f} kHz")
    ax[0, 0].set_xlabel("offset from 100 MHz (kHz)"), ax[0, 0].set_ylabel("dBm / RBW")
    ax[0, 0].set_title("Two tones 50 kHz apart vs RBW"), ax[0, 0].legend(fontsize=8)
    sel = (fo > 2e3) & (fo < 2e7)
    ax[0, 1].semilogx(fo[sel], lmeas[sel], lw=0.6, label="simulated, measured with FFT analyser")
    ff = np.logspace(3, 7.3, 100)
    ax[0, 1].semilogx(ff, L(ff), "k--", label="specified L(f)")
    ax[0, 1].set_ylim(-160, -60), ax[0, 1].set_xlabel("offset (Hz)"), ax[0, 1].set_ylabel("dBc/Hz")
    ax[0, 1].set_title("Oscillator phase noise (simulated)"), ax[0, 1].legend(fontsize=8)
    ax[1, 0].plot(pins, pout, label="Pout (fundamental)")
    ax[1, 0].plot(pins, pins + amp["small_signal_gain_dB"], "k:", label="linear")
    tt = amp["two_tone"]
    ax[1, 0].plot([q["pin_dBm"] for q in tt], [q["p_im3_dBm"] for q in tt], "o-", label="IM3 (two-tone)")
    ax[1, 0].axvline(amp["iip3_analytic_dBm"], color="C3", ls="--", label="analytic IIP3")
    ax[1, 0].set_xlabel("Pin per tone (dBm)"), ax[1, 0].set_ylabel("Pout (dBm)"), ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_title("Amplifier compression and IM3")
    sel = fm < 12e9
    ax[1, 1].plot(fm[sel] / 1e9, pm[sel], lw=0.6)
    for s in mix["strongest"][:6]:
        ax[1, 1].annotate(f"{s['m_lo']}LO{s['n_rf']:+d}RF", (s["f_MHz"] / 1e3, s["p_dBm"]), fontsize=7)
    ax[1, 1].set_ylim(-160, 20), ax[1, 1].set_xlabel("f (GHz)"), ax[1, 1].set_ylabel("dBm")
    ax[1, 1].set_title("Mixer output spurs (simulated)")
    fig.tight_layout()
    fig.savefig(PLOTS / "spectrum_study.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
