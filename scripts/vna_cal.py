"""Synthetic VNA calibration study (SOLT, 8-term with switch terms, multiline TRL).

Every "measurement" here is SYNTHETIC: generated from a random 8-term + switch-term error
model with receiver noise and cable drift (rfma.vna). The DUT is the analytic model of the
stepped-impedance low-pass filter from rfma.filters. Writes results/vna/vna_cal.json and
results/plots/vna_*.png.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skrf as rf
from skrf.calibration import SOLT, EightTerm, NISTMultilineTRL, OnePort
from skrf.network import two_port_reflect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rfma import filters as fl  # noqa: E402
from rfma import vna  # noqa: E402
from rfma.microstrip import RO4003C  # noqa: E402

OUT = ROOT / "results" / "vna"
PLOTS = ROOT / "results" / "plots"
FREQ = rf.Frequency(0.5, 6.0, 221, "GHz")


def dut_network():
    g = fl.chebyshev_g(5, 0.5)
    secs = fl.stepped_impedance_lpf(g, 3.0e9, RO4003C)
    return rf.Network(frequency=FREQ, s=fl.lpf_sparams(secs, RO4003C, FREQ.f), name="LPF (analytic model)")


def s21_db_err(a, b):
    return float(np.max(np.abs(20 * np.log10(np.abs(a.s[:, 1, 0])) - 20 * np.log10(np.abs(b.s[:, 1, 0])))))


def metrics(cal_dut, truth, band=None):
    m = np.ones(len(FREQ.f), bool) if band is None else (FREQ.f >= band[0]) & (FREQ.f <= band[1])
    d = np.abs(cal_dut.s - truth.s)[m]
    pb = FREQ.f <= 2.5e9  # filter passband, where |S21| dB error is meaningful
    return {
        "max_abs_err_S": float(f"{d.max():.3e}"),
        "max_abs_err_S11": float(f"{d[:, 0, 0].max():.3e}"),
        "max_abs_err_S21": float(f"{d[:, 1, 0].max():.3e}"),
        "max_S21_dB_err_passband": float(f"{s21_db_err(cal_dut[pb], truth[pb]):.3e}"),
    }


def solt(model, kit_true, kit_defined, rng, dut, drift=None):
    t = kit_true.ideals(FREQ)
    d = kit_defined.ideals(FREQ)
    names = ["short", "open", "load", "thru"]
    meas = [model.measure(t[n], rng) for n in names]
    cal = SOLT(measured=meas, ideals=[d[n] for n in names])
    cal.run()
    return cal.apply_cal(model.measure(dut, rng, drift)), cal


def eight_term(model, kit, rng, dut):
    t = kit.ideals(FREQ)
    names = ["short", "open", "load", "thru"]
    meas = [model.measure(t[n], rng) for n in names]
    noise = lambda n: n.s + model.noise * (rng.normal(size=n.s.shape) + 1j * rng.normal(size=n.s.shape)) / np.sqrt(2)  # noqa: E731
    gf = rf.Network(frequency=FREQ, s=noise(model.gamma_f))
    gr = rf.Network(frequency=FREQ, s=noise(model.gamma_r))
    cal = EightTerm(measured=meas, ideals=[t[n] for n in names], switch_terms=(gf, gr))
    cal.run()
    return cal.apply_cal(model.measure(dut, rng))


def trl(model, rng, dut, line_z0_true=50.0):
    eeff = 2.1
    gamma = 1j * 2 * np.pi * FREQ.f * np.sqrt(eeff) / 299_792_458.0 + 0.3 * np.sqrt(FREQ.f / 1e9)  # Np/m
    med_true = rf.media.DefinedGammaZ0(FREQ, z0_port=50.0, z0=line_z0_true, gamma=gamma)
    lengths = [0.0, 0.015, 0.060]
    thru = med_true.line(lengths[0], "m")
    lines = [med_true.line(x, "m") for x in lengths[1:]]
    short = rf.Network(frequency=FREQ, s=-np.ones(len(FREQ.f)) * np.exp(-2j * 2 * np.pi * FREQ.f * 5e-12))
    refl = two_port_reflect(short, short)
    meas = [model.measure(n, rng) for n in [thru, refl, *lines]]
    noise = lambda n: n.s + model.noise * (rng.normal(size=n.s.shape) + 1j * rng.normal(size=n.s.shape)) / np.sqrt(2)  # noqa: E731
    gf = rf.Network(frequency=FREQ, s=noise(model.gamma_f))
    gr = rf.Network(frequency=FREQ, s=noise(model.gamma_r))
    cal = NISTMultilineTRL(measured=meas, Grefls=[-1], l=lengths, er_est=eeff, switch_terms=(gf, gr),
                           z0_ref=50, z0_line=50, c0=None)
    cal.run()
    return cal.apply_cal(model.measure(dut, rng))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    dut = dut_network()
    model = vna.make_vna(FREQ, seed=1, noise=1e-3)
    kit = vna.KitDefinition()
    res = {"note": "all measurements synthetic (random 12-term error model, noise std 1e-3, no instrument)",
           "freq_GHz": [0.5, 6.0, 221]}

    rng = np.random.default_rng(10)
    raw = model.measure(dut, rng)
    res["uncorrected"] = metrics(raw, dut)

    rng = np.random.default_rng(11)
    c_solt, cal = solt(model, kit, kit, rng, dut)
    res["SOLT"] = metrics(c_solt, dut)
    # recovered error terms vs truth (directivity e00 of port 1)
    e00_true = model.X.s[:, 0, 0]
    res["SOLT_directivity_err_max"] = float(f"{np.max(np.abs(cal.coefs['forward directivity'] - e00_true)):.3e}")

    rng = np.random.default_rng(12)
    res["EightTerm_switch_terms"] = metrics(eight_term(model, kit, rng, dut), dut)
    rng = np.random.default_rng(13)
    c_trl = trl(model, rng, dut)
    res["NIST_multiline_TRL"] = metrics(c_trl, dut)

    # noise-only Monte-Carlo of SOLT (20 seeds) and a noiseless run (algebraic check)
    errs = []
    for s in range(20):
        c, _ = solt(model, kit, kit, np.random.default_rng(100 + s), dut)
        errs.append(np.max(np.abs(c.s - dut.s)))
    res["SOLT_noise_mc_20_seeds"] = {"median_max_abs_err": float(f"{np.median(errs):.3e}"),
                                     "worst_max_abs_err": float(f"{np.max(errs):.3e}")}
    clean = vna.VNAModel(model.X, model.Y, model.gamma_f, model.gamma_r, noise=0.0)
    c0, _ = solt(clean, kit, kit, np.random.default_rng(0), dut)
    res["SOLT_noiseless_max_abs_err"] = float(f"{np.max(np.abs(c0.s - dut.s)):.3e}")

    # drift after calibration
    rng = np.random.default_rng(14)
    c_drift, _ = solt(model, kit, kit, rng, dut, drift={"phase_deg": 2.0, "mag_db": 0.05})
    res["SOLT_with_port2_cable_drift_2deg_0p05dB"] = metrics(c_drift, dut)

    # sensitivity to errors in the standard definitions (truth differs from what the solver assumes)
    sens = {}
    cases = {
        "open_C0_+10fF": replace(kit, open_c0=kit.open_c0 + 10e-15),
        "short_delay_+2ps": replace(kit, short_delay=kit.short_delay + 2e-12),
        "load_51ohm": replace(kit, load_r=51.0),
        "load_0p1nH": replace(kit, load_l=0.1e-9),
    }
    for name, true_kit in cases.items():
        c, _ = solt(clean, true_kit, kit, np.random.default_rng(0), dut)
        sens[name] = metrics(c, dut)
    c_trl_z = trl(clean, np.random.default_rng(0), dut, line_z0_true=50.5)
    sens["TRL_line_Z0_50p5ohm"] = metrics(c_trl_z, dut)
    res["definition_sensitivity_noiseless"] = sens

    # one-port OSL: own closed-form solver vs scikit-rf OnePort on the DUT S11 (port 2 matched)
    t = kit.ideals(FREQ)
    rng = np.random.default_rng(15)
    X = model.X
    def meas1(n):  # noqa: E301
        m = (X ** n)
        return m.s[:, 0, 0] + model.noise * (rng.normal(size=len(FREQ.f)) + 1j * rng.normal(size=len(FREQ.f))) / np.sqrt(2)
    stds = ["open1", "short1", "load1"]
    gm = np.array([meas1(t[n]) for n in stds])
    ga = np.array([t[n].s[:, 0, 0] for n in stds])
    e00, e11, de = vna.one_port_osl(gm, ga)
    dut1 = rf.Network(frequency=FREQ, s=dut.s[:, 0, 0], name="dut s11")
    gm_dut = meas1(dut1)
    mine = vna.one_port_correct(gm_dut, e00, e11, de)
    op = OnePort(measured=[rf.Network(frequency=FREQ, s=g) for g in gm], ideals=[t[n] for n in stds])
    op.run()
    sk = op.apply_cal(rf.Network(frequency=FREQ, s=gm_dut)).s[:, 0, 0]
    res["one_port_osl"] = {"max_abs_diff_vs_skrf": float(f"{np.max(np.abs(mine - sk)):.2e}"),
                           "max_abs_err_vs_truth": float(f"{np.max(np.abs(mine - dut1.s[:, 0, 0])):.3e}"),
                           "e00_max_abs_err": float(f"{np.max(np.abs(e00 - X.s[:, 0, 0])):.3e}")}
    (OUT / "vna_cal.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    f = FREQ.f / 1e9
    db = lambda x: 20 * np.log10(np.abs(x))  # noqa: E731
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(f, db(dut.s[:, 1, 0]), "k-", lw=2, label="truth |S21|")
    ax[0].plot(f, db(raw.s[:, 1, 0]), "C3-", label="raw (uncorrected)")
    ax[0].plot(f, db(c_solt.s[:, 1, 0]), "C0--", label="SOLT corrected")
    ax[0].plot(f, db(c_trl.s[:, 1, 0]), "C2:", label="multiline TRL corrected")
    ax[0].plot(f, db(dut.s[:, 0, 0]), "k-", lw=1, alpha=0.5, label="truth |S11|")
    ax[0].plot(f, db(c_solt.s[:, 0, 0]), "C0--", lw=1, alpha=0.6)
    ax[0].set_ylim(-70, 5), ax[0].set_xlabel("f (GHz)"), ax[0].set_ylabel("dB"), ax[0].legend(fontsize=7)
    ax[0].set_title("Synthetic VNA: filter DUT")
    for c, lab in ((raw, "raw"), (c_solt, "SOLT"), (c_trl, "TRL"), (c_drift, "SOLT + cable drift")):
        ax[1].semilogy(f, np.abs(c.s[:, 1, 0] - dut.s[:, 1, 0]), label=lab)
    ax[1].axhline(1e-3, color="k", ls=":", label="noise std")
    ax[1].set_xlabel("f (GHz)"), ax[1].set_ylabel("|S21 - truth|"), ax[1].legend(fontsize=7)
    names = list(sens)
    ax[2].barh(names, [sens[n]["max_abs_err_S11"] for n in names], color="C1")
    ax[2].set_xscale("log"), ax[2].set_xlabel("max |S11 error| (noiseless)")
    ax[2].set_title("Standard-definition errors")
    fig.tight_layout()
    fig.savefig(PLOTS / "vna_calibration.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
