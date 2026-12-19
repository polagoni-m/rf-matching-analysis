"""S-parameter analysis of public Touchstone files (scikit-rf documentation data, BSD-3-Clause).

A. MSL100/MSL200: two FR-4 microstrip lines measured by the scikit-rf example author on an
   Anritsu MS46524B (third-party data). Multiline eps_eff and loss, fit of the microstrip
   model in rfma.microstrip, quality checks, TDR, renormalisation to 75 ohm.
B. diff_2xthru / diff_fdf / diff_dut: simulated 4-port coupled-microstrip example data from
   the scikit-rf IEEE P370 example. Mixed-mode conversion, IEEE P370 2x-thru de-embedding
   against the known DUT, quality checks.
Writes results/sparam/*.json and results/plots/sparam_*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skrf as rf
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rfma import microstrip as ms  # noqa: E402
from rfma import sparam as sp  # noqa: E402

DATA = ROOT / "data" / "scikit-rf"
OUT = ROOT / "results" / "sparam"
PLOTS = ROOT / "results" / "plots"


def r(x, n=4):
    return float(np.round(x, n))


def part_a():
    m100 = rf.Network(str(DATA / "MSL100.s2p"))["1-5000mhz"]
    m200 = rf.Network(str(DATA / "MSL200.s2p"))["1-5000mhz"]
    f = m100.f
    eeff_meas, loss_meas = sp.multiline_eeff_loss(m100.s[:, 1, 0], m200.s[:, 1, 0], f, 0.1)

    # fit er and tan(delta) of the rfma microstrip model over 0.5-5 GHz (W 3.00 mm, H 1.55 mm, T 50 um)
    band = f >= 0.5e9
    fb = f[band]

    def model(p):
        sub = ms.Substrate("fit", er=p[0], tand=p[1], h=1.55e-3, t=50e-6, sigma=1 / 1.712e-8, rough=0.15e-6)
        return ms.microstrip(3.0e-3, sub, fb)

    def resid(p):
        m = model(p)
        return np.r_[(m.eeff - eeff_meas[band]) / 0.01, (m.loss_db_per_m - loss_meas[band]) / 1.0]

    fit = least_squares(resid, [4.4, 0.02], bounds=([3.5, 1e-4], [5.5, 0.06]))
    er_fit, tand_fit = fit.x
    mfit = model(fit.x)
    rms_eeff = np.sqrt(np.mean((mfit.eeff - eeff_meas[band]) ** 2))
    rms_loss = np.sqrt(np.mean((mfit.loss_db_per_m - loss_meas[band]) ** 2))

    # quality checks
    def qc(n):
        return {
            "max_sigma": r(sp.passivity_margin(n.s).max(), 5),
            "max_reciprocity_err": r(sp.reciprocity_error(n.s).max(), 5),
            "causality_energy_frac_s21": float(f"{sp.causality_metric(n.s[:, 1, 0], n.f):.3e}"),
        }

    raw100 = rf.Network(str(DATA / "MSL100.s2p"))
    fd = rf.calibration.deembedding.IEEEP370_FD_QM()
    qm = fd.check_se_quality(raw100)
    p370 = {k: {kk: (float(vv) if np.isscalar(vv) and not isinstance(vv, str) else str(vv)) for kk, vv in v.items()}
            for k, v in qm.items()}

    # TDR impedance of MSL100 (port 1) and model prediction for the line
    t, z = sp.tdr_impedance(m100.s[:, 0, 0], f)
    z0_model = float(ms.microstrip(3.0e-3, ms.Substrate("fit", er_fit, tand_fit, 1.55e-3, 50e-6), [1e9]).z0[0])
    # plateau: median over the line round-trip window (one-way delay ~ 0.1 m * sqrt(eeff) / c)
    tau = 0.1 * np.sqrt(np.median(eeff_meas[band])) / 3e8
    win = (t > 0.35 * 2 * tau) & (t < 0.85 * 2 * tau)
    z_plateau = float(np.median(z[win]))

    # renormalisation to 75 ohm, own implementation vs scikit-rf
    s75 = np.array([sp.renormalize(s, 50.0, 75.0) for s in m100.s])
    n75 = m100.copy()
    n75.renormalize(75)
    renorm_err = float(np.max(np.abs(s75 - n75.s)))
    back = np.array([sp.renormalize(s, 75.0, 50.0) for s in s75])
    i245 = int(np.argmin(np.abs(f - 2.45e9)))

    out = {
        "data": "MSL100/MSL200 FR-4 microstrip, third-party measurement (scikit-rf docs, BSD-3-Clause)",
        "fit_band_GHz": [0.5, 5.0],
        "fit_er": r(er_fit), "fit_tand": r(tand_fit, 5),
        "rms_eeff_residual": r(rms_eeff, 5), "rms_loss_residual_dB_per_m": r(rms_loss, 3),
        "eeff_meas_1GHz": r(np.interp(1e9, f, eeff_meas)), "eeff_model_1GHz": r(np.interp(1e9, fb, mfit.eeff)),
        "loss_meas_dB_per_m_2p45GHz": r(np.interp(2.45e9, f, loss_meas), 3),
        "loss_model_dB_per_m_2p45GHz": r(np.interp(2.45e9, fb, mfit.loss_db_per_m), 3),
        "msl100_quality": qc(m100), "msl100_ieee_p370_fd_qm": p370,
        "tdr_line_plateau_ohm": r(z_plateau, 2), "model_z0_ohm": r(z0_model, 2),
        "renorm_max_abs_diff_vs_skrf": float(f"{renorm_err:.2e}"),
        "renorm_round_trip_err": float(f"{np.max(np.abs(back - m100.s)):.2e}"),
        "s11_dB_2p45GHz_50ohm": r(20 * np.log10(abs(m100.s[i245, 0, 0])), 2),
        "s11_dB_2p45GHz_75ohm": r(20 * np.log10(abs(s75[i245, 0, 0])), 2),
    }

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(f / 1e9, eeff_meas, label="multiline from measured MSL100/200")
    ax[0].plot(fb / 1e9, mfit.eeff, "k--", label=f"rfma model fit (er {er_fit:.3f})")
    ax[0].set_ylim(3, 4)
    ax[0].set_xlabel("f (GHz)"), ax[0].set_ylabel("eps_eff"), ax[0].legend(fontsize=8)
    ax[1].plot(f / 1e9, loss_meas, label="measured (difference of lines)")
    ax[1].plot(fb / 1e9, mfit.loss_db_per_m, "k--", label=f"model (tan d {tand_fit:.4f})")
    ax[1].set_xlabel("f (GHz)"), ax[1].set_ylabel("loss (dB/m)"), ax[1].legend(fontsize=8)
    ax[2].plot(t * 1e9, z)
    ax[2].axhline(z0_model, color="k", ls="--", label=f"model Z0 {z0_model:.1f} ohm")
    ax[2].set_xlim(-0.5, 2.5)
    ax[2].set_xlabel("round-trip time (ns)"), ax[2].set_ylabel("TDR impedance (ohm)"), ax[2].legend(fontsize=8)
    ax[2].set_title("MSL100 port-1 TDR")
    fig.tight_layout()
    fig.savefig(PLOTS / "sparam_msl_multiline_tdr.png", dpi=130)
    plt.close(fig)
    return out


def part_b():
    tx = rf.Network(str(DATA / "diff_2xthru.s4p"))
    fdf = rf.Network(str(DATA / "diff_fdf.s4p"))
    dut = rf.Network(str(DATA / "diff_dut.s4p"))
    f = dut.f
    pairs = [(0, 1), (2, 3)]  # (P, N) on each side; ports 1-3 and 2-4 are the two lines
    mm_mine = sp.se_to_mm(dut.s, pairs)
    g = dut.copy()
    g.se2gmm(p=2)
    mm_err = float(np.max(np.abs(mm_mine - g.s)))
    rt_err = float(np.max(np.abs(sp.mm_to_se(mm_mine, pairs) - dut.s)))

    def mm(n):
        x = n.copy()
        x.se2gmm(p=2)
        return x

    # the files already use the 'second' (left-to-right: 0,1 | 2,3) order that scikit-rf P370 expects
    res = {}
    dut_mm = mm(dut)
    for name, cls in (("NZC", rf.calibration.deembedding.IEEEP370_MM_NZC_2xThru),
                      ("ZC", rf.calibration.deembedding.IEEEP370_MM_ZC_2xThru)):
        kw = {"dummy_2xthru": tx, "name": name, "port_order": "second"}
        if name == "ZC":
            kw["dummy_fix_dut_fix"] = fdf
        dm = cls(**kw)
        de = dm.deembed(fdf)
        de_mm = mm(de)
        res[name] = de_mm
    raw_mm = mm(fdf)

    def err(x):
        sdd21 = 20 * np.log10(np.abs(x.s[:, 1, 0]))
        tdd21 = 20 * np.log10(np.abs(dut_mm.s[:, 1, 0]))
        return {
            "max_abs_dSdd21_dB": r(np.max(np.abs(sdd21 - tdd21)), 3),
            "max_abs_dSdd11": r(np.max(np.abs(x.s[:, 0, 0] - dut_mm.s[:, 0, 0])), 4),
            "max_abs_dSdd21_complex": r(np.max(np.abs(x.s[:, 1, 0] - dut_mm.s[:, 1, 0])), 4),
        }

    i5 = int(np.argmin(np.abs(f - 5e9)))
    out = {
        "data": "diff_2xthru/diff_fdf/diff_dut: simulated coupled microstrip example data (scikit-rf docs, BSD-3-Clause)",
        "port_pairs_0based": pairs,
        "mixed_mode_max_abs_diff_vs_skrf": float(f"{mm_err:.2e}"),
        "mixed_mode_round_trip_err": float(f"{rt_err:.2e}"),
        "dut_Sdd21_dB_5GHz": r(20 * np.log10(abs(dut_mm.s[i5, 1, 0])), 3),
        "dut_Scc21_dB_5GHz": r(20 * np.log10(abs(dut_mm.s[i5, 3, 2])), 3),
        "dut_max_Scd21_dB": r(20 * np.log10(np.max(np.abs(dut_mm.s[:, 3, 0])) + 1e-30), 1),
        "raw_fdf_vs_dut": err(raw_mm),
        "deembedded_NZC_vs_dut": err(res["NZC"]),
        "deembedded_ZC_vs_dut": err(res["ZC"]),
        "deembedded_NZC_quality": {
            "max_sigma": r(sp.passivity_margin(res["NZC"].s).max(), 4),
            "max_reciprocity_err": float(f"{sp.reciprocity_error(res['NZC'].s).max():.2e}"),
        },
        "dut_quality": {
            "max_sigma": r(sp.passivity_margin(dut.s).max(), 5),
            "max_reciprocity_err": float(f"{sp.reciprocity_error(dut.s).max():.2e}"),
            "causality_energy_frac_s31": float(f"{sp.causality_metric(dut.s[:, 2, 0], f):.3e}"),
        },
    }
    # a deliberately non-causal response (S21 time-advanced by 0.5 ns) must be flagged
    adv = dut.s[:, 2, 0] * np.exp(+2j * np.pi * f * (2 * 0.5e-9 + 0.25e-9))
    out["noncausal_check_energy_frac"] = float(f"{sp.causality_metric(adv, f):.3e}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for x, lab, st in ((dut_mm, "DUT truth", "k-"), (raw_mm, "fixture-DUT-fixture", "C1-"),
                       (res["NZC"], "de-embedded P370 NZC", "C0--"), (res["ZC"], "de-embedded P370 ZC", "C2:")):
        ax[0].plot(f / 1e9, 20 * np.log10(np.abs(x.s[:, 1, 0])), st, label=lab)
        ax[1].plot(f / 1e9, 20 * np.log10(np.abs(x.s[:, 0, 0])), st, label=lab)
    ax[0].set_ylabel("|Sdd21| (dB)"), ax[1].set_ylabel("|Sdd11| (dB)")
    for a in ax:
        a.set_xlabel("f (GHz)"), a.grid(alpha=0.3), a.legend(fontsize=8)
    fig.suptitle("Mixed-mode de-embedding (simulated scikit-rf example data)")
    fig.tight_layout()
    fig.savefig(PLOTS / "sparam_mixed_mode_deembed.png", dpi=130)
    plt.close(fig)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    a = part_a()
    (OUT / "msl_measured.json").write_text(json.dumps(a, indent=2))
    b = part_b()
    (OUT / "mixed_mode_deembed.json").write_text(json.dumps(b, indent=2))
    print(json.dumps({"A": a, "B": b}, indent=2))


if __name__ == "__main__":
    main()
