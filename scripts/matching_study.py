"""Matching-network design study at 915 MHz and 2.45 GHz (simulation only).

Loads are representative equivalent circuits, not specific devices:
  A (915 MHz):  series 15 ohm + C giving -35 ohm at 915 MHz (small-antenna-like, capacitive)
  B (2.45 GHz): 150 ohm || 1.0 pF (an RF IC input-like load)
  C (2.45 GHz): 12.5 ohm resistive (transformer study, PA-output-like impedance level)
Component parasitics are representative 0402 values (rfma.matching.Parasitics).
Writes results/matching/matching.json and results/plots/matching_*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skrf as rf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rfma import matching as mt  # noqa: E402
from rfma import microstrip as ms  # noqa: E402
from rfma import tline as tl  # noqa: E402

OUT = ROOT / "results" / "matching"
PLOTS = ROOT / "results" / "plots"
PAR = mt.Parasitics()


def r(x, n=3):
    return float(np.round(x, n))


def load_a(f):
    c = 1 / (2 * np.pi * 915e6 * 35.0)
    return 15.0 + 1 / (1j * 2 * np.pi * np.asarray(f) * c)


def load_b(f):
    zc = 1 / (1j * 2 * np.pi * np.asarray(f) * 1.0e-12)
    return 150.0 * zc / (150.0 + zc)


def summarize(els, f, zl_f, f0, band, par=mt.IDEAL):
    g = np.abs(mt.input_gamma(els, f, zl_f, 50.0, par))
    bw, lo, hi = mt.bandwidth_at(f, g, 10.0, f0)
    inb = (f >= band[0]) & (f <= band[1])
    i0 = int(np.argmin(np.abs(f - f0)))
    return {
        "elements": [e.describe() for e in els],
        "rl_f0_dB_capped60": r(min(-20 * np.log10(max(g[i0], 1e-12)), 60.0), 2),
        "worst_rl_in_band_dB": r(-20 * np.log10(g[inb].max()), 2),
        "bw_rl10_MHz": r(bw / 1e6, 1),
        "frac_bw_rl10_pct": r(100 * bw / f0, 2),
        "f_best_MHz": r(f[int(np.argmin(g))] / 1e6, 1),
    }, g


def lumped_case(name, f0, band, zl_fn, f):
    zl0 = complex(zl_fn(f0))
    zl_f = zl_fn(f)
    out = {"f0_MHz": f0 / 1e6, "band_MHz": [band[0] / 1e6, band[1] / 1e6],
           "zl_f0": [r(zl0.real), r(zl0.imag)], "l_network": []}
    curves = {}
    sols = mt.l_network(zl0, 50.0, f0)
    for k, s in enumerate(sols):
        ideal, g_id = summarize(s.elements, f, zl_f, f0, band)
        snapped = mt.snap_elements(s.elements)
        sn, _ = summarize(snapped, f, zl_f, f0, band)
        sn_par, g_par = summarize(snapped, f, zl_f, f0, band, PAR)
        tuned, _ = mt.retune_with_parasitics(s.elements, f0, zl0, 50.0, PAR)
        tu, g_tu = summarize(tuned, f, zl_f, f0, band, PAR)
        srfs = [r(mt.srf(e, PAR) / 1e9, 2) for e in tuned]
        out["l_network"].append({"topology": s.topology, "ideal": ideal, "e24": sn, "e24_with_parasitics": sn_par,
                                 "retuned_e24_with_parasitics": tu, "component_srf_GHz": srfs})
        curves[f"L{k + 1}"] = (g_id, g_par, g_tu, s, tuned)
    # Monte-Carlo on the retuned solution with the widest bandwidth
    best = max(range(len(sols)), key=lambda k: out["l_network"][k]["retuned_e24_with_parasitics"]["bw_rl10_MHz"])
    tuned = mt.with_tolerances(curves[f"L{best + 1}"][4])
    mc = mt.monte_carlo(tuned, f, zl_f, 50.0, PAR, n=2000, seed=7, band=band, rl_spec_db=10.0)
    w = mc["worst_rl_in_band"]
    out["monte_carlo"] = {
        "design": f"L{best + 1} retuned", "n": 2000, "tolerances": [
            (f"+-{e.tol * 1e12:.2g} pF" if e.kind == "C" else f"+-{e.tol * 1e9:.2g} nH") if e.tol_abs
            else f"+-{e.tol * 100:.0f} %" for e in tuned],
        "yield_rl_ge_10dB_in_band": r(mc["yield"], 4),
        "worst_in_band_rl_p5_dB": r(np.percentile(w, 5), 2), "worst_in_band_rl_median_dB": r(np.median(w), 2),
    }
    return out, curves, mc


def pi_t_case(f, f0, band):
    zl0 = complex(load_b(f0))
    zl_f = load_b(f)
    rows = []
    qmin = mt.loaded_q_min(1 / (1 / zl0).real + 0j, 50.0)
    for q in (3.0, 5.0, 8.0):
        for name, fn in (("pi", mt.pi_network), ("T", mt.t_network)):
            try:
                els = fn(zl0, 50.0, f0, q)
            except ValueError as e:
                rows.append({"type": name, "Q": q, "error": str(e)})
                continue
            s, _ = summarize(els, f, zl_f, f0, band)
            sp_, _ = summarize(mt.snap_elements(els), f, zl_f, f0, band, PAR)
            tuned, _ = mt.retune_with_parasitics(els, f0, zl0, 50.0, PAR)
            tu, _ = summarize(tuned, f, zl_f, f0, band, PAR)
            row = {"type": name, "Q": q, "ideal": s, "e24_with_parasitics": sp_, "retuned_e24_with_parasitics": tu}
            mc = mt.monte_carlo(mt.with_tolerances(tuned), f, zl_f, 50.0, PAR, n=1000, seed=11, band=band)
            row["mc_yield_rl_ge_10dB_in_band"] = r(mc["yield"], 4)
            row["mc_worst_in_band_rl_p5_dB"] = r(np.percentile(mc["worst_rl_in_band"], 5), 2)
            rows.append(row)
    return {"q_min_pi_from_parallel_R": r(qmin, 3), "rows": rows}


def stub_case(f, f0):
    sub = ms.RO4003C
    zl0 = complex(load_b(f0))
    w50 = ms.microstrip_synthesize(50.0, sub)
    m = ms.microstrip(w50, sub, f)
    m0 = ms.microstrip(w50, sub, [f0])
    lam_g = 2 * np.pi / m0.beta[0]
    scale = m.beta / m0.beta[0]
    rows = []
    for s in mt.single_shunt_stub(zl0, 50.0):
        for kind in ("open", "short"):
            g = np.abs(mt.stub_gamma(s, load_b(f), 50.0, f, f0, kind, beta_scale=scale))
            bw, _, _ = mt.bandwidth_at(f, g, 10.0, f0)
            ls = s.l_open if kind == "open" else s.l_short
            rows.append({"stub": kind, "d_lambda": r(s.d, 4), "l_lambda": r(ls, 4),
                         "d_mm": r(s.d * lam_g * 1e3, 2), "l_mm": r(ls * lam_g * 1e3, 2),
                         "bw_rl10_MHz": r(bw / 1e6, 1)})
    return {"substrate": sub.name, "w50_mm": r(w50 * 1e3, 3), "lambda_g_mm": r(lam_g * 1e3, 2),
            "eeff_f0": r(m0.eeff[0], 4), "solutions": rows}


def transformer_case(f, f0):
    sub = ms.RO4003C
    zl = 12.5
    gm = 0.1  # |Gamma| <= 0.1 (RL >= 20 dB) design ripple / bandwidth spec
    rows = []
    designs = {"quarter-wave": [mt.quarter_wave_z(50.0, zl)]}
    for n in (2, 3, 4):
        designs[f"binomial N={n}"] = list(mt.binomial_impedances(50.0, zl, n))
        designs[f"chebyshev N={n}"] = list(mt.chebyshev_impedances(50.0, zl, n, gm)[0])
    curves = {}
    for name, zs in designs.items():
        # 50 ohm source side -> sections -> 12.5 ohm load: sections listed from the source
        zsec = zs[::-1] if zs[0] < zs[-1] else zs
        g = np.abs(mt.multisection_gamma(zsec, 50.0, zl, f, f0))
        bw, lo, hi = mt.bandwidth_at(f, g, 20.0, f0)
        widths = [ms.microstrip_synthesize(z, sub) for z in zsec]
        lens = [np.pi / 2 / ms.microstrip(w, sub, [f0]).beta[0] for w in widths]
        theory = None
        if name == "quarter-wave":
            theory = mt.quarter_wave_bandwidth(50.0, zl, gm)
        elif name.startswith("binomial"):
            theory = mt.binomial_bandwidth(50.0, zl, len(zs), gm)
        else:
            theory = mt.chebyshev_bandwidth(mt.chebyshev_impedances(50.0, zl, len(zs), gm)[1])
        rows.append({"design": name, "z_sections_ohm": [r(z, 2) for z in zsec],
                     "w_mm": [r(w * 1e3, 3) for w in widths], "len_mm": [r(x * 1e3, 2) for x in lens],
                     "bw_rl20_sim_pct": r(100 * bw / f0, 1), "bw_theory_pct": r(100 * theory, 1),
                     "max_gamma_in_bw": r(g[(f >= lo) & (f <= hi)].max(), 4) if bw > 0 else None})
        curves[name] = g
    return {"zl_ohm": zl, "gamma_m": gm, "substrate": sub.name, "rows": rows}, curves


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    fa = np.linspace(700e6, 1130e6, 2151)
    a, ca, mca = lumped_case("A", 915e6, (902e6, 928e6), load_a, fa)
    fb = np.linspace(1.8e9, 3.1e9, 2601)
    b, cb, mcb = lumped_case("B", 2.45e9, (2.4e9, 2.4835e9), load_b, fb)
    pt = pi_t_case(fb, 2.45e9, (2.4e9, 2.4835e9))
    st = stub_case(fb, 2.45e9)
    ft = np.linspace(0.5e9, 4.4e9, 7801)
    tr, ct = transformer_case(ft, 2.45e9)
    res = {"note": "simulation only; loads are representative equivalent circuits; parasitics are representative 0402 values",
           "parasitics": {"cap_esr_ohm": PAR.c_esr, "cap_esl_nH": PAR.c_esl * 1e9, "ind_Q_at_1GHz": PAR.l_q_ref,
                          "ind_cp_pF": PAR.l_cp * 1e12},
           "case_A_915MHz": a, "case_B_2450MHz": b, "pi_T_Q_study_case_B": pt, "single_stub_case_B": st,
           "transformers_12p5_to_50": tr}
    (OUT / "matching.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # Smith charts of the L-network input reflection (ideal vs retuned with parasitics)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (curves, f, zl_fn, f0, title) in zip(
            axs, ((ca, fa, load_a, 915e6, "915 MHz load A"), (cb, fb, load_b, 2.45e9, "2.45 GHz load B"))):
        rf.plotting.smith(ax=ax, draw_labels=True)
        gl = tl.gamma_load(zl_fn(f), 50.0)
        ax.plot(gl.real, gl.imag, "k-", lw=1, label="bare load")
        for k, (gid, gpar, gtu, s, tuned) in curves.items():
            g = mt.input_gamma(s.elements, f, zl_fn(f), 50.0)
            ax.plot(g.real, g.imag, "-", label=f"{k} ideal ({s.topology})")
            g2 = mt.input_gamma(tuned, f, zl_fn(f), 50.0, PAR)
            ax.plot(g2.real, g2.imag, "--", label=f"{k} E24 + parasitics, retuned")
        i0 = int(np.argmin(np.abs(f - f0)))
        ax.plot(gl[i0].real, gl[i0].imag, "ko")
        ax.set_title(title)
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(PLOTS / "matching_smith.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for k, (gid, gpar, gtu, s, tuned) in cb.items():
        ax[0].plot(fb / 1e9, -20 * np.log10(gid), label=f"{k} ideal")
        ax[0].plot(fb / 1e9, -20 * np.log10(gpar), ":", label=f"{k} E24 + parasitics")
        ax[0].plot(fb / 1e9, -20 * np.log10(gtu), "--", label=f"{k} retuned")
    ax[0].axvspan(2.4, 2.4835, color="0.9")
    ax[0].set_ylim(0, 40), ax[0].set_xlabel("f (GHz)"), ax[0].set_ylabel("return loss (dB)")
    ax[0].set_title("2.45 GHz L-networks"), ax[0].legend(fontsize=7)
    worst = mcb["worst_rl_in_band"]
    ax[1].hist(worst, bins=40, color="C0")
    ax[1].axvline(10, color="k", ls="--")
    ax[1].set_xlabel("worst in-band RL (dB), 2000 Monte-Carlo builds"), ax[1].set_title("Tolerance Monte-Carlo, 2.45 GHz")
    for name, g in ct.items():
        if "N=3" in name or name == "quarter-wave":
            ax[2].plot(ft / 1e9, g, label=name)
    ax[2].axhline(0.1, color="k", ls=":")
    ax[2].set_xlabel("f (GHz)"), ax[2].set_ylabel("|Gamma|"), ax[2].set_title("12.5 -> 50 ohm transformers")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "matching_bandwidth_mc.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
