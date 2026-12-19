"""Theory figures, EM comparison figures, the demo GIF and results/summary.json.

Reads the committed EM outputs in results/em (re-create them with em_patch.py / em_filter.py)
and computes the transmission-line / microstrip tables directly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import skrf as rf  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rfma import matching as mt  # noqa: E402
from rfma import microstrip as ms  # noqa: E402
from rfma import patch as pa  # noqa: E402
from rfma import tline as tl  # noqa: E402

EM = ROOT / "results" / "em"
PLOTS = ROOT / "results" / "plots"


def r(x, n=3):
    return float(np.round(x, n))


def microstrip_table():
    rows = {}
    for sub in (ms.FR4, ms.RO4003C):
        d = {}
        for z in (25.0, 50.0, 75.0, 100.0):
            w = ms.microstrip_synthesize(z, sub)
            m = ms.microstrip(w, sub, [915e6, 2.45e9, 5.8e9])
            d[f"{int(z)}ohm"] = {"w_mm": r(w * 1e3), "eeff_static": r(m.eeff_static, 4),
                                 "eeff_2p45GHz": r(m.eeff[1], 4),
                                 "loss_dB_per_m_915MHz": r(m.loss_db_per_m[0], 3),
                                 "loss_dB_per_m_2p45GHz": r(m.loss_db_per_m[1], 3),
                                 "loss_dB_per_m_5p8GHz": r(m.loss_db_per_m[2], 3),
                                 "alpha_d_share_2p45GHz": r(m.alpha_d[1] / (m.alpha_d[1] + m.alpha_c[1]), 3)}
        g = 0.2e-3
        s = ms.cpw_synthesize(50.0, g, sub)
        d["cpw50_gap0p2mm"] = {"s_mm": r(s * 1e3), "eeff": r(ms.cpw_static(s, g, sub.h, sub.er)[1], 4)}
        rows[sub.name] = {"er": sub.er, "tand": sub.tand, "h_mm": sub.h * 1e3, "lines": d}
    return rows


def theory_figure():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    w = np.logspace(-1.3, 1.2, 200) * 1e-3
    for sub in (ms.FR4, ms.RO4003C):
        z = [ms.microstrip_static(x, sub.h, sub.er, sub.t)[0] for x in w]
        ax[0].semilogx(w * 1e3, z, label=sub.name)
        w50 = ms.microstrip_synthesize(50.0, sub)
        f = np.linspace(0.1e9, 20e9, 200)
        m = ms.microstrip(w50, sub, f)
        ax[1].plot(f / 1e9, m.eeff, label=f"{sub.name}, 50 ohm")
        ax[2].plot(f / 1e9, 8.686 * m.alpha_d / 100, "--", label=f"{sub.name} dielectric")
        ax[2].plot(f / 1e9, 8.686 * m.alpha_c / 100, ":", label=f"{sub.name} conductor")
    ax[0].axhline(50, color="k", lw=0.5)
    ax[0].set_xlabel("strip width (mm)"), ax[0].set_ylabel("Z0 (ohm)"), ax[0].legend(fontsize=8)
    ax[0].set_title("Hammerstad-Jensen Z0")
    ax[1].set_xlabel("f (GHz)"), ax[1].set_ylabel("eps_eff"), ax[1].set_title("Kirschning-Jansen dispersion")
    ax[1].legend(fontsize=8)
    ax[2].set_xlabel("f (GHz)"), ax[2].set_ylabel("loss (dB/cm)"), ax[2].set_title("50 ohm line losses")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "theory_microstrip.png", dpi=130)
    plt.close(fig)

    # standing waves for several loads on a lossless line
    fig, ax = plt.subplots(figsize=(7, 3.5))
    z = np.linspace(-1.0, 0, 800)
    for zl in (50.0, 100.0, 25.0, 0.0, 50 + 50j):
        g = tl.gamma_load(zl, 50.0)
        ax.plot(z, tl.standing_wave(g, 2 * np.pi, z), label=f"ZL={zl}, VSWR={tl.vswr(g):.2f}")
    ax.set_xlabel("position from load (wavelengths)"), ax.set_ylabel("|V(z)| / |V+|"), ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "theory_standing_waves.png", dpi=130)
    plt.close(fig)


def patch_summary():
    out = {}
    for sub in ("ro4003c", "fr4"):
        p = EM / f"patch_{sub}_analytic.json"
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        runs = {k: json.loads((EM / f"patch_{sub}_{k}.json").read_text()) for k in ("run1", "run2", "run3", "run3_fine")}
        r1, r3, rf_ = runs["run1"], runs["run3"], runs["run3_fine"]
        keep = ("L_mm", "W_mm", "feed_inset_mm", "f_res_GHz", "s11_min_dB", "zin_at_fres", "bw_10dB_MHz",
                "bw_vswr2_MHz", "directivity_dBi", "rad_efficiency", "gain_dBi", "front_to_back_dB",
                "hpbw_E_deg", "hpbw_H_deg", "mesh_cells", "wall_s")
        out[sub] = {
            "analytic": {"W_mm": r(a["W"] * 1e3, 2), "L_mm": r(a["L"] * 1e3, 2), "eeff": r(a["eeff"], 4),
                         "R_edge_ohm": r(a["R_edge"], 1), "inset_50ohm_mm": r(a["y0_50"] * 1e3, 2),
                         "bw_vswr2_MHz": r(a["bw_vswr2"] * 2450, 1), "directivity_dBi": r(a["D0_dbi"], 2)},
            "runs": {k: {kk: v[kk] for kk in keep} for k, v in runs.items()},
            "run1_freq_error_pct": r(100 * (r1["f_res_GHz"] - 2.45) / 2.45, 2),
            "final_vs_fine_mesh_shift_MHz": r((rf_["f_res_GHz"] - r3["f_res_GHz"]) * 1e3, 1),
            "r_edge_effective_ohm": r(r3.get("r_edge_effective_ohm", float("nan")), 1),
        }
    return out


def patch_figure(ps):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for sub, st in (("ro4003c", "-"), ("fr4", "--")):
        for k, c in (("run1", "C3"), ("run3", "C0")):
            d = np.loadtxt(EM / f"patch_{sub}_{k}_s11.csv", delimiter=",", skiprows=1)
            ax[0].plot(d[:, 0], d[:, 1], st, color=c, label=f"{sub} {k}")
    ax[0].axvspan(2.4, 2.4835, color="0.9")
    ax[0].set_xlim(2.2, 2.7), ax[0].set_xlabel("f (GHz)"), ax[0].set_ylabel("|S11| (dB)")
    ax[0].set_title("Patch S11 (openEMS FDTD)"), ax[0].legend(fontsize=7)
    d = np.loadtxt(EM / "patch_ro4003c_run3_pattern.csv", delimiter=",", skiprows=1)
    th = np.deg2rad(d[:, 0])
    ax[1].remove()
    axp = fig.add_subplot(1, 3, 2, projection="polar")
    axp.plot(th, np.maximum(d[:, 1], -25), label="E-plane (phi 0)")
    axp.plot(th, np.maximum(d[:, 2], -25), label="H-plane (phi 90)")
    axp.set_theta_zero_location("N"), axp.set_rlim(-25, 10)
    axp.set_title("RO4003C patch, directivity (dBi)", fontsize=9), axp.legend(fontsize=7, loc="lower left")
    labels = ["f_res run1 err %", "gain dBi", "efficiency %", "BW10 MHz"]
    x = np.arange(len(labels))
    for i, sub in enumerate(("ro4003c", "fr4")):
        rr = ps[sub]["runs"]["run3"]
        vals = [ps[sub]["run1_freq_error_pct"], rr["gain_dBi"], 100 * rr["rad_efficiency"], rr["bw_10dB_MHz"]]
        ax[2].bar(x + 0.35 * i, vals, 0.35, label=sub)
    ax[2].set_xticks(x + 0.17, labels, fontsize=8), ax[2].legend(), ax[2].set_title("Substrate comparison (final designs)")
    fig.tight_layout()
    fig.savefig(PLOTS / "em_patch.png", dpi=130)
    plt.close(fig)


def filter_summary_and_figure():
    p = EM / "lpf_sparams.csv"
    if not p.exists():
        return None
    d = np.loadtxt(p, delimiter=",", skiprows=1)
    f = d[:, 0]
    meta = json.loads((EM / "lpf_em_meta.json").read_text())
    out = {"design": meta}
    for name, c11, c21 in (("em", 1, 2), ("analytic", 3, 4)):
        s11, s21 = d[:, c11], d[:, c21]
        idx = np.where((s21 < -3) & (f > 1))[0][0]
        f3 = f[idx - 1] + (-3 - s21[idx - 1]) * (f[idx] - f[idx - 1]) / (s21[idx] - s21[idx - 1])
        pb = (f >= 0.1) & (f <= 2.5)
        ism = (f >= 2.4) & (f <= 2.4835)
        out[name] = {"f_3dB_GHz": r(f3, 3), "max_insertion_loss_0p1_2p5GHz_dB": r(-s21[pb].min(), 3),
                     "worst_rl_2p4_2p4835GHz_dB": r(-s11[ism].max(), 2),
                     "s21_4p9GHz_dB": r(s21[np.argmin(np.abs(f - 4.9))], 2),
                     "s21_7p35GHz_dB": r(s21[np.argmin(np.abs(f - 7.35))], 2)}
    out["f_3dB_shift_pct"] = r(100 * (out["em"]["f_3dB_GHz"] - out["analytic"]["f_3dB_GHz"]) / out["analytic"]["f_3dB_GHz"], 2)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(f, d[:, 2], "C0-", label="|S21| openEMS")
    ax.plot(f, d[:, 4], "C0--", label="|S21| analytic (ideal steps)")
    ax.plot(f, d[:, 1], "C1-", label="|S11| openEMS")
    ax.plot(f, d[:, 3], "C1--", label="|S11| analytic")
    ax.axvline(4.9, color="k", ls=":", lw=0.8)
    ax.set_ylim(-60, 2), ax.set_xlabel("f (GHz)"), ax.set_ylabel("dB"), ax.legend(fontsize=8)
    ax.set_title("5th-order 0.5 dB Chebyshev stepped-impedance LPF, RO4003C-type")
    fig.tight_layout()
    fig.savefig(PLOTS / "em_lpf.png", dpi=130)
    plt.close(fig)
    return out


def demo_gif():
    """Single-stub match on the Smith chart: walk from the load towards the source, then add the stub."""
    zl = 60 - 80j
    sol = mt.single_shunt_stub(zl, 50.0)[0]
    gl = tl.gamma_load(zl, 50.0)
    n1, n2 = 40, 30
    walk = [gl * np.exp(-4j * np.pi * sol.d * k / n1) for k in range(n1 + 1)]
    yd = 1 / tl.z_from_gamma(walk[-1], 50.0)
    stub = []
    for k in range(n2 + 1):
        b = sol.B * k / n2
        stub.append(tl.gamma_load(1 / (yd + 1j * b), 50.0))
    path = np.array(walk + stub)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    rf.plotting.smith(ax=ax, draw_labels=False)
    (ln,) = ax.plot([], [], "C0-", lw=2)
    (pt,) = ax.plot([], [], "ro")
    txt = ax.text(-1.0, 1.08, "", fontsize=8)
    ax.set_title("Single-stub match, ZL = 60 - j80 ohm (Pozar Ex. 5.2)", fontsize=8)

    def upd(i):
        ln.set_data(path[: i + 1].real, path[: i + 1].imag)
        pt.set_data([path[i].real], [path[i].imag])
        stage = "move d along the line" if i <= n1 else "add shunt stub susceptance"
        txt.set_text(f"{stage}: |Gamma| = {abs(path[i]):.2f}")
        return ln, pt, txt

    anim = FuncAnimation(fig, upd, frames=len(path), blit=False)
    anim.save(PLOTS / "demo_single_stub_smith.gif", writer=PillowWriter(fps=12), dpi=70)
    plt.close(fig)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    theory_figure()
    ps = patch_summary()
    if ps:
        patch_figure(ps)
    fs = filter_summary_and_figure()
    demo_gif()
    pozar = {
        "l_network_ex5_1": [e.describe() for s in mt.l_network(200 - 100j, 100.0, 500e6) for e in s.elements],
        "stub_ex5_2": [{"d": r(s.d, 4), "l_short": r(s.l_short, 4)} for s in mt.single_shunt_stub(60 - 80j, 50.0)],
        "chebyshev_ex5_7": [r(z, 2) for z in mt.chebyshev_impedances(50.0, 100.0, 3, 0.05)[0]],
        "balanis_ex14_3_R_edge_ohm": r(pa.design_patch(10e9, 2.2, 0.1588e-2).R_edge, 1),
    }
    summary = {"microstrip": microstrip_table(), "patch_em": ps, "lpf_em": fs, "textbook_checks": pozar}
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
