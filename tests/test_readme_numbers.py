"""Every headline number in README.md must appear there and agree with the committed results."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
RES = ROOT / "results"


def load(name):
    return json.loads((RES / name).read_text())


def get(d, path):
    for k in path:
        d = d[k]
    return d


S = "summary.json"
M = "matching/matching.json"
SP = "sparam/msl_measured.json"
MM = "sparam/mixed_mode_deembed.json"
V = "vna/vna_cal.json"
SA = "spectrum/spectrum.json"
RO = ["patch_em", "ro4003c"]
FR = ["patch_em", "fr4"]
B = ["case_B_2450MHz", "l_network", 1]
PT = ["pi_T_Q_study_case_B", "rows"]

# (text in README, results file, key path, scale, decimals)
CHECKS = [
    ("3.017 mm", S, ["microstrip", "FR-4 1.6 mm", "lines", "50ohm", "w_mm"], 1, 3),
    ("1.776 mm", S, ["microstrip", "RO4003C-type 0.813 mm", "lines", "50ohm", "w_mm"], 1, 3),
    ("3.3025 -> 3.3547", None, None, None, None),
    ("8.464 dB/m", S, ["microstrip", "FR-4 1.6 mm", "lines", "50ohm", "loss_dB_per_m_2p45GHz"], 1, 3),
    ("2.302 dB/m", S, ["microstrip", "RO4003C-type 0.813 mm", "lines", "50ohm", "loss_dB_per_m_2p45GHz"], 1, 3),
    ("er = 4.3697", SP, ["fit_er"], 1, 4),
    ("tan d = 0.01527", SP, ["fit_tand"], 1, 5),
    ("6.251 dB/m measured", SP, ["loss_meas_dB_per_m_2p45GHz"], 1, 3),
    ("6.395 dB/m modelled", SP, ["loss_model_dB_per_m_2p45GHz"], 1, 3),
    ("48.6 ohm", SP, ["tdr_line_plateau_ohm"], 1, 1),
    ("49.43 ohm", SP, ["model_z0_ohm"], 1, 2),
    ("23.16 dB", M, B + ["ideal", "worst_rl_in_band_dB"], 1, 2),
    ("16.45 dB", M, B + ["e24_with_parasitics", "rl_f0_dB_capped60"], 1, 2),
    ("2339.5 MHz", M, B + ["e24_with_parasitics", "f_best_MHz"], 1, 1),
    ("14.63 dB", M, B + ["e24_with_parasitics", "worst_rl_in_band_dB"], 1, 2),
    ("26.57 dB", M, B + ["retuned_e24_with_parasitics", "rl_f0_dB_capped60"], 1, 2),
    ("20.47 dB", M, B + ["retuned_e24_with_parasitics", "worst_rl_in_band_dB"], 1, 2),
    ("18.16 % at Q = 3", M, PT + [0, "ideal", "frac_bw_rl10_pct"], 1, 2),
    ("9.24 % at Q = 5", M, PT + [2, "ideal", "frac_bw_rl10_pct"], 1, 2),
    ("5.45 % at Q = 8", M, PT + [4, "ideal", "frac_bw_rl10_pct"], 1, 2),
    ("100 % for pi Q = 3", M, PT + [0, "mc_yield_rl_ge_10dB_in_band"], 100, 0),
    ("96 % for pi Q = 5", M, PT + [2, "mc_yield_rl_ge_10dB_in_band"], 100, 0),
    ("24 % for T Q = 5", M, PT + [3, "mc_yield_rl_ge_10dB_in_band"], 100, 0),
    ("0.7 % for pi Q = 8", M, PT + [4, "mc_yield_rl_ge_10dB_in_band"], 100, 1),
    ("lambda_g = 73.56 mm", M, ["single_stub_case_B", "lambda_g_mm"], 1, 2),
    ("6.04 mm", M, ["single_stub_case_B", "solutions", 1, "l_mm"], 1, 2),
    ("5.34 mm", M, ["single_stub_case_B", "solutions", 1, "d_mm"], 1, 2),
    ("528 MHz", M, ["single_stub_case_B", "solutions", 1, "bw_rl10_MHz"], 1, 0),
    ("272 MHz", M, ["single_stub_case_B", "solutions", 0, "bw_rl10_MHz"], 1, 0),
    ("67.9 % for 3-section binomial", M, ["transformers_12p5_to_50", "rows", 3, "bw_rl20_sim_pct"], 1, 1),
    ("98.2 % for 3-section Chebyshev", M, ["transformers_12p5_to_50", "rows", 4, "bw_rl20_sim_pct"], 1, 1),
    ("100.6 %", M, ["transformers_12p5_to_50", "rows", 4, "bw_theory_pct"], 1, 1),
    ("40.56 x 32.06 mm", None, None, None, None),
    ("2.383 GHz (-2.73 %)", S, RO + ["run1_freq_error_pct"], 1, 2),
    ("2.378 GHz (-2.94 %)", S, FR + ["run1_freq_error_pct"], 1, 2),
    ("2.450 GHz, S11 -35.95 dB", S, RO + ["runs", "run3", "s11_min_dB"], 1, 2),
    ("2.458 GHz, S11 -29.46 dB", S, FR + ["runs", "run3", "s11_min_dB"], 1, 2),
    ("| 37 MHz |", S, RO + ["runs", "run3", "bw_10dB_MHz"], 1, 0),
    ("62 MHz", S, FR + ["runs", "run3", "bw_10dB_MHz"], 1, 0),
    ("6.37 / 7.30 dBi", S, RO + ["runs", "run3", "directivity_dBi"], 1, 2),
    ("6.09 / 7.07 dBi", S, FR + ["runs", "run3", "directivity_dBi"], 1, 2),
    ("84.5 %", S, RO + ["runs", "run3", "rad_efficiency"], 100, 1),
    ("49.0 %", S, FR + ["runs", "run3", "rad_efficiency"], 100, 1),
    ("6.57 dBi", S, RO + ["runs", "run3", "gain_dBi"], 1, 2),
    ("3.97 dBi", S, FR + ["runs", "run3", "gain_dBi"], 1, 2),
    ("288.5 ohm", S, RO + ["analytic", "R_edge_ohm"], 1, 1),
    ("167.5 ohm", S, RO + ["r_edge_effective_ohm"], 1, 1),
    ("by 6 MHz", S, RO + ["final_vs_fine_mesh_shift_MHz"], 1, 0),
    ("2.985 GHz", S, ["lpf_em", "analytic", "f_3dB_GHz"], 1, 3),
    ("2.722 GHz (-8.81 %)", S, ["lpf_em", "f_3dB_shift_pct"], 1, 2),
    ("0.606 dB", S, ["lpf_em", "em", "max_insertion_loss_0p1_2p5GHz_dB"], 1, 3),
    ("| 9.9 dB |", S, ["lpf_em", "em", "worst_rl_2p4_2p4835GHz_dB"], 1, 1),
    ("-26.13 dB", S, ["lpf_em", "em", "s21_4p9GHz_dB"], 1, 2),
    ("-24.7 dB", S, ["lpf_em", "analytic", "s21_4p9GHz_dB"], 1, 1),
    ("6.7e-14", SP, ["renorm_max_abs_diff_vs_skrf"], 1, None),
    ("1.00752", SP, ["msl100_quality", "max_sigma"], 1, 5),
    ("0.04309", SP, ["msl100_quality", "max_reciprocity_err"], 1, 5),
    ("1.527 dB", MM, ["raw_fdf_vs_dut", "max_abs_dSdd21_dB"], 1, 3),
    ("0.616 dB with NZC", MM, ["deembedded_NZC_vs_dut", "max_abs_dSdd21_dB"], 1, 3),
    ("0.487 dB with ZC", MM, ["deembedded_ZC_vs_dut", "max_abs_dSdd21_dB"], 1, 3),
    ("0.9957", MM, ["raw_fdf_vs_dut", "max_abs_dSdd11"], 1, 4),
    ("0.1258", MM, ["deembedded_NZC_vs_dut", "max_abs_dSdd11"], 1, 4),
    ("| 1.907 |", V, ["uncorrected", "max_abs_err_S"], 1, 3),
    ("0.005322", V, ["SOLT", "max_abs_err_S"], 1, 6),
    ("0.004613", V, ["EightTerm_switch_terms", "max_abs_err_S"], 1, 6),
    ("0.006069", V, ["NIST_multiline_TRL", "max_abs_err_S"], 1, 6),
    ("0.03547", V, ["SOLT_with_port2_cable_drift_2deg_0p05dB", "max_abs_err_S"], 1, 5),
    ("1.47e-15", V, ["SOLT_noiseless_max_abs_err"], 1, None),
    ("0.006171", V, ["SOLT_noise_mc_20_seeds", "median_max_abs_err"], 1, 6),
    ("0.03563", V, ["definition_sensitivity_noiseless", "open_C0_+10fF", "max_abs_err_S11"], 1, 5),
    ("0.0197", V, ["definition_sensitivity_noiseless", "load_51ohm", "max_abs_err_S11"], 1, 4),
    ("0.009545", V, ["definition_sensitivity_noiseless", "TRL_line_Z0_50p5ohm", "max_abs_err_S11"], 1, 6),
    ("1.55e-15", V, ["one_port_osl", "max_abs_diff_vs_skrf"], 1, None),
    ("10.036 dB", SA, ["rbw_vbw", "noise_slope_dB_per_decade_rbw"], 1, 3),
    ("-2.48 dB low", SA, ["rbw_vbw", "log_avg_bias_dB"], 1, 2),
    ("4.17 dB dip", SA, ["rbw_vbw", "two_tone_50kHz_resolution", "30k", "dip_dB"], 1, 2),
    ("5.643 dB", SA, ["rbw_vbw", "vbw_ratio_vs_noise_std_dB", "1.0"], 1, 3),
    ("0.851 dB", SA, ["rbw_vbw", "vbw_ratio_vs_noise_std_dB", "0.03"], 1, 3),
    ("-114.98 dBc/Hz", SA, ["phase_noise", "offsets", "1e+05", "measured_dBc_Hz"], 1, 2),
    ("-134.76 dBc/Hz", SA, ["phase_noise", "offsets", "1e+06", "measured_dBc_Hz"], 1, 2),
    ("8057.0 fs", SA, ["phase_noise", "rms_jitter_1e4_1e7_profile_fs"], 1, 1),
    ("8138.3 fs", SA, ["phase_noise", "rms_jitter_1e4_1e7_synth_fs"], 1, 1),
    ("-14.655 dBm", SA, ["amplifier", "p1db_in_simulated_dBm"], 1, 3),
    ("-14.636 dBm", SA, ["amplifier", "p1db_in_analytic_dBm"], 1, 3),
    ("-5.004 dBm", SA, ["amplifier", "two_tone", 0, "iip3_extracted_dBm"], 1, 3),
    ("-6.549 dBm", SA, ["amplifier", "two_tone", 5, "iip3_extracted_dBm"], 1, 3),
    ("-38.03 dBm", SA, ["mixer", "if_dBm"], 1, 2),
    ("21 of 21", SA, ["mixer", "peaks_identified"], 1, 0),
]


def _num(text):
    import re

    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text)]


@pytest.mark.parametrize("text,fname,path,scale,dec", CHECKS, ids=[c[0] for c in CHECKS])
def test_readme_number(text, fname, path, scale, dec):
    assert text in README, f"'{text}' not in README"
    if fname is None:
        return
    val = get(load(fname), path) * scale
    nums = _num(text)
    if dec is None:
        assert any(abs(n - val) <= 0.051 * abs(val) for n in nums), (text, val)
    else:
        assert any(abs(n - val) <= 0.5 * 10 ** (-dec) + 1e-9 for n in nums), (text, val)


def test_static_values_listed():
    s = load(S)
    ro = s["patch_em"]["ro4003c"]["analytic"]
    assert f"{ro['W_mm']:.2f} x {ro['L_mm']:.2f} mm" in README
    ms = s["microstrip"]["FR-4 1.6 mm"]["lines"]["50ohm"]
    assert f"{ms['eeff_static']:.4f} -> {ms['eeff_2p45GHz']:.4f}" in README


def test_no_overclaiming_words():
    low = README.lower()
    for bad in ("measured on a vna", "bench", "production", "fabricated and", "deployed", "in the field"):
        assert bad not in low, bad
