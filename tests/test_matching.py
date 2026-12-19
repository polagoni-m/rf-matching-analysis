import numpy as np
import pytest

from rfma import matching as mt
from rfma import tline as tl


def test_l_network_pozar_example_5_1():
    # Pozar Ex. 5.1: ZL = 200 - j100, Z0 = 100, 500 MHz
    # sol 1: C = 0.92 pF shunt, L = 38.8 nH series; sol 2: L = 46.1 nH shunt, C = 2.61 pF series
    sols = mt.l_network(200 - 100j, 100.0, 500e6)
    assert len(sols) == 2
    s1, s2 = sols
    assert s1.elements[1].kind == "C" and s1.elements[1].value == pytest.approx(0.92e-12, rel=0.01)
    assert s1.elements[0].kind == "L" and s1.elements[0].value == pytest.approx(38.8e-9, rel=0.01)
    assert s2.elements[1].kind == "L" and s2.elements[1].value == pytest.approx(46.1e-9, rel=0.01)
    assert s2.elements[0].kind == "C" and s2.elements[0].value == pytest.approx(2.61e-12, rel=0.01)


@pytest.mark.parametrize("zl", [200 - 100j, 10 - 20j, 15 + 40j, 25 + 0j, 120 + 60j])
def test_every_l_solution_matches_at_f0(zl):
    f0 = 915e6
    sols = mt.l_network(zl, 50.0, f0)
    assert sols
    for s in sols:
        g = mt.input_gamma(s.elements, [f0], zl, 50.0)
        assert abs(g[0]) < 1e-9


@pytest.mark.parametrize("q", [2.5, 4.0, 8.0])
def test_pi_and_t_hit_target_and_scale_with_q(q):
    f0 = 2.45e9
    zl = 12 - 8j
    for builder in (mt.pi_network, mt.t_network):
        els = builder(zl, 50.0, f0, q)
        assert abs(mt.input_gamma(els, [f0], zl)[0]) < 1e-9


def test_q_controls_bandwidth():
    f0 = 2.45e9
    zl = 12 + 0j
    f = np.linspace(1.5e9, 3.5e9, 4001)
    bws = []
    for q in (2.5, 5.0, 10.0):
        g = np.abs(mt.input_gamma(mt.pi_network(zl, 50.0, f0, q), f, zl))
        bws.append(mt.bandwidth_at(f, g, 10.0, f0)[0])
    assert bws[0] > bws[1] > bws[2]


def test_pi_rejects_too_low_q():
    with pytest.raises(ValueError):
        mt.pi_network(10 + 0j, 50.0, 1e9, 1.0)


def test_single_stub_pozar_example_5_2():
    # Pozar Ex. 5.2: ZL = 60 - j80, Z0 = 50; short stubs d1 = 0.110, l1 = 0.095; d2 = 0.260, l2 = 0.405
    s1, s2 = mt.single_shunt_stub(60 - 80j, 50.0)
    assert (s1.d, s1.l_short) == pytest.approx((0.110, 0.095), abs=1.5e-3)
    assert (s2.d, s2.l_short) == pytest.approx((0.260, 0.405), abs=1.5e-3)
    for s in (s1, s2):
        for kind in ("open", "short"):
            assert abs(mt.stub_gamma(s, 60 - 80j, 50.0, [2e9], 2e9, kind)[0]) < 1e-9


def test_binomial_pozar_example_5_6():
    z = mt.binomial_impedances(50.0, 100.0, 3)
    assert z == pytest.approx([54.5, 70.7, 91.7], abs=0.1)
    assert mt.binomial_bandwidth(50.0, 100.0, 3, 0.05) == pytest.approx(0.70, abs=0.015)


def test_chebyshev_pozar_example_5_7():
    z, sec_m = mt.chebyshev_impedances(50.0, 100.0, 3, 0.05)
    assert z == pytest.approx([57.5, 70.7, 87.0], abs=0.1)
    assert mt.chebyshev_bandwidth(sec_m) == pytest.approx(1.01, abs=0.01)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_chebyshev_ripple_holds_in_exact_simulation(n):
    gm = 0.05
    z, sec_m = mt.chebyshev_impedances(50.0, 12.5, n, gm)
    bw = mt.chebyshev_bandwidth(sec_m)
    f0 = 2.45e9
    f = np.linspace(f0 * (1 - 0.45 * bw), f0 * (1 + 0.45 * bw), 801)
    g = np.abs(mt.multisection_gamma(z, 50.0, 12.5, f, f0))
    # the ln approximation is not exact for a 4:1 ratio; allow 20 % on the ripple level
    assert g.max() < 1.2 * gm
    assert abs(mt.multisection_gamma(z, 50.0, 12.5, [f0], f0)[0]) < 1.2 * gm


def test_quarter_wave_bandwidth_matches_simulation():
    zl, z0, gm = 10.0, 50.0, 0.2
    z1 = mt.quarter_wave_z(z0, zl)
    f0 = 1e9
    f = np.linspace(0.5e9, 1.5e9, 20001)
    g = np.abs(mt.multisection_gamma([z1], z0, zl, f, f0))
    inside = f[g <= gm]
    assert (inside.max() - inside.min()) / f0 == pytest.approx(mt.quarter_wave_bandwidth(z0, zl, gm), abs=2e-3)


def test_snap_e24():
    assert mt.snap(4.62e-12) == pytest.approx(4.7e-12)
    assert mt.snap(10.4e-9) == pytest.approx(10e-9)
    assert mt.snap(1.04e-12, mt.E12) == pytest.approx(1.0e-12)


def test_parasitic_srf():
    par = mt.Parasitics()
    c = mt.Element("C", "series", 10e-12)
    f_srf = mt.srf(c, par)
    z = mt.element_impedance(c, [f_srf], par)[0]
    assert abs(z.imag) < 1e-6 and z.real == pytest.approx(par.c_esr)
    ind = mt.Element("L", "series", 10e-9)
    fs = mt.srf(ind, par)
    zl = mt.element_impedance(ind, [0.9 * fs, 1.1 * fs], par)
    assert zl[0].imag > 0 > zl[1].imag  # inductive below, capacitive above SRF


def test_retune_improves_on_plain_snapping():
    f0 = 2.45e9
    zl = 15 - 35j
    par = mt.Parasitics()
    els = mt.l_network(zl, 50.0, f0)[0].elements
    snapped = mt.snap_elements(els)
    g_snap = abs(mt.input_gamma(snapped, [f0], zl, 50.0, par)[0])
    tuned, g_tuned = mt.retune_with_parasitics(els, f0, zl, 50.0, par)
    assert g_tuned <= g_snap


def test_monte_carlo_reproducible_and_bounded():
    f0 = 915e6
    zl = 15 - 35j
    els = mt.with_tolerances(mt.snap_elements(mt.l_network(zl, 50.0, f0)[0].elements))
    f = np.linspace(880e6, 950e6, 71)
    a = mt.monte_carlo(els, f, zl, n=200, seed=3, band=(902e6, 928e6))
    b = mt.monte_carlo(els, f, zl, n=200, seed=3, band=(902e6, 928e6))
    assert np.array_equal(a["gamma"], b["gamma"])
    assert 0.0 <= a["yield"] <= 1.0
    assert np.all(a["gamma"] <= 1.0 + 1e-12)
    for i, e in enumerate(els):
        lim = e.tol if e.tol_abs else e.value * e.tol
        assert np.all(np.abs(a["values"][:, i] - e.value) <= lim + 1e-24)


def test_bandwidth_helper():
    f = np.linspace(0, 10, 11)
    g = np.array([1, 1, 0.5, 0.2, 0.1, 0.05, 0.1, 0.2, 0.5, 1, 1.0])
    bw, lo, hi = mt.bandwidth_at(f, g, 10.0, 5)
    assert (bw, lo, hi) == (4.0, 3.0, 7.0)  # |G| <= 0.316 for RL >= 10 dB


def test_lossless_network_conserves_power():
    f0 = 915e6
    zl = 15 - 35j
    els = mt.l_network(zl, 50.0, f0)[1].elements
    f = np.linspace(800e6, 1000e6, 5)
    abcd = mt.network_abcd(els, f)
    s = tl.abcd_to_s(abcd, 50.0)
    herm = np.conj(np.transpose(s, (0, 2, 1))) @ s
    assert np.allclose(herm, np.eye(2), atol=1e-12)


def _load_b(f):
    zc = 1 / (1j * 2 * np.pi * np.asarray(f) * 1.0e-12)
    return 150.0 * zc / (150.0 + zc)


def test_monte_carlo_yield_definition():
    # yield = fraction of builds whose worst return loss in the band is >= 10 dB (the default spec)
    f0, band = 2.45e9, (2.4e9, 2.4835e9)
    f = np.linspace(2.3e9, 2.6e9, 61)
    els = mt.with_tolerances(mt.snap_elements(mt.pi_network(complex(_load_b(f0)), 50.0, f0, 3.0)))
    mc = mt.monte_carlo(els, f, _load_b(f), n=300, seed=1, band=band)
    inb = (f >= band[0]) & (f <= band[1])
    worst = (-20 * np.log10(mc["gamma"][:, inb])).min(axis=1)
    assert mc["yield"] == pytest.approx(np.mean(worst >= 10.0), abs=1e-12)
    assert 0.0 < mc["yield"] < 1.0  # a case where the threshold decides the answer


def test_pi_q8_yield_reproduces_committed_result():
    import json
    from pathlib import Path

    f0, band = 2.45e9, (2.4e9, 2.4835e9)
    fb = np.linspace(1.8e9, 3.1e9, 2601)
    par = mt.Parasitics()
    zl0 = complex(_load_b(f0))
    tuned, _ = mt.retune_with_parasitics(mt.pi_network(zl0, 50.0, f0, 8.0), f0, zl0, 50.0, par)
    mc = mt.monte_carlo(mt.with_tolerances(tuned), fb, _load_b(fb), 50.0, par, n=1000, seed=11, band=band)
    res = json.loads((Path(__file__).resolve().parents[1] / "results/matching/matching.json").read_text())
    row = res["pi_T_Q_study_case_B"]["rows"][4]
    assert (row["type"], row["Q"]) == ("pi", 8.0)
    assert mc["yield"] == pytest.approx(row["mc_yield_rl_ge_10dB_in_band"], abs=1e-9)
    # the re-tuned nominal E24 design already misses 10 dB at the band edge (README says so)
    assert row["retuned_e24_with_parasitics"]["worst_rl_in_band_dB"] < 10.0
