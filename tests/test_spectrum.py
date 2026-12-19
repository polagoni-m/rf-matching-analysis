import numpy as np
import pytest

from rfma import spectrum as sa


def test_dbm_conversions():
    assert sa.dbm_to_vpk(10.0) == pytest.approx(1.0, rel=1e-3)  # 10 dBm = 1 V peak in 50 ohm
    assert sa.vpk_to_dbm(sa.dbm_to_vpk(-37.0)) == pytest.approx(-37.0)


def test_tone_level_independent_of_rbw():
    fs, n = 1e9, 2**18
    t = np.arange(n) / fs
    x = sa.tone(t, 100e6, -20.0)
    for rbw in (1e6, 100e3, 30e3):
        f, p, _, _ = sa.spectrum(x, fs, rbw)
        assert p[np.argmin(np.abs(f - 100e6))] == pytest.approx(-20.0, abs=0.05)


def test_noise_floor_scales_with_rbw_and_log_bias():
    rng = np.random.default_rng(0)
    fs, n = 1e9, 2**20
    x = sa.thermal_noise(n, fs, -150.0, rng)
    f, p, rbw, _ = sa.spectrum(x, fs, 100e3)
    _, plog, _, _ = sa.spectrum(x, fs, 100e3, detector="log")
    assert np.mean(p) == pytest.approx(-150 + 10 * np.log10(rbw), abs=0.1)
    assert np.mean(plog) - np.mean(p) == pytest.approx(sa.LOG_AVG_BIAS_DB, abs=0.1)
    assert sa.LOG_AVG_BIAS_DB == pytest.approx(-2.507, abs=1e-3)


def test_video_filter_reduces_spread():
    rng = np.random.default_rng(1)
    tr = 10 * np.log10(rng.exponential(size=5000))
    assert np.std(sa.video_filter(tr, 1e5, 1e4, 1e5)) < 0.5 * np.std(tr)
    assert np.array_equal(sa.video_filter(tr, 1e5, 1e5, 1e5), tr)


def test_jitter_of_flat_profile():
    L = sa.phase_noise_profile([(1e3, -120.0), (1e8, -120.0)])
    j = sa.integrated_jitter(L, 1e4, 1e6, 100e6)
    expect = np.sqrt(2 * 1e-12 * (1e6 - 1e4)) / (2 * np.pi * 100e6)
    assert j == pytest.approx(expect, rel=1e-3)


def test_phase_noise_synthesis_matches_profile():
    rng = np.random.default_rng(2)
    fs, n = 100e6, 2**20
    L = sa.phase_noise_profile([(1e3, -80.0), (1e6, -140.0), (5e7, -140.0)])
    phi = sa.synth_phase_noise(n, fs, L, rng)
    P = np.abs(np.fft.rfft(phi)) ** 2 * 2 / (fs * n)
    fr = np.fft.rfftfreq(n, 1 / fs)
    sel = (fr > 0.9e5) & (fr < 1.1e5)
    assert 10 * np.log10(np.mean(P[sel]) / 2) == pytest.approx(float(L(1e5)), abs=0.5)


def test_poly_amplifier_iip3_and_p1db():
    a1, a3 = 10.0, -400.0
    assert sa.poly_iip3_dbm(a1, a3) - sa.poly_p1db_in_dbm(a1, a3) == pytest.approx(9.64, abs=0.01)
    fs, n = 1.024e9, 2**16
    amp = lambda x: sa.amp_poly(x, a1, 0.0, a3)  # noqa: E731
    r = sa.two_tone(amp, -40.0, 100e6, 101e6, fs, n)
    assert sa.iip3_from_two_tone(-40.0, r["p_fund"], r["p_im3_low"]) == pytest.approx(sa.poly_iip3_dbm(a1, a3), abs=0.02)
    assert r["p_im3_low"] == pytest.approx(r["p_im3_high"], abs=0.01)


def test_im3_slope_is_three():
    a1, a3 = 10.0, -400.0
    amp = lambda x: sa.amp_poly(x, a1, 0.0, a3)  # noqa: E731
    pins = [-45.0, -40.0, -35.0]
    im3 = [sa.two_tone(amp, p, 100e6, 101e6, 1.024e9, 2**16)["p_im3_low"] for p in pins]
    assert np.polyfit(pins, im3, 1)[0] == pytest.approx(3.0, abs=0.01)


def test_spur_table_contains_if_and_images():
    tab = sa.spur_table(2.45e9, 2.2e9, max_order=3)
    fs = {round(s["f_Hz"] / 1e6) for s in tab}
    assert {250, 4650, 2200, 2450, 4400, 1950} <= fs
    assert all(s["order"] <= 3 for s in tab)
