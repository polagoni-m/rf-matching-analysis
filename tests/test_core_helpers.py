"""Closed-form checks for helper functions that the study scripts rely on but no other test calls directly."""
import numpy as np
import pytest

from rfma import matching as mt
from rfma import microstrip as ms
from rfma import patch as pa
from rfma import sparam as sp
from rfma import spectrum as sa
from rfma import tline as tl

# ------------------------------------------------------------------ tline: ABCD algebra


def test_series_then_shunt_input_impedance():
    z, y, zl = 12 + 30j, 0.004 - 0.02j, 75 - 10j
    m = tl.cascade(tl.abcd_series(z), tl.abcd_shunt(y))
    assert tl.zin_from_abcd(m, zl) == pytest.approx(z + 1 / (y + 1 / zl))
    # open load: Zin = A / C = Z + 1/Y
    assert tl.zin_from_abcd(m, np.inf) == pytest.approx(z + 1 / y)


def test_cascaded_lines_add_length():
    gamma = 0.3 + 40j
    m = tl.cascade(tl.abcd_line(50.0, gamma, 0.01), tl.abcd_line(50.0, gamma, 0.025), tl.abcd_line(50.0, gamma, 0.002))
    assert np.allclose(m, tl.abcd_line(50.0, gamma, 0.037))


def test_series_impedance_s_parameters():
    z, z0 = 30 - 45j, 50.0
    s = tl.abcd_to_s(tl.abcd_series(z), z0)
    assert s[0, 0] == pytest.approx(z / (z + 2 * z0))
    assert s[1, 0] == pytest.approx(2 * z0 / (z + 2 * z0))
    assert s[0, 1] == pytest.approx(s[1, 0])
    # shunt admittance is the dual
    y = 0.01 + 0.02j
    s = tl.abcd_to_s(tl.abcd_shunt(y), z0)
    assert s[0, 0] == pytest.approx(-y * z0 / (2 + y * z0))
    assert s[1, 0] == pytest.approx(2 / (2 + y * z0))


# ------------------------------------------------------------------ matching helpers


def test_loaded_q_min_pozar_example_5_1():
    # ZL = 200 - j100 to 100 ohm: Q = sqrt(200/100 - 1) = 1, symmetric in which side is larger
    assert mt.loaded_q_min(200 - 100j, 100.0) == pytest.approx(1.0)
    assert mt.loaded_q_min(12.5 + 5j, 50.0) == pytest.approx(np.sqrt(3.0))


@pytest.mark.parametrize("x,place,kind", [(40.0, "series", "L"), (-40.0, "series", "C"),
                                          (0.01, "shunt", "C"), (-0.01, "shunt", "L")])
def test_reactance_to_element_reproduces_reactance(x, place, kind):
    f0 = 2.45e9
    w = 2 * np.pi * f0
    e = mt.reactance_to_element(x, place, f0)
    assert (e.kind, e.place) == (kind, place) and e.value > 0
    # series: X = wL or -1/(wC); shunt: B = wC or -1/(wL)
    back = w * e.value if (kind == "L") == (place == "series") else -1 / (w * e.value)
    assert back == pytest.approx(x)


def test_reactance_to_element_drops_zero():
    assert mt.reactance_to_element(0.0, "series", 1e9) is None
    assert mt.reactance_to_element(0.0, "shunt", 1e9) is None


def test_e_series_ladder_and_snap():
    lad = mt.e_series_ladder(mt.E24, decades=range(-12, -10))
    assert len(lad) == 48 and np.all(np.diff(lad) > 0)
    assert lad[0] == pytest.approx(1.0e-12, rel=1e-12, abs=0) and lad[-1] == pytest.approx(9.1e-11, rel=1e-12, abs=0)
    # snapping is nearest on a log scale: 1.04 pF -> 1.0 pF, 1.06 pF -> 1.1 pF
    assert mt.snap(1.04e-12) == pytest.approx(1.0e-12, rel=1e-12, abs=0)
    assert mt.snap(1.06e-12) == pytest.approx(1.1e-12, rel=1e-12, abs=0)


@pytest.mark.parametrize("kind,value,expected", [("C", 4.7e-12, (0.1e-12, True)), ("C", 22e-12, (0.02, False)),
                                                 ("L", 3.9e-9, (0.1e-9, True)), ("L", 10e-9, (0.02, False))])
def test_default_tolerance(kind, value, expected):
    t, ab = mt.default_tolerance(mt.Element(kind, "series", value))
    assert ab is expected[1] and t == pytest.approx(expected[0], rel=1e-9, abs=0)


# ------------------------------------------------------------------ microstrip helpers


def test_skin_depth_copper():
    # copper, 1 GHz: delta = 1 / sqrt(pi f mu0 sigma) = 2.09 um, falls as 1/sqrt(f)
    assert ms.skin_depth(1e9, 5.8e7) == pytest.approx(2.09e-6, rel=2e-3)
    assert ms.skin_depth(4e9) / ms.skin_depth(1e9) == pytest.approx(0.5)


def test_guided_wavelength():
    assert ms.guided_wavelength(1e9, 4.0) == pytest.approx(tl.C0 / 1e9 / 2)


def test_kirschning_jansen_limits():
    sub = ms.FR4
    w = ms.microstrip_synthesize(50.0, sub)
    ee0 = ms.microstrip_static(w, sub.h, sub.er, sub.t)[1]
    f = np.array([1e3, 1e9, 1e10, 1e11, 1e13])
    ee = ms.kirschning_jansen_eeff(f, w, sub.h, sub.er, ee0)
    assert ee[0] == pytest.approx(ee0, rel=1e-9)
    assert np.all(np.diff(ee) > 0)
    assert ee[-1] == pytest.approx(sub.er, rel=1e-3)


# ------------------------------------------------------------------ patch helpers


def test_slot_conductance_asymptotes():
    # Balanis eq. 14-8: G = W^2 / (90 lambda^2) for W << lambda, G = W / (120 lambda) for W >> lambda
    f0 = 2.45e9
    lam = tl.C0 / f0
    assert pa.slot_conductance(0.02 * lam, f0) == pytest.approx((0.02 * lam) ** 2 / (90 * lam**2), rel=0.01)
    assert pa.slot_conductance(30 * lam, f0) == pytest.approx(30 * lam / (120 * lam), rel=0.02)


def test_patch_eeff_wide_strip_limit():
    assert pa.patch_eeff(1.0, 1e-6, 4.4) == pytest.approx(4.4, rel=1e-4)
    assert pa.patch_eeff(1e-3, 1e-3, 4.4) == pytest.approx((5.4 + 3.4 / np.sqrt(13)) / 2)


# ------------------------------------------------------------------ S/T parameters


def test_mixed_mode_matrix_is_orthogonal():
    m = sp.mixed_mode_matrix([(0, 1), (2, 3)], 4)
    assert np.allclose(m @ m.T, np.eye(4))
    # the second pair maps to differential row 1 and common row 3
    assert np.allclose(m[1], [0, 0, 1 / np.sqrt(2), -1 / np.sqrt(2)])
    assert np.allclose(m[3], [0, 0, 1 / np.sqrt(2), 1 / np.sqrt(2)])


def test_s_t_round_trip_and_line_cascade():
    rng = np.random.default_rng(3)
    s = 0.3 * (rng.normal(size=(5, 2, 2)) + 1j * rng.normal(size=(5, 2, 2)))
    s[:, 1, 0] += 0.8
    assert np.allclose(sp.t2s(sp.s2t(s)), s)
    # matched lines: delays add in a cascade
    line = lambda th: np.array([[0, np.exp(-1j * th)], [np.exp(-1j * th), 0]])  # noqa: E731
    assert np.allclose(sp.cascade_s(line(0.4), line(1.1)), line(1.5))


# ------------------------------------------------------------------ spectrum helpers


@pytest.mark.parametrize("window,enbw", [("boxcar", 1.0), ("hann", 1.5), ("blackmanharris", 2.004)])
def test_enbw_bins(window, enbw):
    assert sa.enbw_bins(window, 8192) == pytest.approx(enbw, abs=2e-3)


def test_noise_density_conversion():
    assert sa.noise_density_dbm_hz(-80.0, 1e3) == pytest.approx(-110.0)
    # a log-averaged trace reads 2.507 dB low, so the correction raises the density
    assert sa.noise_density_dbm_hz(-80.0, 1e3, log_detector=True) == pytest.approx(-110.0 + 2.507, abs=1e-3)


def test_tone_power_is_independent_of_bin_offset():
    fs, n = 1.024e6, 2**15
    t = np.arange(n) / fs
    for f0 in (100e3, 100.37e3, 100.5e3 + 3.1):
        f, p, rbw, _ = sa.spectrum(sa.tone(t, f0, -20.0), fs, 1e3)
        assert sa.tone_power(f, p, f0) == pytest.approx(-20.0, abs=0.05)


def test_power_series_mixer_products():
    fs, n = 1.024e6, 2**14
    t = np.arange(n) / fs
    a1 = a2 = 0.1
    x1, x2 = a1 * np.cos(2 * np.pi * 100e3 * t), a2 * np.cos(2 * np.pi * 130e3 * t)
    # only the square-law term: c2 (x1 + x2)^2 puts c2 a1 a2 at the 30 kHz difference
    y = sa.diode_mixer(x1, x2, coeffs=(0.0, 0.0, 0.5))
    amp = 2 * np.abs(np.fft.rfft(y)) / n
    fa = np.fft.rfftfreq(n, 1 / fs)
    assert amp[np.argmin(np.abs(fa - 30e3))] == pytest.approx(0.5 * a1 * a2, rel=1e-9)
    assert amp[np.argmin(np.abs(fa - 230e3))] == pytest.approx(0.5 * a1 * a2, rel=1e-9)
    assert amp[np.argmin(np.abs(fa - 100e3))] < 1e-12
    # linear coefficients only: the mixer is just the sum
    assert np.allclose(sa.diode_mixer(x1, x2, coeffs=(0.0, 1.0)), x1 + x2)


def test_find_peaks_threshold_and_separation():
    f = np.arange(100.0)
    p = np.full(100, -100.0)
    p[[10, 12, 40, 70]] = [-10.0, -20.0, -30.0, -95.0]
    assert sa.find_peaks_db(f, p, -60.0, 5.0) == [10, 40]  # 12 is within 5 Hz of the stronger 10
    assert sa.find_peaks_db(f, p, -60.0, 1.0) == [10, 12, 40]
    assert sa.find_peaks_db(f, p, -99.0, 5.0) == [10, 40, 70]
