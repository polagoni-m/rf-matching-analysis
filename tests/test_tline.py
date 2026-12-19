import numpy as np
import pytest
import skrf as rf

from rfma import tline as tl


def test_quarter_and_half_wave_identities():
    zl = 30 - 45j
    assert np.isclose(tl.zin_lossless(zl, 75.0, np.pi / 2), 75.0**2 / zl)
    assert np.isclose(tl.zin_lossless(zl, 75.0, np.pi), zl)


def test_short_and_open_stub_reactance():
    th = 0.3
    assert np.isclose(tl.zin_lossless(0.0, 50.0, th), 1j * 50 * np.tan(th))
    assert np.isclose(tl.zin_lossless(np.inf, 50.0, th), -1j * 50 / np.tan(th))


def test_vswr_rl_mismatch_textbook():
    g = tl.gamma_load(100.0, 50.0)
    assert np.isclose(g, 1 / 3)
    assert np.isclose(tl.vswr(g), 2.0)
    assert np.isclose(tl.return_loss_db(g), 9.542, atol=1e-3)
    assert np.isclose(tl.mismatch_loss_db(g), 0.512, atol=1e-3)
    assert np.isclose(tl.gamma_from_vswr(2.0), 1 / 3)


def test_rlgc_lossless_and_low_loss():
    L, C = 250e-9, 100e-12  # 50 ohm, v = 2e8 m/s
    z0, g = tl.rlgc_z0_gamma(0, L, 0, C, 1e9)
    assert np.isclose(z0, 50.0)
    assert np.isclose(g.imag, 2 * np.pi * 1e9 * np.sqrt(L * C))
    R, G = 0.5, 1e-5
    z0, g = tl.rlgc_z0_gamma(R, L, G, C, 1e9)
    assert np.isclose(g.real, R / (2 * 50) + G * 50 / 2, rtol=1e-3)  # Pozar eq. 2.85


def test_lossy_zin_matches_scikit_rf():
    f = rf.Frequency(0.5, 3, 11, "GHz")
    z0 = 60.0
    alpha = 0.8  # Np/m
    gamma = alpha + 1j * 2 * np.pi * f.f / 2e8
    med = rf.media.DefinedGammaZ0(f, z0=z0, gamma=gamma, z0_port=z0)
    zl = 20 + 35j
    load = med.load(tl.gamma_load(zl, z0))
    ntw = med.line(0.137, "m") ** load
    zin_skrf = ntw.z[:, 0, 0]
    assert np.allclose(tl.zin(zl, z0, gamma, 0.137), zin_skrf)


def test_gamma_rotates_on_smith_chart():
    gl = tl.gamma_load(25 + 25j, 50)
    beta = 2 * np.pi / 0.1
    g = tl.gamma_at(gl, 1j * beta, 0.0125)  # lambda/8 -> -90 deg rotation
    assert np.isclose(abs(g), abs(gl))
    assert np.isclose(np.angle(g / gl), -np.pi / 2)


def test_standing_wave_extrema():
    gl = tl.gamma_load(150.0, 50.0)
    beta = 2 * np.pi
    z = np.linspace(-1, 0, 20001)
    v = tl.standing_wave(gl, beta, z)
    assert np.isclose(v.max() / v.min(), tl.vswr(gl), rtol=1e-4)
    # first minimum lambda/4 from a resistive load > Z0
    assert np.isclose(tl.voltage_min_distance(gl, beta), 0.25)


def test_abcd_to_s_matches_skrf_line():
    f = rf.Frequency(1, 2, 3, "GHz")
    med = rf.media.DefinedGammaZ0(f, z0=35.0, z0_port=50.0)
    ntw = med.line(0.05, "m")
    s = tl.abcd_to_s(tl.abcd_line(35.0, med.gamma, 0.05), 50.0)
    assert np.allclose(s, ntw.s)


@pytest.mark.parametrize("zl", [10 + 0j, 300 - 10j, 50 + 80j])
def test_z_gamma_round_trip(zl):
    assert np.isclose(tl.z_from_gamma(tl.gamma_load(zl, 50), 50), zl)
