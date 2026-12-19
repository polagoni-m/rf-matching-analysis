import json
from pathlib import Path

import numpy as np
import pytest

from rfma import filters as fl
from rfma.microstrip import RO4003C, microstrip

ROOT = Path(__file__).resolve().parents[1]


def test_chebyshev_g_pozar_table_8_4():
    assert fl.chebyshev_g(5, 0.5) == pytest.approx([1.7058, 1.2296, 2.5408, 1.2296, 1.7058, 1.0], abs=2e-4)
    assert fl.chebyshev_g(4, 0.5) == pytest.approx([1.6703, 1.1926, 2.3661, 0.8419, 1.9841], abs=2e-4)


def test_butterworth_g():
    assert fl.butterworth_g(3) == pytest.approx([1.0, 2.0, 1.0, 1.0])


def test_prototype_response():
    g = fl.chebyshev_g(5, 0.5)
    f = np.array([0.0, 1e9, 2e9])
    il = fl.prototype_lpf_s21_db(g, f, 1e9, 0.5)
    assert il[1] == pytest.approx(-0.5, abs=1e-9)  # ripple level at cutoff
    assert il[2] < -30


def test_stepped_impedance_sections():
    g = fl.chebyshev_g(5, 0.5)
    secs = fl.stepped_impedance_lpf(g, 3e9, RO4003C)
    assert [s.kind for s in secs] == ["C", "L", "C", "L", "C"]
    for s, gk in zip(secs, g):
        beta = microstrip(s.w, RO4003C, [3e9]).beta[0]
        expect = gk * s.z0 / 50 if s.kind == "C" else gk * 50 / s.z0
        assert beta * s.length == pytest.approx(expect)
    # sections are electrically short at cutoff (the middle C section is ~58 deg, a known weak spot)
    assert all(microstrip(s.w, RO4003C, [3e9]).beta[0] * s.length < np.pi / 3 for s in secs)


def test_lpf_lossless_unitary_and_lowpass():
    g = fl.chebyshev_g(5, 0.5)
    secs = fl.stepped_impedance_lpf(g, 3e9, RO4003C)
    f = np.linspace(0.1e9, 6e9, 60)
    s = fl.lpf_sparams(secs, RO4003C, f, lossless=True)
    p = np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2
    assert np.allclose(p, 1.0, atol=1e-9)
    s21 = 20 * np.log10(np.abs(s[:, 1, 0]))
    assert s21[f < 2e9].min() > -1.0
    assert s21[np.argmin(np.abs(f - 4.9e9))] < -15


def test_committed_filter_em_result():
    p = ROOT / "results" / "em" / "lpf_sparams.csv"
    if not p.exists() or p.stat().st_size == 0:
        pytest.skip("EM filter results not generated")
    d = np.loadtxt(p, delimiter=",", skiprows=1)
    f, em21 = d[:, 0], d[:, 2]
    assert em21[(f > 0.3) & (f < 2.0)].min() > -2.0  # passband
    assert em21[np.argmin(np.abs(f - 4.9))] < -15  # 2nd harmonic of 2.45 GHz rejected
