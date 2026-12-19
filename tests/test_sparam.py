from pathlib import Path

import numpy as np
import pytest
import skrf as rf

from rfma import sparam as sp

DATA = Path(__file__).resolve().parents[1] / "data" / "scikit-rf"


@pytest.fixture(scope="module")
def ntwk1():
    return rf.data.ntwk1  # bundled with scikit-rf (BSD-3-Clause)


def test_renormalize_matches_skrf(ntwk1):
    mine = np.array([sp.renormalize(s, 50.0, [25.0, 75.0]) for s in ntwk1.s])
    n = ntwk1.copy()
    n.renormalize([25.0, 75.0])
    assert np.allclose(mine, n.s, atol=1e-12)
    back = np.array([sp.renormalize(s, [25.0, 75.0], 50.0) for s in mine])
    assert np.allclose(back, ntwk1.s, atol=1e-12)


def test_z_s_round_trip(ntwk1):
    s = ntwk1.s[10]
    assert np.allclose(sp.z_to_s(sp.s_to_z(s, 50.0), 50.0), s)
    assert np.allclose(sp.s_to_z(s, 50.0), ntwk1.z[10])


def test_passivity_and_reciprocity_metrics():
    f = rf.Frequency(1, 2, 3, "GHz")
    att = rf.media.DefinedGammaZ0(f).attenuator(-6.0)
    assert np.all(sp.passivity_margin(att.s) < 1)
    assert np.allclose(sp.reciprocity_error(att.s), 0)
    amp = att.copy()
    amp.s[:, 1, 0] *= 10  # gain, non-reciprocal
    assert np.all(sp.passivity_margin(amp.s) > 1)
    assert np.all(sp.reciprocity_error(amp.s) > 0.1)


def test_causality_metric_flags_time_advance():
    f = np.linspace(10e6, 10e9, 1000)
    delayed = 0.9 * np.exp(-2j * np.pi * f * 1e-9)
    advanced = 0.9 * np.exp(+2j * np.pi * f * 1e-9)
    assert sp.causality_metric(delayed, f) < 1e-3
    assert sp.causality_metric(advanced, f) > 0.9


def test_impulse_of_delay_peaks_at_delay():
    f = np.linspace(10e6, 20e9, 2000)
    t, h = sp.impulse_response(np.exp(-2j * np.pi * f * 0.7e-9), f)
    assert t[np.argmax(h)] == pytest.approx(0.7e-9, abs=60e-12)


def test_mixed_mode_matches_skrf_and_round_trips():
    dut = rf.Network(str(DATA / "diff_dut.s4p"))
    mm = sp.se_to_mm(dut.s, [(0, 1), (2, 3)])
    g = dut.copy()
    g.se2gmm(p=2)
    assert np.allclose(mm, g.s, atol=1e-12)
    assert np.allclose(sp.mm_to_se(mm, [(0, 1), (2, 3)]), dut.s, atol=1e-12)


def test_mixed_mode_of_uncoupled_lines():
    # two identical uncoupled lines: Sdd21 = Scc21 = S21 of one line, no mode conversion
    f = rf.Frequency(1, 3, 5, "GHz")
    line = rf.media.DefinedGammaZ0(f).line(30, "deg")
    s = np.zeros((5, 4, 4), complex)
    s[:, [0, 2], [0, 2]] = 0
    s[:, 0, 2] = s[:, 2, 0] = s[:, 1, 3] = s[:, 3, 1] = line.s[:, 1, 0]
    mm = sp.se_to_mm(s, [(0, 1), (2, 3)])
    assert np.allclose(mm[:, 1, 0], line.s[:, 1, 0])
    assert np.allclose(mm[:, 3, 2], line.s[:, 1, 0])
    assert np.allclose(mm[:, 2:, :2], 0)


def test_tparam_deembedding_recovers_dut():
    f = rf.Frequency(1, 5, 51, "GHz")
    med = rf.media.DefinedGammaZ0(f, z0=55.0, z0_port=50.0)
    left, right = med.line(12, "mm"), med.line(20, "mm")
    dut = rf.Network(frequency=f, s=rf.data.ntwk1.interpolate(f).s)
    total = sp.cascade_s(left.s, dut.s, right.s)
    assert np.allclose(total, (left ** dut ** right).s)
    assert np.allclose(sp.deembed(total, left.s, right.s), dut.s, atol=1e-10)


def test_multiline_extraction_on_ideal_lines():
    f = np.linspace(0.1e9, 5e9, 50)
    ee = 3.3
    beta = 2 * np.pi * f * np.sqrt(ee) / 299_792_458.0
    alpha = 0.5  # Np/m
    s_short = np.exp(-(alpha + 1j * beta) * 0.1)
    s_long = np.exp(-(alpha + 1j * beta) * 0.2)
    e, loss = sp.multiline_eeff_loss(s_short, s_long, f, 0.1)
    assert np.allclose(e, ee)
    assert np.allclose(loss, 8.685889638 * alpha)


def test_tdr_of_mismatched_line():
    from rfma import tline as tl

    f = np.linspace(10e6, 20e9, 2000)
    beta = 2 * np.pi * f / 299_792_458.0
    s11 = tl.gamma_load(tl.zin(50.0, 75.0, 1j * beta, 0.1), 50.0)  # 0.1 m of 75 ohm line, 50 ohm load
    t, z = sp.tdr_impedance(s11, f)
    tau = 0.1 / 299_792_458.0
    mid = (t > 0.5 * tau) & (t < 1.5 * tau)
    late = t > 3 * tau
    assert np.median(z[mid]) == pytest.approx(75.0, rel=0.02)
    assert np.median(z[late]) == pytest.approx(50.0, rel=0.02)


def test_data_checksums():
    import hashlib

    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        h, name = line.split()
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == h
