import numpy as np
import pytest
import skrf as rf
from skrf.calibration import SOLT

from rfma import vna

FREQ = rf.Frequency(1.0, 6.0, 41, "GHz")


def _dut():
    return rf.Network(frequency=FREQ, s=rf.data.ntwk1.interpolate(FREQ).s)


def _solt(model, true_kit, def_kit, seed=0):
    rng = np.random.default_rng(seed)
    t, d = true_kit.ideals(FREQ), def_kit.ideals(FREQ)
    names = ["short", "open", "load", "thru"]
    cal = SOLT(measured=[model.measure(t[n], rng) for n in names], ideals=[d[n] for n in names])
    cal.run()
    return cal.apply_cal(model.measure(_dut(), rng))


def test_noiseless_solt_recovers_truth_exactly():
    m = vna.make_vna(FREQ, seed=3, noise=0.0)
    kit = vna.KitDefinition()
    c = _solt(m, kit, kit)
    assert np.max(np.abs(c.s - _dut().s)) < 1e-10


def test_raw_measurement_is_far_from_truth():
    m = vna.make_vna(FREQ, seed=3, noise=0.0)
    raw = m.measure(_dut(), np.random.default_rng(0))
    assert np.max(np.abs(raw.s - _dut().s)) > 0.3


def test_noisy_solt_within_tolerance():
    m = vna.make_vna(FREQ, seed=4, noise=1e-3)
    kit = vna.KitDefinition()
    c = _solt(m, kit, kit, seed=7)
    assert np.max(np.abs(c.s - _dut().s)) < 0.02


def test_definition_error_degrades_result():
    m = vna.make_vna(FREQ, seed=3, noise=0.0)
    kit = vna.KitDefinition()
    from dataclasses import replace

    c = _solt(m, replace(kit, load_r=51.0), kit)
    err = np.max(np.abs(c.s - _dut().s))
    assert 1e-3 < err < 0.05


def test_one_port_osl_closed_form():
    m = vna.make_vna(FREQ, seed=5, noise=0.0)
    kit = vna.KitDefinition().ideals(FREQ)
    stds = ["open1", "short1", "load1"]
    gm = np.array([(m.X ** kit[n]).s[:, 0, 0] for n in stds])
    ga = np.array([kit[n].s[:, 0, 0] for n in stds])
    e00, e11, de = vna.one_port_osl(gm, ga)
    assert np.allclose(e00, m.X.s[:, 0, 0])
    assert np.allclose(e11, m.X.s[:, 1, 1])
    assert np.allclose(de, m.X.s[:, 0, 0] * m.X.s[:, 1, 1] - m.X.s[:, 0, 1] * m.X.s[:, 1, 0])
    g_true = 0.3 * np.exp(1j * np.linspace(0, 6, len(FREQ.f)))
    load = rf.Network(frequency=FREQ, s=g_true)
    assert np.allclose(vna.one_port_correct((m.X ** load).s[:, 0, 0], e00, e11, de), g_true)


def test_kit_standards_are_physical():
    k = vna.KitDefinition().ideals(FREQ)
    for n in ("open1", "short1"):
        assert np.allclose(np.abs(k[n].s[:, 0, 0]), 1.0)
    assert np.allclose(k["load1"].s, 0.0)
    assert pytest.approx(0.0, abs=1e-12) == np.max(np.abs(k["thru"].s[:, 1, 0] - 1))
