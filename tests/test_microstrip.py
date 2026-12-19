import numpy as np
import pytest
import skrf as rf

from rfma import microstrip as ms
from rfma.tline import C0


def test_wheeler_synthesis_pozar_example_3_7():
    # Pozar 4th ed. Example 3.7: 50 ohm on er = 2.20, d = 0.127 cm -> W/d = 3.081, l(90 deg @ 2.5 GHz) = 2.19 cm
    wh = ms.wheeler_synthesis(50.0, 2.20)
    assert wh == pytest.approx(3.081, abs=0.01)
    z0, ee = ms.microstrip_static(wh * 1.27e-3, 1.27e-3, 2.20)
    lq = C0 / (2.5e9 * np.sqrt(ee)) / 4
    assert lq == pytest.approx(2.19e-2, rel=0.01)
    assert z0 == pytest.approx(50.0, abs=0.6)


@pytest.mark.parametrize("sub", [ms.FR4, ms.RO4003C])
def test_synthesis_round_trip(sub):
    for z in (30.0, 50.0, 75.0, 110.0):
        w = ms.microstrip_synthesize(z, sub)
        assert ms.microstrip_static(w, sub.h, sub.er, sub.t)[0] == pytest.approx(z, abs=1e-6)


@pytest.mark.parametrize("sub", [ms.FR4, ms.RO4003C])
def test_eeff_dispersion_matches_scikit_rf(sub):
    # independent implementation of Hammerstad-Jensen + Kirschning-Jansen in scikit-rf MLine
    w = ms.microstrip_synthesize(50.0, sub)
    fr = rf.Frequency(0.1, 10, 25, "GHz")
    m = rf.media.MLine(frequency=fr, w=w, h=sub.h, t=sub.t, ep_r=sub.er, tand=sub.tand, rho=1 / sub.sigma,
                       rough=sub.rough, disp="kirschningjansen", diel="frequencyinvariant", z0_port=50)
    mine = ms.microstrip(w, sub, fr.f)
    assert np.allclose(mine.eeff, np.real(m.ep_reff_f), rtol=2e-3)
    assert mine.z0[0] == pytest.approx(np.real(m.z0[0]), abs=0.05)


def test_dispersion_monotonic_and_bounded():
    w = ms.microstrip_synthesize(50.0, ms.FR4)
    r = ms.microstrip(w, ms.FR4, np.linspace(1e8, 30e9, 50))
    assert np.all(np.diff(r.eeff) > 0)
    assert r.eeff[-1] < ms.FR4.er and r.eeff[0] > (ms.FR4.er + 1) / 2


def test_losses_scale_with_frequency():
    w = ms.microstrip_synthesize(50.0, ms.FR4)
    r = ms.microstrip(w, ms.FR4, [1e9, 4e9], dispersion=False)
    assert r.alpha_d[1] / r.alpha_d[0] == pytest.approx(4.0, rel=1e-9)
    # conductor loss ~ sqrt(f) times roughness factor (which rises)
    assert r.alpha_c[1] / r.alpha_c[0] >= 2.0
    # FR-4 is dielectric-loss dominated at a few GHz, RO4003C much lower overall
    w2 = ms.microstrip_synthesize(50.0, ms.RO4003C)
    r2 = ms.microstrip(w2, ms.RO4003C, [4e9], dispersion=False)
    assert r.alpha_d[1] > r.alpha_c[1]
    assert r2.loss_db_per_m[0] < 0.5 * r.loss_db_per_m[1]


def test_cpw_matches_scikit_rf():
    fr = rf.Frequency(1, 1, 1, "GHz")
    for s, g in [(1e-3, 0.2e-3), (0.5e-3, 0.15e-3), (2e-3, 0.5e-3)]:
        c = rf.media.CPW(frequency=fr, w=s, s=g, h=1.6e-3, ep_r=4.4, t=None)
        z0, ee = ms.cpw_static(s, g, 1.6e-3, 4.4)
        assert z0 == pytest.approx(np.real(c.z0[0]), rel=2e-3)
        assert ee == pytest.approx(np.real(c.ep_reff[0]), rel=1e-3)


def test_cpw_synthesis():
    s = ms.cpw_synthesize(50.0, 0.2e-3, ms.FR4)
    assert ms.cpw_static(s, 0.2e-3, ms.FR4.h, ms.FR4.er)[0] == pytest.approx(50.0, abs=1e-6)


def test_roughness_factor_limits():
    assert ms.roughness_factor([1e6], 1e-6)[0] == pytest.approx(1.0, abs=1e-3)
    assert ms.roughness_factor([1e12], 1e-6)[0] == pytest.approx(2.0, abs=1e-2)


@pytest.mark.parametrize("er", [2.2, 3.55, 4.4, 10.2])
@pytest.mark.parametrize("t", [0.0, 35e-6])
def test_hammerstad_jensen_static_matches_scikit_rf(er, t):
    # scikit-rf MLine codes the same Hammerstad-Jensen 1980 equations separately. Agreement to
    # 1e-8 over 0.1 <= W/h <= 20 catches a wrong constant even where it only matters for wide strips.
    fr = rf.Frequency(1, 1, 1, "GHz")
    h = 1e-3
    for u in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        m = rf.media.MLine(frequency=fr, w=u * h, h=h, t=t, ep_r=er, tand=0.0, rho=1.7e-8,
                           model="hammerstadjensen", disp="none", diel="frequencyinvariant", z0_port=50)
        z0, ee = ms.microstrip_static(u * h, h, er, t)
        assert z0 == pytest.approx(np.real(m.z0[0]), rel=1e-8)
        assert ee == pytest.approx(np.real(m.ep_reff_f[0]), rel=1e-8)
