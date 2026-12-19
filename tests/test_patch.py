import json
from pathlib import Path

import numpy as np
import pytest

from rfma import patch as pa

ROOT = Path(__file__).resolve().parents[1]


def test_balanis_examples_14_1_and_14_3():
    # Balanis 4th ed. Ex. 14.1 (er 2.2, h 0.1588 cm, 10 GHz): W = 1.186 cm, eeff = 1.972,
    # dL = 0.081 cm, L = 0.906 cm; Ex. 14.3: Rin(edge) = 228.3 ohm, y0 = 0.3126 cm for 50 ohm
    d = pa.design_patch(10e9, 2.2, 0.1588e-2)
    assert d.W == pytest.approx(1.186e-2, abs=0.002e-2)
    assert d.eeff == pytest.approx(1.972, abs=2e-3)
    assert d.dL == pytest.approx(0.081e-2, abs=0.001e-2)
    assert d.L == pytest.approx(0.906e-2, abs=0.002e-2)
    assert d.R_edge == pytest.approx(228.3, abs=1.0)
    assert d.y0_50 == pytest.approx(0.3126e-2, abs=0.003e-2)


def test_inset_law_endpoints():
    assert pa.inset_resistance(200.0, 0.0, 0.03) == pytest.approx(200.0)
    assert pa.inset_resistance(200.0, 0.015, 0.03) == pytest.approx(0.0, abs=1e-9)


def test_two_slot_directivity_reasonable():
    d = pa.design_patch(2.45e9, 3.55, 1.524e-3)
    assert 5.5 < d.D0_dbi < 8.0


@pytest.mark.parametrize("sub", ["ro4003c", "fr4"])
def test_committed_em_results_consistent(sub):
    """Checks the committed openEMS results (no solver needed)."""
    p = ROOT / "results" / "em" / f"patch_{sub}_run3.json"
    if not p.exists():
        pytest.skip("EM results not generated")
    r = json.loads(p.read_text())
    assert abs(r["f_res_GHz"] - 2.45) < 0.02
    assert r["s11_min_dB"] < -20
    assert 0 < r["rad_efficiency"] <= 1
    assert r["gain_dBi"] == pytest.approx(r["directivity_dBi"] + 10 * np.log10(r["rad_efficiency"]), abs=1e-6)
