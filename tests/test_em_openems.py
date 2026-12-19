"""Re-runs one coarse openEMS patch simulation; skipped when the openEMS bindings are absent (CI)."""
import pytest

openEMS = pytest.importorskip("openEMS")


@pytest.mark.em
def test_patch_fdtd_resonates_near_design(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("em_patch", root / "scripts" / "em_patch.py")
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    monkeypatch.setattr(em, "OUT", tmp_path / "out")
    monkeypatch.setattr(em, "WORK", tmp_path / "work")
    from rfma import patch as pa

    sub = em.SUBS["ro4003c"]
    d = pa.design_patch(2.45e9, sub.er, sub.h)
    r = em.run_patch(sub, d.L, d.W, d.y0_50, "pytest", threads=2, cells_per_lambda=20)
    # transmission-line model predicts 2.45 GHz; FDTD lands within a few percent
    assert abs(r["f_res_GHz"] - 2.45) / 2.45 < 0.05
    assert r["directivity_dBi"] > 5
