"""FDTD (openEMS) simulation of the stepped-impedance microstrip low-pass filter.

Usage: python scripts/em_filter.py [--threads 4] [--res 40]

Design: 5th-order 0.5 dB Chebyshev, fc = 3.0 GHz, Z_low 20 ohm / Z_high 110 ohm, on the
RO4003C-type 0.813 mm substrate (rfma.microstrip.RO4003C). Metal is PEC, the dielectric
loss is set from tan(delta) at fc; the analytic model is run with the same assumptions
(conductor loss off) for a like-for-like comparison. Ports are 50 ohm microstrip ports with
the reference planes moved to the filter ends.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rfma import filters as fl  # noqa: E402
from rfma.microstrip import RO4003C, microstrip_synthesize  # noqa: E402
from rfma.tline import EPS0  # noqa: E402

OUT = ROOT / "results" / "em"
WORK = ROOT / "sim_work"
N, RIPPLE, FC = 5, 0.5, 3.0e9


def design():
    sub_pec = replace(RO4003C, sigma=1e15, rough=0.0)
    g = fl.chebyshev_g(N, RIPPLE)
    secs = fl.stepped_impedance_lpf(g, FC, sub_pec)
    return sub_pec, g, secs


def run(threads=4, res_div=40, fmax=8e9):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.physical_constants import C0

    sub, g, secs = design()
    um = 1e-6
    h = sub.h / um
    w50 = microstrip_synthesize(50.0, sub) / um
    feed = 10000.0  # 10 mm 50-ohm feed lines
    total = sum(s.length for s in secs) / um
    x0 = -total / 2
    sim = WORK / "lpf"
    if sim.exists():
        shutil.rmtree(sim)
    sim.mkdir(parents=True)

    fdtd = openEMS(NrTS=120000, EndCriteria=1e-4)
    fdtd.SetGaussExcite(fmax / 2, fmax / 2)
    fdtd.SetBoundaryCond(["PML_8", "PML_8", "PML_8", "PML_8", "PEC", "PML_8"])
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(um)
    res = C0 / (fmax * np.sqrt(sub.er)) / um / res_div
    third = np.array([2 * res / 3, -res / 3]) / 4

    # x: section boundaries and feed ends; y: edges of every strip width with 1/3-2/3 rule
    xs = [x0]
    for s in secs:
        xs.append(xs[-1] + s.length / um)
    mesh.AddLine("x", xs)
    mesh.AddLine("x", [x0 - feed, xs[-1] + feed])
    mesh.SmoothMeshLines("x", res / 2)
    wmax = max(s.w for s in secs) / um
    for wv in sorted({w50, *[s.w / um for s in secs]}):
        mesh.AddLine("y", wv / 2 + third)
        mesh.AddLine("y", -wv / 2 - third)
    mesh.AddLine("y", 0)
    mesh.SmoothMeshLines("y", res / 4)
    mesh.AddLine("y", [-wmax / 2 - 15 * h, wmax / 2 + 15 * h])
    mesh.SmoothMeshLines("y", res)
    mesh.AddLine("z", np.linspace(0, h, 5))
    mesh.AddLine("z", 20 * h)
    mesh.SmoothMeshLines("z", res)

    kappa = 2 * np.pi * FC * EPS0 * sub.er * sub.tand
    diel = csx.AddMaterial("substrate", epsilon=sub.er, kappa=kappa)
    diel.AddBox([mesh.GetLine("x", 0), mesh.GetLine("y", 0), 0], [mesh.GetLine("x", -1), mesh.GetLine("y", -1), h])
    pec = csx.AddMetal("PEC")
    for s, xa, xb in zip(secs, xs[:-1], xs[1:]):
        pec.AddBox([xa, -s.w / um / 2, h], [xb, s.w / um / 2, h], priority=10)
    p1 = fdtd.AddMSLPort(1, pec, [x0 - feed, -w50 / 2, h], [x0, w50 / 2, 0], "x", "z", excite=-1,
                         FeedShift=10 * res, MeasPlaneShift=feed, priority=10)
    p2 = fdtd.AddMSLPort(2, pec, [xs[-1] + feed, -w50 / 2, h], [xs[-1], w50 / 2, 0], "x", "z",
                         MeasPlaneShift=feed, priority=10)
    ncells = len(mesh.GetLines("x")) * len(mesh.GetLines("y")) * len(mesh.GetLines("z"))
    t0 = time.time()
    fdtd.Run(str(sim), cleanup=True, verbose=0, numThreads=threads)
    wall = time.time() - t0
    import os

    os.chdir(ROOT)  # the solver leaves the process inside the simulation folder

    f = np.linspace(0.05e9, fmax, 1600)
    for p in (p1, p2):
        p.CalcPort(str(sim), f, ref_impedance=50)
    s11 = p1.uf_ref / p1.uf_inc
    s21 = p2.uf_ref / p1.uf_inc

    s_an = fl.lpf_sparams(secs, sub, f)
    out = {
        "order": N, "ripple_dB": RIPPLE, "fc_GHz": FC / 1e9, "substrate": sub.name,
        "g": [float(x) for x in g],
        "sections": [{"kind": s.kind, "z0": s.z0, "w_mm": s.w * 1e3, "len_mm": s.length * 1e3} for s in secs],
        "mesh_cells": ncells, "wall_s": round(wall, 1), "max_timesteps": 120000, "end_criteria_dB": -40, "threads": threads, "res_div": res_div,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savetxt(OUT / "lpf_sparams.csv",
               np.c_[f / 1e9, 20 * np.log10(np.abs(s11)), 20 * np.log10(np.abs(s21)),
                     20 * np.log10(np.abs(s_an[:, 0, 0])), 20 * np.log10(np.abs(s_an[:, 1, 0]))],
               delimiter=",", header="f_GHz,em_s11_dB,em_s21_dB,an_s11_dB,an_s21_dB", fmt="%.6g", comments="")
    (OUT / "lpf_em_meta.json").write_text(json.dumps(out, indent=2))
    shutil.rmtree(sim, ignore_errors=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--res", type=int, default=40)
    a = ap.parse_args()
    print(json.dumps(run(a.threads, a.res), indent=2))
