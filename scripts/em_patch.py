"""FDTD (openEMS) simulation of the analytically designed 2.45 GHz probe-fed patch antenna.

Usage: python scripts/em_patch.py [--substrate ro4003c|fr4] [--iterate] [--threads 4]

Writes results/em/patch_<substrate>_<run>.json and .csv (S11 and Zin vs frequency,
far-field cuts). The patch is copper (conducting sheet, 35 um, 5.8e7 S/m) on a lossy
dielectric (conductivity from tan(delta) at f0); the coax probe is modelled as a 50 ohm
lumped port between ground and patch at the inset distance from the radiating edge.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rfma import patch as pa  # noqa: E402
from rfma.microstrip import FR4, Substrate  # noqa: E402
from rfma.tline import EPS0  # noqa: E402

OUT = ROOT / "results" / "em"
WORK = ROOT / "sim_work"

# RO4003C 60 mil core (datasheet design Dk 3.55, Df 0.0027); thicker core for patch bandwidth.
RO4003C_60 = Substrate("RO4003C-type 1.524 mm", er=3.55, tand=0.0027, h=1.524e-3, t=35e-6)
SUBS = {"ro4003c": RO4003C_60, "fr4": FR4}


def run_patch(sub: Substrate, L, W, y0, tag, f0=2.45e9, fc=1.0e9, threads=4, gnd_margin=20e-3, cells_per_lambda=25):
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.physical_constants import C0

    mm = 1e-3
    Lm, Wm, hm, y0m = L / mm, W / mm, sub.h / mm, y0 / mm
    gx, gy = Lm + 2 * gnd_margin / mm, Wm + 2 * gnd_margin / mm
    sim = WORK / f"patch_{tag}"
    if sim.exists():
        shutil.rmtree(sim)
    sim.mkdir(parents=True)

    fdtd = openEMS(NrTS=60000, EndCriteria=1e-5)
    fdtd.SetGaussExcite(f0, fc)
    fdtd.SetBoundaryCond(["MUR"] * 6)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(mm)
    res = C0 / (f0 + fc) / mm / cells_per_lambda
    box = np.array([gx + 120, gy + 120, 150])
    mesh.AddLine("x", [-box[0] / 2, box[0] / 2])
    mesh.AddLine("y", [-box[1] / 2, box[1] / 2])
    mesh.AddLine("z", [-box[2] / 3, box[2] * 2 / 3])

    kappa = 2 * np.pi * f0 * EPS0 * sub.er * sub.tand
    diel = csx.AddMaterial("substrate", epsilon=sub.er, kappa=kappa)
    diel.AddBox([-gx / 2, -gy / 2, 0], [gx / 2, gy / 2, hm], priority=0)
    mesh.AddLine("z", np.linspace(0, hm, 5))

    cu = dict(conductivity=sub.sigma, thickness=sub.t)
    patch = csx.AddConductingSheet("patch", **cu)
    patch.AddBox([-Lm / 2, -Wm / 2, hm], [Lm / 2, Wm / 2, hm], priority=10)
    fdtd.AddEdges2Grid(dirs="xy", properties=patch, metal_edge_res=res / 2)
    gnd = csx.AddConductingSheet("gnd", **cu)
    gnd.AddBox([-gx / 2, -gy / 2, 0], [gx / 2, gy / 2, 0], priority=10)
    fdtd.AddEdges2Grid(dirs="xy", properties=gnd)

    xf = -Lm / 2 + y0m  # probe position measured from the radiating edge at x = -L/2
    port = fdtd.AddLumpedPort(1, 50, [xf, 0, 0], [xf, 0, hm], "z", 1.0, priority=5, edges2grid="xy")
    mesh.SmoothMeshLines("all", res, 1.4)
    nf2ff = fdtd.CreateNF2FFBox()
    ncells = len(mesh.GetLines("x")) * len(mesh.GetLines("y")) * len(mesh.GetLines("z"))

    t0 = time.time()
    fdtd.Run(str(sim), cleanup=True, verbose=0, numThreads=threads)
    wall = time.time() - t0
    os.chdir(ROOT)  # the solver leaves the process inside the simulation folder

    f = np.linspace(1.8e9, 3.2e9, 1401)
    port.CalcPort(str(sim), f)
    s11 = port.uf_ref / port.uf_inc
    zin = port.uf_tot / port.if_tot
    s11_db = 20 * np.log10(np.abs(s11))
    i = int(np.argmin(s11_db))
    fres = float(f[i])
    ok = s11_db <= -10
    lo = hi = i
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(f) - 1 and ok[hi + 1]:
        hi += 1
    bw10 = float(f[hi] - f[lo]) if ok[i] else 0.0
    # VSWR < 2 bandwidth for comparison with the analytic estimate
    g = np.abs(s11)
    ok2 = (1 + g) / (1 - g) <= 2
    lo2 = hi2 = i
    while lo2 > 0 and ok2[lo2 - 1]:
        lo2 -= 1
    while hi2 < len(f) - 1 and ok2[hi2 + 1]:
        hi2 += 1
    bw_vswr2 = float(f[hi2] - f[lo2]) if ok2[i] else 0.0

    theta = np.arange(-180.0, 181.0, 2.0)
    phi = [0.0, 90.0]
    ff = nf2ff.CalcNF2FF(str(sim), fres, theta, phi, center=[0, 0, hm * mm], verbose=0)
    dmax = float(ff.Dmax[0])
    prad = float(ff.Prad[0])
    port.CalcPort(str(sim), np.array([fres]))
    pacc = float(np.real(port.P_acc[0]))
    eff = prad / pacc
    e_norm = ff.E_norm[0]
    pat_db = 20 * np.log10(e_norm / e_norm.max()) + 10 * np.log10(dmax)
    # front-to-back (theta = 0 vs 180 in the phi = 0 cut)
    i0, i180 = int(np.argmin(np.abs(theta))), int(np.argmin(np.abs(theta - 180)))
    fb = float(pat_db[i0, 0] - pat_db[i180, 0])
    # half-power beamwidths
    def hpbw(cut):
        p = pat_db[:, cut] - pat_db[i0, cut]
        j = i0
        while j < len(theta) - 1 and p[j + 1] >= -3:
            j += 1
        k = i0
        while k > 0 and p[k - 1] >= -3:
            k -= 1
        return float(theta[j] - theta[k])

    out = {
        "tag": tag, "substrate": sub.name, "er": sub.er, "tand": sub.tand, "h_mm": sub.h * 1e3,
        "L_mm": Lm, "W_mm": Wm, "feed_inset_mm": y0m, "ground_mm": [gx, gy],
        "mesh_cells": ncells, "cells_per_lambda_min": cells_per_lambda, "wall_s": round(wall, 1), "threads": threads,
        "f_res_GHz": fres / 1e9, "s11_min_dB": float(s11_db[i]),
        "zin_at_fres": [float(zin[i].real), float(zin[i].imag)],
        "bw_10dB_MHz": bw10 / 1e6, "bw_vswr2_MHz": bw_vswr2 / 1e6,
        "directivity_dBi": 10 * np.log10(dmax), "rad_efficiency": eff,
        "gain_dBi": 10 * np.log10(dmax * eff), "front_to_back_dB": fb,
        "hpbw_E_deg": hpbw(0), "hpbw_H_deg": hpbw(1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"patch_{tag}.json").write_text(json.dumps(out, indent=2))
    np.savetxt(OUT / f"patch_{tag}_s11.csv", np.c_[f / 1e9, s11_db, zin.real, zin.imag], delimiter=",",
               header="f_GHz,s11_dB,zin_re,zin_im", fmt="%.6g", comments="")
    np.savetxt(OUT / f"patch_{tag}_pattern.csv", np.c_[theta, pat_db[:, 0], pat_db[:, 1]], delimiter=",",
               header="theta_deg,phi0_dBi,phi90_dBi", fmt="%.5g", comments="")
    shutil.rmtree(sim, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--substrate", default="ro4003c", choices=SUBS)
    ap.add_argument("--iterate", action="store_true", help="second run with L rescaled to centre f0")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    sub = SUBS[a.substrate]
    f0 = 2.45e9
    d = pa.design_patch(f0, sub.er, sub.h)
    analytic = {k: float(v) for k, v in d.__dict__.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"patch_{a.substrate}_analytic.json").write_text(json.dumps(analytic, indent=2))
    r1 = run_patch(sub, d.L, d.W, d.y0_50, f"{a.substrate}_run1", f0, threads=a.threads)
    print(json.dumps(r1, indent=2))
    if a.iterate:
        # step 2: rescale the resonant length by the simulated frequency error
        scale = r1["f_res_GHz"] * 1e9 / f0
        L2, y2 = d.L * scale, d.y0_50 * scale
        r2 = run_patch(sub, L2, d.W, y2, f"{a.substrate}_run2", f0, threads=a.threads)
        print(json.dumps(r2, indent=2))
        # step 3: recalibrate the cos^2 inset law with the simulated resistance, move the probe
        r_edge_eff = r2["zin_at_fres"][0] / np.cos(np.pi * y2 / L2) ** 2
        y3 = L2 / np.pi * np.arccos(np.sqrt(50.0 / r_edge_eff))
        r3 = run_patch(sub, L2, d.W, y3, f"{a.substrate}_run3", f0, threads=a.threads)
        r3["r_edge_effective_ohm"] = float(r_edge_eff)
        (OUT / f"patch_{a.substrate}_run3.json").write_text(json.dumps(r3, indent=2))
        print(json.dumps(r3, indent=2))
        # mesh-convergence check of the final design
        r4 = run_patch(sub, L2, d.W, y3, f"{a.substrate}_run3_fine", f0, threads=a.threads, cells_per_lambda=40)
        print(json.dumps(r4, indent=2))

if __name__ == "__main__":
    main()
