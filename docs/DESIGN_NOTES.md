# Design notes

## What it does

`rfma` is a small Python package plus a set of scripts for RF design and analysis: transmission-line and
microstrip models, impedance-matching networks at 915 MHz and 2.45 GHz, a probe-fed patch antenna and a
stepped-impedance low-pass filter compared against openEMS FDTD runs, S-parameter checks on public Touchstone
files, a VNA calibration study and a set of spectrum-analyser measurements. Everything is simulation or analysis.
The only measured data are two FR-4 microstrip lines published with scikit-rf by a third party; the VNA error
boxes are random synthetic models and the spectrum-analyser signals are generated in software. No board was
fabricated and no instrument was used for this project.

## How it works

```mermaid
flowchart TD
  T[rfma/tline.py<br/>Z0, gamma, Zin, Gamma, ABCD] --> MS[rfma/microstrip.py<br/>Hammerstad-Jensen, Kirschning-Jansen, losses]
  T --> MT[rfma/matching.py<br/>L / pi / T, stubs, transformers,<br/>E24, parasitics, Monte-Carlo]
  MS --> MT
  MS --> PA[rfma/patch.py<br/>TL-model patch]
  MS --> FI[rfma/filters.py<br/>stepped-impedance LPF]
  T --> SP[rfma/sparam.py<br/>renormalise, passivity, mixed mode,<br/>T-param de-embed, TDR]
  FI --> VN[rfma/vna.py<br/>synthetic 12-term model, OSL]
  SA[rfma/spectrum.py<br/>RBW/VBW, phase noise, IP3, spurs]

  MT --> S1[scripts/matching_study.py]
  SP --> S2[scripts/sparam_analysis.py]
  VN --> S3[scripts/vna_cal.py]
  SA --> S4[scripts/spectrum_sim.py]
  PA --> E1[scripts/em_patch.py<br/>openEMS, opt-in]
  FI --> E2[scripts/em_filter.py<br/>openEMS, opt-in]
  S1 & S2 & S3 & S4 --> R[(results/*.json)]
  E1 & E2 --> EM[(results/em/)]
  R & EM --> MF[scripts/make_figures.py<br/>plots + results/summary.json]
  MF --> TST[tests/test_readme_numbers.py<br/>README vs JSON]
```

1. **Line theory** ([`rfma/tline.py`](../rfma/tline.py)). RLGC lines, lossy input impedance, reflection
   coefficient, VSWR and return loss, and ABCD matrices with conversion to S-parameters. Every other module
   builds its networks by cascading ABCD matrices from here.
2. **Microstrip** ([`rfma/microstrip.py`](../rfma/microstrip.py)). Static Z0 and eps_eff from the
   Hammerstad-Jensen fits with a thickness correction, Kirschning-Jansen dispersion, dielectric and conductor
   loss with a Hammerstad roughness factor, synthesis by root finding, and CPW by conformal mapping.
3. **Matching** ([`rfma/matching.py`](../rfma/matching.py)). Closed-form L-sections (all solutions),
   pi and T networks set by a virtual resistance, single shunt stubs, quarter-wave, binomial and Chebyshev
   transformers. Designs are then snapped to the E24 ladder, given chip parasitics, re-tuned and run through a
   tolerance Monte-Carlo. Driven by [`scripts/matching_study.py`](../scripts/matching_study.py).
4. **Patch and filter** ([`rfma/patch.py`](../rfma/patch.py), [`rfma/filters.py`](../rfma/filters.py)).
   Analytic designs that [`scripts/em_patch.py`](../scripts/em_patch.py) and
   [`scripts/em_filter.py`](../scripts/em_filter.py) hand to openEMS. The EM runs are opt-in
   (`run_all.py --em`); their outputs are committed under `results/em/`.
5. **S-parameters** ([`rfma/sparam.py`](../rfma/sparam.py)). Renormalisation, passivity and reciprocity
   metrics, a time-domain causality metric, single-ended to mixed-mode conversion, T-parameter de-embedding,
   TDR and multiline eps_eff extraction, applied to the scikit-rf data in
   [`data/scikit-rf/`](../data/scikit-rf/) by [`scripts/sparam_analysis.py`](../scripts/sparam_analysis.py).
6. **VNA calibration** ([`rfma/vna.py`](../rfma/vna.py), [`scripts/vna_cal.py`](../scripts/vna_cal.py)).
   A random but physically shaped error model wraps the analytic LPF; SOLT, 8-term and multiline TRL
   (scikit-rf implementations) are compared, and a closed-form one-port OSL solver is checked against scikit-rf.
7. **Spectrum analysis** ([`rfma/spectrum.py`](../rfma/spectrum.py),
   [`scripts/spectrum_sim.py`](../scripts/spectrum_sim.py)). An FFT analyser with RBW, power or log
   detection and a VBW emulation; phase-noise synthesis; a polynomial amplifier for P1dB and two-tone IP3; a
   power-series mixer and its spur table.
8. **Figures and summary** ([`scripts/make_figures.py`](../scripts/make_figures.py)) draws the plots and writes
   `results/summary.json`. [`scripts/run_all.py`](../scripts/run_all.py) runs steps 3-8 in order, and
   [`tests/test_readme_numbers.py`](../tests/test_readme_numbers.py) checks the README numbers against the JSON.

## Key equations

**Input impedance and reflection** ([`tline.zin`](../rfma/tline.py), `tline.gamma_load`)

$$Z_{in} = Z_0\,\frac{Z_L + Z_0\tanh(\gamma l)}{Z_0 + Z_L\tanh(\gamma l)},\qquad \Gamma = \frac{Z_L - Z_0}{Z_L + Z_0}$$

$Z_0$ is the line impedance, $Z_L$ the load, $\gamma = \alpha + j\beta$ the propagation constant and $l$ the
line length. Return loss is $-20\log_{10}|\Gamma|$ (`tline.return_loss_db`).

**Loaded Q of a matching section** ([`matching.loaded_q_min`](../rfma/matching.py), `matching.pi_network`)

$$Q_{min} = \sqrt{\frac{R_{high}}{R_{low}} - 1},\qquad R_v = \frac{R_{high}}{Q^2 + 1}$$

An L-section has the minimum Q set by the resistance ratio. A pi network inserts a virtual resistance $R_v$
below both terminations to reach a chosen higher $Q$, which narrows the bandwidth.

**Binomial transformer** ([`matching.binomial_impedances`](../rfma/matching.py))

$$\ln\frac{Z_{k+1}}{Z_k} = 2\,\Gamma_k = 2\cdot 2^{-(N+1)}\binom{N}{k}\ln\frac{Z_L}{Z_0}$$

$N$ is the number of sections. With the logarithmic form the last section lands exactly on $Z_L$.

**Microstrip dielectric loss** ([`microstrip.microstrip`](../rfma/microstrip.py))

$$\alpha_d = \frac{k_0\,\varepsilon_r(\varepsilon_{eff} - 1)\tan\delta}{2\sqrt{\varepsilon_{eff}}\,(\varepsilon_r - 1)},\qquad \alpha_c = \frac{R_s}{Z_0 W}K_{rough},\quad R_s = \sqrt{\pi f\mu_0/\sigma}$$

$k_0$ is the free-space wavenumber, $\tan\delta$ the loss tangent, $W$ the strip width and $K_{rough}$ the
Hammerstad roughness factor (`microstrip.roughness_factor`). $\alpha_d$ grows as $f$, $\alpha_c$ as $\sqrt f$.

**Patch edge resistance and inset feed** ([`patch.design_patch`](../rfma/patch.py), `patch.inset_resistance`)

$$R_{edge} = \frac{1}{2(G_1 + G_{12})},\qquad R_{in}(y_0) = R_{edge}\cos^2\!\left(\frac{\pi y_0}{L}\right)$$

$G_1$ is the single-slot conductance, $G_{12}$ the mutual conductance, $L$ the patch length and $y_0$ the
feed distance from the radiating edge.

**One-port error model** ([`vna.one_port_osl`](../rfma/vna.py), `vna.one_port_correct`)

$$\Gamma_m = e_{00} + \Gamma_a\Gamma_m e_{11} - \Gamma_a\Delta_e,\qquad \Gamma_a = \frac{\Gamma_m - e_{00}}{\Gamma_m e_{11} - \Delta_e}$$

$\Gamma_m$ is the measured and $\Gamma_a$ the actual reflection; $e_{00}$ directivity, $e_{11}$ source match
and $\Delta_e = e_{00}e_{11} - e_{10}e_{01}$. Three known standards give three linear equations per frequency.

**Cubic nonlinearity** ([`spectrum.poly_iip3_dbm`](../rfma/spectrum.py), `spectrum.poly_p1db_in_dbm`)

$$A_{IIP3} = \sqrt{\tfrac{4}{3}\left|\tfrac{a_1}{a_3}\right|},\qquad A_{1dB} = \sqrt{0.145\left|\tfrac{a_1}{a_3}\right|}$$

for $y = a_1x + a_3x^3$, so IIP3 sits 9.6 dB above the input P1dB.

**Log-averaging bias** ([`spectrum.LOG_AVG_BIAS_DB`](../rfma/spectrum.py))

$$\Delta = -10\log_{10}\!\left(e^{\gamma_E}\right) \approx -2.507\ \text{dB}$$

$\gamma_E$ is the Euler-Mascheroni constant. Averaging the dB values of Gaussian noise reads this much below
the true power; `spectrum.noise_density_dbm_hz` adds it back.

## Design choices

- **Formulas written out, scikit-rf as the reference.** Line, matching, mixed-mode, renormalisation, OSL and
  spectrum code is written from the equations and checked against scikit-rf in the tests, instead of calling
  scikit-rf directly, so each step is visible. SOLT, TRL and IEEE P370 de-embedding use scikit-rf because a
  reviewed implementation is the safer choice there.
- **ABCD cascades over a circuit simulator.** Every lumped and distributed network is a product of 2x2 ABCD
  matrices over a frequency vector. This keeps the Monte-Carlo (1000-2000 builds per design) fast in numpy.
- **Brute-force E24 re-tuning over an optimiser.** `retune_with_parasitics` tries ±3 ladder steps around each
  ideal value with parasitics included. With 2-3 parts this is exhaustive and cheap, and it cannot land in a
  local minimum.
- **Probe-fed patch over an inset microstrip feed.** The coax probe is a 50 ohm lumped port, which keeps the
  FDTD mesh simple. The analytic design is simulated unchanged first (run 1), then corrected once in frequency
  and once in feed position, and all runs are kept so the analytic-vs-EM gap stays visible.
- **Synthetic VNA error boxes with fixed seeds over recorded instrument data.** No instrument was available;
  a seeded random model with realistic directivity, source match and switch terms lets every calibration
  method be compared against a known truth.
- **EM runs opt-in.** openEMS is built from source and is slow, so CI re-runs only the analytic scripts; the
  committed EM outputs are still checked by `tests/test_patch.py` and `tests/test_filters.py`.
- **README numbers tested.** `tests/test_readme_numbers.py` reads each headline number from the JSON, so the
  README cannot drift from the results without a failing test.

## Limits and assumptions

- Simulation and analysis only. Nothing was fabricated or measured for this project; the calibration and
  spectrum studies use synthetic signals.
- Loads and component parasitics are representative equivalent circuits, not taken from specific datasheets.
- Microstrip Z0 dispersion uses a simple power-current form; conductor loss uses the Rs/(Z0 W) form.
- The filter cascade model has no step or open-end discontinuity models, which is the main reason the openEMS
  cutoff sits 8.81 % lower. The FDTD filter uses PEC strips, so conductor loss is left out of that comparison.
- The patch FDTD uses a lumped-port probe, a finite 20 mm ground margin and Mur absorbing boundaries, with
  dielectric loss set from tan d at f0 only. One mesh-refinement check was run per final design.
- Monte-Carlo yields come from 1000 builds per pi/T design and 2000 per L-network, with one seed each.
- The VBW is a trace-smoothing emulation and the amplifier is memoryless.

## Where the numbers come from

| Headline result (README) | Value | Produced by | Output file |
| --- | --- | --- | --- |
| 50 ohm width, FR-4 / RO4003C-type | 3.017 / 1.776 mm | `scripts/make_figures.py` | `results/summary.json` |
| Fitted er, tan d of measured MSL lines | 4.3697, 0.01527 | `scripts/sparam_analysis.py` | `results/sparam/msl_measured.json` |
| L-network worst in-band RL: ideal / E24 + parasitics / re-tuned | 23.16 / 14.63 / 20.47 dB | `scripts/matching_study.py` | `results/matching/matching.json` |
| Pi network 10 dB-RL bandwidth at Q = 3 / 5 / 8 | 18.16 / 9.24 / 5.45 % | `scripts/matching_study.py` | `results/matching/matching.json` |
| Monte-Carlo yield, pi Q = 3 / pi Q = 5 / T Q = 5 / pi Q = 8 | 100 / 96 / 24 / 0.7 % | `scripts/matching_study.py` | `results/matching/matching.json` |
| 3-section Chebyshev bandwidth, simulated / theory | 98.2 / 100.6 % | `scripts/matching_study.py` | `results/matching/matching.json` |
| Patch FDTD resonance of analytic design, RO4003C / FR-4 | -2.73 / -2.94 % | `scripts/em_patch.py`, `scripts/make_figures.py` | `results/em/patch_*.json`, `results/summary.json` |
| Final patch S11, RO4003C / FR-4 | -35.95 / -29.46 dB | `scripts/em_patch.py` | `results/summary.json` |
| LPF -3 dB frequency, analytic / openEMS | 2.985 / 2.722 GHz | `scripts/em_filter.py` | `results/em/lpf_em_meta.json`, `results/summary.json` |
| De-embedded worst Sdd21 error, raw / NZC / ZC | 1.527 / 0.616 / 0.487 dB | `scripts/sparam_analysis.py` | `results/sparam/mixed_mode_deembed.json` |
| Worst S error: uncorrected / SOLT / 8-term / TRL | 1.907 / 0.005322 / 0.004613 / 0.006069 | `scripts/vna_cal.py` | `results/vna/vna_cal.json` |
| Log-averaging bias, simulated / theory | -2.48 / -2.507 dB | `scripts/spectrum_sim.py` | `results/spectrum/spectrum.json` |
| Phase noise at 100 kHz / 1 MHz offset | -114.98 / -134.76 dBc/Hz | `scripts/spectrum_sim.py` | `results/spectrum/spectrum.json` |
| Two-tone IIP3 at -40 dBm per tone / analytic | -5.004 / -5 dBm | `scripts/spectrum_sim.py` | `results/spectrum/spectrum.json` |

`python scripts/run_all.py` re-creates every file above except the `results/em/` runs; add `--em` to re-run
openEMS as well.
