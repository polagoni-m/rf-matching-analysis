# rf-matching-analysis

RF design and analysis in Python: transmission-line and microstrip theory, impedance matching at
915 MHz and 2.45 GHz, a patch antenna and a low-pass filter checked with the openEMS FDTD solver,
S-parameter analysis of public Touchstone data, synthetic VNA calibration, and simulated
spectrum-analyser measurements.

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

![Single-stub match on the Smith chart](results/plots/demo_single_stub_smith.gif)

Headline results: openEMS FDTD puts the final 2.45 GHz patch at 2.450 GHz with S11 -35.95 dB; the
E24 re-tuned L-network holds 20.47 dB worst RL across the 2.4 GHz ISM band with 0402 parasitics; SOLT
on synthetic VNA data cuts the passband S21 error from 1.326 dB to 0.02627 dB (max S error after calibration 0.005322); mixed-mode code matches scikit-rf to 3.5e-16.

## What is in it

```mermaid
flowchart LR
  T[rfma.tline<br/>Z0, gamma, Zin, VSWR, RL, ABCD] --> M[rfma.microstrip<br/>Hammerstad-Jensen, Kirschning-Jansen,<br/>losses, CPW]
  T --> MT[rfma.matching<br/>L / pi / T, stubs, QWT,<br/>binomial / Chebyshev, E24, parasitics, Monte-Carlo]
  M --> MT
  M --> P[rfma.patch<br/>TL-model patch design]
  M --> F[rfma.filters<br/>stepped-impedance LPF]
  P --> EM1[scripts/em_patch.py<br/>openEMS FDTD]
  F --> EM2[scripts/em_filter.py<br/>openEMS FDTD]
  T --> SP[rfma.sparam<br/>renormalise, passivity, causality,<br/>mixed mode, de-embed, TDR]
  SP --> D[(public Touchstone<br/>scikit-rf data)]
  F --> V[rfma.vna<br/>synthetic 12-term model,<br/>SOLT / 8-term / TRL]
  S[rfma.spectrum<br/>RBW/VBW, phase noise,<br/>P1dB / IP3, mixer spurs]
```

| Module | Contents |
| --- | --- |
| `rfma/tline.py` | RLGC line Z0 and gamma, lossy input impedance, reflection coefficient, VSWR, return loss, mismatch loss, standing-wave pattern, ABCD and S conversion |
| `rfma/microstrip.py` | microstrip analysis and synthesis (Hammerstad-Jensen 1980 with thickness correction, Kirschning-Jansen dispersion, dielectric and conductor loss with Hammerstad roughness), CPW by conformal mapping; FR-4 and RO4003C-type substrates |
| `rfma/matching.py` | L-networks (all solutions), Q-controlled pi/T, single shunt stub, quarter-wave, binomial and Chebyshev transformers, E-series snapping, 0402-style ESR/ESL/SRF parasitics, re-tuning with parasitics, tolerance Monte-Carlo |
| `rfma/patch.py` | rectangular patch design with the transmission-line model (Balanis ch. 14): W, L, fringing, slot and mutual conductance, inset feed, bandwidth and directivity estimates |
| `rfma/filters.py` | Butterworth / Chebyshev prototypes, stepped-impedance microstrip low-pass filter |
| `rfma/sparam.py` | renormalisation, passivity / reciprocity / causality metrics, single-ended to mixed-mode, T-parameter de-embedding, TDR, multiline eps_eff extraction |
| `rfma/vna.py` | synthetic two-port error model (8-term + switch terms = 12-term), cal-kit standard models, one-port OSL solver |
| `rfma/spectrum.py` | FFT analyser with RBW / log or power detector / VBW emulation, phase-noise synthesis, polynomial amplifier P1dB and two-tone IP3, mixer spur table |

## Docs

[Design notes](docs/DESIGN_NOTES.md): pipeline, key equations, design choices and where each headline number comes from.

## Theory in brief

- **Lines.** Z0 = sqrt((R + jwL)/(G + jwC)) and gamma = alpha + j beta = sqrt((R + jwL)(G + jwC)).
  Zin = Z0 (ZL + Z0 tanh(gamma l)) / (Z0 + ZL tanh(gamma l)) and Gamma = (ZL - Z0)/(ZL + Z0).
  VSWR = (1 + |Gamma|)/(1 - |Gamma|), RL = -20 log|Gamma| and mismatch loss = -10 log(1 - |Gamma|²).
  Moving a distance d towards the source rotates Gamma by -2 beta d on the Smith chart.
- **Microstrip.** Quasi-TEM Z0 and eps_eff come from conformal-mapping fits (Hammerstad-Jensen).
  Dispersion pulls eps_eff towards er as frequency rises (Kirschning-Jansen). Dielectric loss grows
  in proportion to f tan d; conductor loss grows as sqrt(f) times a roughness factor.
- **Matching.** An L-section is set by its loaded Q, Q = sqrt(R_high/R_low - 1). Pi and T networks
  add a virtual resistance to choose a higher Q, which narrows the bandwidth. Stubs and quarter-wave
  sections are the distributed versions. Multi-section binomial and Chebyshev transformers trade
  ripple for bandwidth using the small-reflection theory. Real chip parts add ESR, ESL and a
  self-resonant frequency, which detune high-Q designs first.
- **Calibration.** An error box at each port (e00, e11, e10e01) plus switch terms forms the 12-term
  model. SOLT solves it from known standards, so errors in the standard definitions go straight into
  the result. TRL needs only the line impedance and the reflect sign.
- **Spectrum analysis.** The displayed noise is N0 + 10 log(RBW). Averaging the log-detected noise
  reads 2.51 dB low. Phase noise is L(f) = P(offset)/P(carrier)/RBW. For a cubic nonlinearity,
  IIP3 sits 9.6 dB above the input P1dB, and IM3 rises 3 dB per dB of input.

## How to run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                          # 214 tests; the openEMS test skips if the bindings are missing
python scripts/run_all.py          # re-creates every result except the EM runs (about 1 min)
python scripts/run_all.py --em     # also re-runs the openEMS simulations (needs openEMS)
```

Running `run_all.py` without `--em` on the development machine reproduced every committed file it writes in
`results/` byte for byte. The openEMS files in `results/em/` come from the `--em` runs and record run times.

**openEMS.** The EM runs use openEMS 0.37.0.post1.dev100 (`openEMS-Project` at commit 6290cef), built from source
without root access: fparser, CSXCAD and openEMS were built with CMake into a user prefix, TinyXML was
taken from CSXCAD's `third_party` folder, and the CSXCAD and openEMS Python bindings were pip-installed
into the virtual environment (the far-field step also needs `h5py`). CI does not build openEMS, so the EM test is skipped there. The committed
EM results are still checked by `tests/test_patch.py` and `tests/test_filters.py`.

## Results

All numbers below come from files in `results/`; `tests/test_readme_numbers.py` checks them against
the JSON.

### 1. Transmission-line and microstrip theory

Textbook checks (in `tests/`): Pozar Ex. 3.7 (W/d = 3.081), Ex. 5.1 (L-network 38.8 nH / 0.92 pF and
2.61 pF / 46.1 nH), Ex. 5.2 (stub d = 0.110 / 0.260 wavelengths), Ex. 5.6 (binomial 54.5 / 70.7 / 91.7 ohm),
Ex. 5.7 (Chebyshev 57.5 / 70.7 / 87.0 ohm, 101 % bandwidth), Balanis Ex. 14.1 and 14.3 (patch
R_edge 228.4 ohm). The microstrip eps_eff(f) agrees with the separate scikit-rf `MLine` implementation
within 0.2 % from 0.1 to 10 GHz.

| 50 ohm line at 2.45 GHz | FR-4, 1.6 mm, er 4.4, tan d 0.02 | RO4003C-type, 0.813 mm, er 3.55, tan d 0.0027 |
| --- | --- | --- |
| width | 3.017 mm | 1.776 mm |
| eps_eff (static -> 2.45 GHz) | 3.3025 -> 3.3547 | 2.7531 -> 2.7673 |
| loss | 8.464 dB/m (88 % dielectric) | 2.302 dB/m (39 % dielectric) |

![microstrip theory](results/plots/theory_microstrip.png)

**Model vs third-party measurement.** Fitting er and tan d of this microstrip model to the multiline
eps_eff and loss of the measured FR-4 lines MSL100/MSL200 (0.5-5 GHz) gives er = 4.3697 and
tan d = 0.01527. RMS residuals are 0.022 in eps_eff and 0.176 dB/m in loss. At 2.45 GHz the line
loss is 6.251 dB/m measured and 6.395 dB/m modelled. The TDR impedance plateau of MSL100 reads
48.6 ohm; the fitted model gives 49.43 ohm.

### 2. Matching networks (`results/matching/matching.json`)

Loads are representative equivalent circuits, not specific parts: **A** = 15 ohm in series with C
(-j35 ohm at 915 MHz); **B** = 150 ohm parallel 1.0 pF (23.69 - j54.70 ohm at 2.45 GHz). The
parasitics are representative 0402 values: capacitor ESR 0.15 ohm and ESL 0.35 nH, inductor
Q 40 at 1 GHz and 0.08 pF shunt C.

| 2.45 GHz, load B, L-network "series C 1 pF / shunt L 2.4 nH" family | RL at f0 | worst RL in 2400-2483.5 MHz |
| --- | --- | --- |
| ideal values (0.919 pF, 2.62 nH) | >60 dB | 23.16 dB |
| snapped to E24 with parasitics | 16.45 dB (best match moves to 2339.5 MHz) | 14.63 dB |
| E24 re-tuned with parasitics (1 pF, 2.4 nH) | 26.57 dB | 20.47 dB |

- **Q versus bandwidth (load B).** An ideal pi network has a 10 dB-RL fractional bandwidth of
  18.16 % at Q = 3, 9.24 % at Q = 5 and 5.45 % at Q = 8.
- **Tolerance Monte-Carlo.** Each design was re-tuned with parasitics, then built 1000 times with
  C0G ±0.1 pF or ±2 % capacitors and ±0.1 nH or ±2 % inductors. The fraction of builds with
  RL ≥ 10 dB across the whole ISM band was 100 % for pi Q = 3, 96 % for pi Q = 5, 24 % for T Q = 5
  and 0.7 % for pi Q = 8. For pi Q = 8 the re-tuned nominal E24 design already misses the spec
  (worst in-band RL 7.26 dB), so its low yield reflects the narrow bandwidth of the E24 design as well
  as the part tolerances. The widest-band L-networks reached 100 % yield over 2000 builds, at both
  915 MHz and 2.45 GHz.
- **Single stub on RO4003C-type microstrip.** A 50 ohm line is 1.776 mm wide, with
  lambda_g = 73.56 mm. A short stub of 6.04 mm placed 5.34 mm from the load gives a 528 MHz
  10 dB-RL bandwidth, against 272 MHz for the open-stub version.
- **12.5 -> 50 ohm transformers** (|Gamma| ≤ 0.1, exact cascade simulation). Bandwidth is 17.1 %
  for a single quarter-wave section (theory 17.1 %), 67.9 % for 3-section binomial (theory 74.2 %)
  and 98.2 % for 3-section Chebyshev (theory 100.6 %). The gap comes from the small-reflection
  approximation at a 4:1 ratio. Section widths and lengths on RO4003C are listed in the JSON.

![Smith charts](results/plots/matching_smith.png)
![bandwidth and Monte-Carlo](results/plots/matching_bandwidth_mc.png)

### 3. Patch antenna, analytic design vs openEMS FDTD (`results/em/`, `results/summary.json`)

The patch is a 2.45 GHz probe-fed rectangular patch with copper sheets (35 um) and a lossy dielectric.
The ground plane extends 20 mm beyond the patch on each side.

| | RO4003C-type 1.524 mm | FR-4 1.6 mm |
| --- | --- | --- |
| analytic W x L | 40.56 x 32.06 mm | 37.23 x 28.81 mm |
| FDTD resonance of the analytic design (run 1) | 2.383 GHz (-2.73 %) | 2.378 GHz (-2.94 %) |
| final design after rescaling L and moving the probe (run 3) | 2.450 GHz, S11 -35.95 dB | 2.458 GHz, S11 -29.46 dB |
| 10 dB-RL bandwidth | 37 MHz | 62 MHz |
| directivity (analytic two-slot / FDTD) | 6.37 / 7.30 dBi | 6.09 / 7.07 dBi |
| radiation efficiency | 84.5 % | 49.0 % |
| gain | 6.57 dBi | 3.97 dBi |

The transmission-line model predicts an edge resistance of 288.5 ohm for the RO4003C patch. The FDTD
inset behaviour corresponds to 167.5 ohm, so the cos² inset law was re-fitted with the simulated
resistance before moving the probe. The mesh step is lambda/25 of the free-space wavelength at the top of the excitation band (3.45 GHz),
3.5 mm, which is about lambda/19 in the RO4003C substrate at 2.45 GHz. Refining it to lambda/40 (2.2 mm) moved the final
resonance by 6 MHz. On the finer mesh the RO4003C patch resonates at 2.456 GHz with S11 -34.70 dB, and S11 at
2.450 GHz is -19.04 dB. FR-4 gives more bandwidth but loses about half the accepted power in the
dielectric. Neither design (37 MHz on RO4003C, 62 MHz on FR-4) covers the full 83.5 MHz ISM band on its own.

![patch EM](results/plots/em_patch.png)

### 4. Stepped-impedance low-pass filter, analytic vs openEMS

The filter is a 5th-order 0.5 dB Chebyshev design with fc = 3 GHz, built from 20 ohm and 110 ohm
sections on RO4003C-type 0.813 mm. The aim is to reject the 4.9 GHz second harmonic of a
2.45 GHz transmitter.

| | analytic (ideal steps) | openEMS |
| --- | --- | --- |
| -3 dB frequency | 2.985 GHz | 2.722 GHz (-8.81 %) |
| max insertion loss 0.1-2.5 GHz | 0.308 dB | 0.606 dB |
| worst RL in 2.4-2.4835 GHz | 16.01 dB | 9.9 dB |
| S21 at 4.9 GHz | -24.7 dB | -26.13 dB |

The downward shift of the cutoff from the analytic curve to openEMS is attributed to the step and open-end
fringing capacitance that the cascade model leaves out. The short-line approximation sets the section lengths
(the middle one is 58° long at 3 GHz), so its effect is in both columns: the analytic curve cascades the same
sections as full transmission lines. The next design pass would raise the design fc by about 9 % or shorten the
capacitive sections.

![LPF](results/plots/em_lpf.png)

### 5. S-parameter analysis of public data (`results/sparam/`)

- The renormalisation and mixed-mode code match scikit-rf to 6.7e-14 and 3.5e-16.
- **Quality checks on the third-party MSL100 data.** The largest singular value is 1.00752, a small
  passivity violation in measurement noise. The worst reciprocity error |S - S^T| is 0.04309. The
  IEEE P370 frequency-domain metrics from scikit-rf rate passivity "good" and causality and
  reciprocity "inconclusive". The causality metric flags a deliberately time-advanced response
  (0.9999 of its energy at negative time).
- **IEEE P370 2x-thru de-embedding** of the simulated coupled-line example (scikit-rf data), compared
  with the known DUT over 10 MHz-10 GHz. The worst |Sdd21| error falls from 1.527 dB without
  de-embedding to 0.616 dB with NZC and 0.487 dB with ZC. The worst Sdd11 error falls from 0.9957
  to 0.1258 (NZC).

![MSL multiline and TDR](results/plots/sparam_msl_multiline_tdr.png)
![mixed mode de-embedding](results/plots/sparam_mixed_mode_deembed.png)

### 6. VNA calibration on synthetic data (`results/vna/vna_cal.json`)

The error boxes are random but physically shaped: about -32 dB directivity, -18 dB source match,
cable loss and delay (1.2 ns on port 1, 1.5 ns on port 2), and -22 dB switch terms. The uncorrected S error
of 1.907 includes the phase rotation from these cable delays. Receiver noise has a standard deviation of 1e-3. The
DUT is the analytic LPF, measured from 0.5 to 6 GHz.

| | max abs error in S | max S21 error in passband |
| --- | --- | --- |
| uncorrected | 1.907 | 1.326 dB |
| SOLT (12-term) | 0.005322 | 0.02627 dB |
| 8-term with switch terms | 0.004613 | 0.0303 dB |
| NIST multiline TRL (3 lines) | 0.006069 | 0.02278 dB |
| SOLT, then 2° / 0.05 dB port-2 cable drift | 0.03547 | 0.05441 dB |

- Without noise, SOLT recovers the DUT to 1.47e-15.
- Over 20 noise seeds, the median worst-case SOLT error is 0.006171.
- **Errors in the standard definitions** (noiseless), as the worst |S11| error:
  - open C0 off by 10 fF: 0.03563
  - short delay off by 2 ps: 0.0355
  - load actually 51 ohm: 0.0197
  - undeclared 0.1 nH load inductance: 0.03354
  - TRL line actually 50.5 ohm: 0.009545
- The closed-form one-port OSL solver matches scikit-rf `OnePort` to 1.55e-15.

![VNA calibration](results/plots/vna_calibration.png)

### 7. Spectrum analysis, simulated (`results/spectrum/spectrum.json`)

- **RBW and averaging.** The displayed noise floor scales at 10.036 dB per decade of RBW. A -30 dBm
  tone reads the same at every RBW (spread 0.0 dB). Log-video averaging reads noise -2.48 dB low;
  the theory value is -2.507 dB. Two tones 50 kHz apart are resolved at RBW 30 kHz (4.17 dB dip)
  but not at 100 kHz. The VBW emulation cuts the noise-trace spread from 5.643 dB (VBW = RBW) to
  0.851 dB (VBW = 0.03 RBW).
- **Phase noise.** A 50 MHz oscillator was synthesised from an L(f) profile and re-measured. The
  result is -114.98 dBc/Hz at 100 kHz offset (spec -115) and -134.76 dBc/Hz at 1 MHz (spec -135).
  Across the five offsets from 10 kHz to 10 MHz the largest difference from the profile is 1.17 dB, at 10 kHz
  (-96.17 dBc/Hz against -95).
  RMS jitter over 10 kHz-10 MHz is 8057.0 fs from the profile and 8138.3 fs from the synthesised
  phase.
- **Amplifier** (cubic polynomial, 20 dB gain).
  - Simulated input P1dB is -14.655 dBm; analytic is -14.636 dBm.
  - The IM3 slope is 3.0 dB/dB.
  - Two-tone IIP3 extracted at -40 dBm per tone is -5.004 dBm, against -5 dBm analytic. The
    extraction drifts to -6.549 dBm at -15 dBm per tone as the model compresses.
- **Mixer.** RF 2.45 GHz at -30 dBm and LO 2.2 GHz at +7 dBm. The 250 MHz IF is at -38.03 dBm
  (conversion gain -8.03 dB). All 21 of 21 spectral lines above -120 dBm were identified as
  m·LO ± n·RF products of order 5 or less, as expected for the 5th-order power-series mixer model.

![spectrum](results/plots/spectrum_study.png)

## Design decisions and trade-offs

- **Formulas written out, scikit-rf for cross-checks.** The line, matching, mixed-mode,
  renormalisation, OSL and spectrum code is written from the equations. scikit-rf is used as an
  independent reference in tests, and for SOLT, TRL and IEEE P370, where a reviewed implementation
  is the right tool.
- **A probe-fed patch instead of an inset microstrip feed** keeps the FDTD mesh simple; the coax
  probe is modelled as a 50 ohm lumped port. An inset microstrip feed is the next step.
- **Design loop.** Run 1 uses the textbook dimensions without changes. Runs 2 and 3 apply one
  frequency rescale and one feed correction. All runs are kept so the analytic-vs-EM gap stays
  visible.
- **Re-tuning on the E24 ladder** searches ±3 steps around each ideal value with parasitics
  included. It is a brute-force search, fine for 2-3 parts.

## Limitations

- Simulation and analysis: no network analyser, spectrum analyser or circuit board was used, and the PCB
  designs were not fabricated. The VNA calibration data is synthetic (random error model) and the
  spectrum-analyser signals are simulated. The measured data in the repo are two microstrip-line files
  measured by a third party and published with scikit-rf (see [Data credits](#data-credits)).
- The microstrip Z0 dispersion uses the power-current form; it reads about 1.4 ohm higher than
  scikit-rf's Kirschning-Jansen Z0 model at 5 GHz on 1.6 mm FR-4. Conductor loss uses the
  Rs/(Z0 W) form.
- The patch FDTD uses a lumped-port probe, a finite 20 mm ground margin and Mur absorbing
  boundaries. Dielectric loss is set from tan d at f0 only.
- The filter cascade model has no step or open-end discontinuity models. The FDTD filter uses PEC
  strips, so conductor loss is not included in that comparison.
- Loads and component parasitics are representative, not taken from specific datasheets.
- The spectrum-analyser VBW is an emulation (trace smoothing). The amplifier is memoryless.

## Next steps

- Add discontinuity models (Kirschning step and open-end) and repeat the LPF comparison.
- Inset microstrip-fed patch and a two-element array; co-simulate the matching network with the
  FDTD antenna impedance.
- Fit vendor S-parameter models of real 0402 parts to replace the representative parasitics.

## Data credits

- `data/scikit-rf/MSL100.s2p` and `MSL200.s2p`: measured FR-4 microstrip lines from the scikit-rf
  documentation example "Correlating microstripline model to measurement". They were measured by
  that example's author on an Anritsu MS46524B, not for this project.
- `data/scikit-rf/diff_*.s4p`: simulated coupled-microstrip data from the scikit-rf "IEEEP370
  Deembedding" example.
- scikit-rf bundled example network `ntwk1.s2p` (used in tests).
- All of this data is © scikit-rf developers, BSD-3-Clause (`data/scikit-rf/LICENSE-scikit-rf.txt`),
  copied unmodified from commit 48ab434 with SHA-256 checksums.
- openEMS (GPL-3.0) and CSXCAD (LGPL-3.0) are used as external tools; none of their code is included.

## References

D. M. Pozar, *Microwave Engineering*, 4th ed. · C. A. Balanis, *Antenna Theory*, 4th ed. ·
E. Hammerstad and O. Jensen, MTT-S Digest 1980 · M. Kirschning and R. H. Jansen, Electron. Lett. 1982 ·
R. N. Simons, *Coplanar Waveguide Circuits, Components and Systems* · G. L. Matthaei, L. Young, E. M. T. Jones,
*Microwave Filters, Impedance-Matching Networks, and Coupling Structures* · B. Razavi, *RF Microelectronics* ·
IEEE Std 370-2020.

## License

MIT, see `LICENSE`.
