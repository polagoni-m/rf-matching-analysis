# Third-party Touchstone data

Copied unmodified from the scikit-rf repository (https://github.com/scikit-rf/scikit-rf,
commit 48ab434, BSD-3-Clause licence, see `LICENSE-scikit-rf.txt`). Checksums in `SHA256SUMS`
are verified by `tests/test_sparam.py`.

| File | Origin in scikit-rf | What it is |
| --- | --- | --- |
| `MSL100.s2p`, `MSL200.s2p` | `doc/source/examples/networktheory/` | 100 mm and 200 mm, 3.00 mm wide microstrip lines on 1.55 mm FR-4, measured by the author of the scikit-rf example "Correlating microstripline model to measurement" (Anritsu MS46524B, 1 MHz-10 GHz, March 2017). Third-party measurement, not made for this project. |
| `diff_2xthru.s4p`, `diff_fdf.s4p`, `diff_dut.s4p` | `doc/source/examples/networktheory/ieeep370deembedding/` | Simulated coupled-microstrip example data from the scikit-rf "IEEEP370 Deembedding" example: 2x-thru fixture, fixture-DUT-fixture, and the DUT alone (ground truth). |

The `.s2p` headers contain the original author's file paths; they are left as published.
