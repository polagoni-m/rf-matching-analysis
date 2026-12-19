"""Re-create every committed result. EM runs (openEMS) are opt-in: --em.

python scripts/run_all.py          # analysis, matching, VNA, spectrum, figures (about 1-2 min)
python scripts/run_all.py --em     # also re-run the openEMS patch and filter simulations first
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["matching_study.py", "sparam_analysis.py", "vna_cal.py", "spectrum_sim.py", "make_figures.py"]
EM_STEPS = [["em_patch.py", "--substrate", "ro4003c", "--iterate"], ["em_patch.py", "--substrate", "fr4", "--iterate"],
            ["em_filter.py"]]


def run(args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / args[0]), *args[1:]], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--em", action="store_true")
    a = ap.parse_args()
    if a.em:
        for s in EM_STEPS:
            run(s)
    for s in STEPS:
        run([s])
