"""Run all Phase 2 sections in order with the same arguments.

    python phase2/run_phase2.py                 # cases 400-439 (Phase 1 must have been run first)
"""

import subprocess
import sys
from pathlib import Path

SECTIONS = ["s1_morphology.py", "s2_segmentation.py", "s3_validation.py"]

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for script in SECTIONS:
        print(f"\n{'=' * 70}\n{script}\n{'=' * 70}")
        subprocess.run([sys.executable, str(here / script), *sys.argv[1:]], check=True)
