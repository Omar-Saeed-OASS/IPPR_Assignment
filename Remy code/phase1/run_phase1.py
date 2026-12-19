"""Run all Phase 1 sections in order with the same arguments.

    python phase1/run_phase1.py                              # train split (cases 400-439)
    python phase1/run_phase1.py --split test --cases 440-449   # test split, frozen parameters
"""

import subprocess
import sys
from pathlib import Path

SECTIONS = ["s1_normalization.py", "s2_spatial_filtering.py", "s3_contrast_enhancement.py",
            "s4_frequency_domain.py", "s5_validation.py"]

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for script in SECTIONS:
        print(f"\n{'=' * 70}\n{script}\n{'=' * 70}")
        subprocess.run([sys.executable, str(here / script), *sys.argv[1:]], check=True)
