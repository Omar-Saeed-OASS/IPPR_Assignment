"""
paths.py
Where every input and output lives. All scripts and notebooks take their folders from here, so
the layout is defined once. Paths are relative to the project root (tumour_cad/), which is the
folder the scripts are run from:  python -m scripts.<name>

<run folder>/ (default outputs_tumour_run8, the main run)
  phase0/  manifest.csv, slices/ (raw .npy, mask .npy, normalised .png), previews/
  phase1/  smoothed/ (diffusion, the Phase 2 input), enhanced/ (+ CLAHE), results/ (tables, figures/)
  phase2/  masks/<strategy>/, results/ (tables, figures/, failures/)
  phase3/  team_features/ (one feature row per patient, the group format)
"""
from pathlib import Path

# Anchored to the project folder (aslam_tumour/), so scripts and notebooks work from any working directory.
ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs_tumour_run8"           # the main run (Run 8, tumour target); every script defaults here
DATASET = ROOT.parent / "kits23" / "dataset"     # KiTS23 clone, next to the project folder
CASES_SPLIT = ROOT / "splits" / "history" / "cases_split.csv"   # the 57 cases from 500-588 (history)


# Phase 0
def manifest(out=OUTPUTS):
    return Path(out) / "phase0" / "manifest.csv"


def slices(out=OUTPUTS):
    return Path(out) / "phase0" / "slices"


def previews(out=OUTPUTS):
    return Path(out) / "phase0" / "previews"


# Phase 1
def smoothed(out=OUTPUTS):
    return Path(out) / "phase1" / "smoothed"


def enhanced(out=OUTPUTS):
    return Path(out) / "phase1" / "enhanced"


def phase1_results(out=OUTPUTS):
    return Path(out) / "phase1" / "results"


# Phase 2
def masks(out=OUTPUTS, strategy=None):
    d = Path(out) / "phase2" / "masks"
    return d / strategy if strategy else d


def phase2_results(out=OUTPUTS):
    return Path(out) / "phase2" / "results"


# Phase 3
def phase3_results(out=OUTPUTS, run=None):
    d = Path(out) / "phase3"
    return d / run if run else d
