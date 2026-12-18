"""
Member pipelines for the group prototype.

Every member module exposes the same interface, so app code never needs member-specific branches:

    NAME, ORGAN ("kidney" | "tumour"), TRUE_LABEL (classifier class: 0 kidney, 1 tumour)
    PHASE1, BEST, SECOND (None if the member has only one segmentation algorithm), GT_RULE
    ground_truth(labels)            -> bool mask of the member's organ on a KiTS label slice (0-3)
    run(raw16, gt, pixel_mm)        -> {"enhanced": uint8, "best": bool, "second": bool | None,
                                        "features": {10 group features} | None}

The member modules are thin adapters: the algorithms themselves are imported from each member's own
folder in the repository (aslam_tumour/, Omar code/, Remy code/, Waled_Kidney/), so the demo runs
exactly the code that produced each member's reported results.
"""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLDERS = {
    "aslam": REPO / "aslam_tumour",
    "omar": REPO / "Omar code",
    "remy": REPO / "Remy code",
    "waled": REPO / "Waled_Kidney",
}

# Import roots: the repo (Waled_Kidney package), Aslam's project (ippr, scripts), Omar's folder
# (kidney_pipeline_om, inference) and Remy's Phase 2 folder (common, s1_morphology, s2_segmentation).
for path in (REPO, FOLDERS["aslam"], FOLDERS["omar"], FOLDERS["remy"] / "phase2"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


class MemberError(RuntimeError):
    """A member's pipeline cannot run on this slice (the message is shown in the UI)."""


def load_file_module(name, path):
    """Import a module from a file path (used for files whose folder cannot go on sys.path)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


from . import aslam, omar, remy, waled  # noqa: E402  (after the sys.path setup)

MEMBERS = {m.KEY: m for m in (remy, aslam, omar, waled)}
