"""Kidney pipeline for one slice or a set of slices.

    from Waled_Kidney.pipeline import run_pipeline
    features, pipeline_mask, original_mask, raw_ct, dice = run_pipeline(ct, gt)

Run a local example with: python Waled_Kidney/pipeline.py --case case_00100
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

if __package__:
    from . import kidney_io, phase1, phase2, phase3
else:  # Running this file directly in VS Code.
    import kidney_io
    import phase1
    import phase2
    import phase3


class PipelineResult(NamedTuple):
    """Five return values. The original KiTS mask keeps all its class IDs."""

    features: dict[str, float]
    pipeline_mask: np.ndarray
    original_mask: np.ndarray | None
    raw_ct: np.ndarray
    dice: float | None

    @property
    def kidney_gt(self):
        if self.original_mask is None:
            return None
        return kidney_io.kidney_reference(self.original_mask)

    def team_row(self, case_id):
        """Optional 12-column record. Keep unresolved cases and avoid feeding labels to the model."""
        label = pd.NA
        gt = self.kidney_gt
        if gt is not None and self.pipeline_mask.any():
            share = gt[self.pipeline_mask].mean()
            if share > 0.50 and np.isfinite(list(self.features.values())).all():
                label = 0
        return {"case_id": case_id, "label": label, **self.features}

    def overlays(self, tumor_mask=None):
        """Return separate RGB views and a combined view of this same CT slice."""
        if __package__:
            from .overlays import kidney_views
        else:
            from overlays import kidney_views
        return kidney_views(self, tumor_mask=tumor_mask)


def run_pipeline(raw_ct, original_mask=None, *, method="adaptive") -> PipelineResult:
    """Accept arrays or PNG paths. No disk writes and no ground truth in prediction or features.

    The kidney prediction is boolean. Dice is in [0, 1], or None without a reference.
    A missing prediction keeps the slice and returns NaN for unmeasurable features.
    """
    raw = kidney_io.read_slice(raw_ct)
    if min(raw.shape) < 8:
        raise ValueError("The input slice is too small for the kidney search regions.")
    reference = None if original_mask is None else kidney_io.read_slice(original_mask)
    if reference is not None and reference.shape != raw.shape:
        raise ValueError("The CT and original mask must have identical dimensions.")
    gt = None if reference is None else kidney_io.kidney_reference(reference)

    enhanced = phase1.enhance(raw)
    prediction = phase2.segment(enhanced, method=method)
    features = phase3.extract_features(enhanced, prediction)

    dice = None if gt is None else float(phase2.evaluate(prediction, gt)[0])
    return PipelineResult(features, prediction, reference, raw, dice)


def run_case(case_id, dataset=None, *, split=None, method="adaptive"):
    """Load a named case from the local folder/ZIP and return the same five values."""
    cases = kidney_io.iter_cases(dataset, split=split, case_id=case_id)
    (_, _, raw_ct, original_mask), = cases
    return run_pipeline(raw_ct, original_mask, method=method)


def iter_results(dataset=None, *, split=None, method="adaptive"):
    """Yield (split, case_id, result) and keep training and testing separate."""
    for part, name, ct, gt in kidney_io.iter_cases(dataset, split=split):
        yield part, name, run_pipeline(ct, gt, method=method)


def main():
    parser = argparse.ArgumentParser(description="Run Phase 1, Phase 2 and Phase 3 on the same slice.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--case", help="Patient ID, e.g. case_00100. Defaults to the first available case.")
    source.add_argument("--image", type=Path, help="Path to a single raw grayscale PNG.")
    source.add_argument("--all", action="store_true", help="Process every matching slice.")
    parser.add_argument("--mask", type=Path, help="Original KiTS mask for --image.")
    parser.add_argument("--dataset", type=Path, help="Kidney_Dataset folder or ZIP.")
    parser.add_argument("--split", choices=kidney_io.SPLITS)
    parser.add_argument("--method", choices=("adaptive", "region_growing"), default="adaptive")
    parser.add_argument("--tumor-mask", type=Path,
                        help="Binary tumour prediction for this exact slice, from the tumour pipeline.")
    parser.add_argument("--output-dir", type=Path, default=kidney_io.ROOT / "outputs" / "overlays")
    args = parser.parse_args()
    if args.mask and not args.image:
        parser.error("Use --mask with --image. Dataset cases already have reference masks.")
    if args.image and (args.dataset or args.split):
        parser.error("Use --image for a single file, or --dataset and --split for a dataset.")
    if args.tumor_mask and not (args.case or args.image):
        parser.error("Choose a specific --case or --image for --tumor-mask.")

    if __package__:
        from .overlays import save_figure
    else:
        from overlays import save_figure

    if args.image:
        cases = [("Single", args.image.stem, args.image, args.mask)]
    else:
        cases = kidney_io.iter_cases(args.dataset, split=args.split, case_id=args.case)
    for part, name, raw, gt in cases:
        result = run_pipeline(raw, gt, method=args.method)
        print(part, name, "Dice", result.dice)
        print(result.features)
        views = result.overlays(tumor_mask=args.tumor_mask)
        output = args.output_dir / part / f"{name}.png"
        save_figure(views, name, result.dice, output)
        print("Overlay", output)
        if not args.all:
            break


if __name__ == "__main__":
    main()
