"""
run_phase2_tumour.py
Phase 2: segments the renal TUMOUR (KiTS23 label 2) on every slice of the run with Aslam's two
strategies, scores it against the ground truth, and saves masks, tables and figures.

  Strategy A  adaptive (local) thresholding + morphology   (tumour_segmentation.tumour_adaptive)
  Strategy B  k-means clustering of the body's grey levels  (tumour_segmentation.tumour_kmeans)

Inputs, in the run folder (--work; default outputs_tumour_run8, the main run):
  <work>/phase1/smoothed/<stem>.png    algorithm input (anisotropic diffusion, before CLAHE)
  <work>/phase0/slices/<stem>_raw.npy  body and spine only (Otsu and a percentile, no HU)
  <work>/phase0/slices/<stem>_mask.npy ground truth, read only by the scoring code

How the parameters were chosen (training patients only, tumour Dice)
  All values in PARAMS were set with one-at-a-time sweeps on 18 training patients from cases
  500-588 in the first tumour run (16 Dec 2026), then locked. The one later change, the
  Strategy A block size (150 -> 250 mm), was confirmed by grouped 5-fold cross-validation on the
  training patients (--cv-check; 250 mm chosen in 5 of 5 folds on the main run's training set).
  Strategy B (k-means, added 18 Dec 2026 in place of seeded region growing, which another team
  member had chosen first) was tuned on the main run's training slices only, with grouped 5-fold
  CV over patients: number of clusters and which to keep, then B's own opening and restore
  sizes (B overrides the shared open_mm and restore_mm), then the scoring weights (unchanged).
  Held-out estimate 0.778.
  No test patient was used for any choice.

Scoring (per slice and strategy)
  tumour_dice, tumour_iou, precision, recall : predicted tumour vs label == 2
  An empty prediction scores 0 (every slice in the set contains tumour).

Outputs (<work>/phase2/)
  masks/<strategy>/<stem>_tumour.npy|png
  results/metrics_per_slice.csv     one row per slice x strategy (train and test)
  results/summary.md|csv            per split and strategy
  results/cv_block_check.csv        (--cv-check)
  results/figures/compare/<stem>.png   A vs B overlays (red = predicted, green = ground truth)
  results/figures/dice_boxplot.png
  results/failures/                 3 worst test slices per strategy + failures.csv

Usage (from tumour_cad):
    python -m scripts.run_phase2_tumour --cv-check
    python -m scripts.run_phase2_tumour
"""
import argparse
import copy
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ippr import paths
from ippr.ct_utils import LABEL_TUMOUR
from ippr.seg_metrics import dice, iou, precision_recall
from ippr.segmentation import prepare_slice
from ippr.tumour_segmentation import TUMOUR_STRATEGIES, add_body_edge
from ippr.visualise import crop_box, overlay

WORK = Path("outputs_tumour_run8")   # the main run (Run 8)

# ---- LOCKED parameters (sizes in mm; chosen on training patients, see the module docstring) ----
PARAMS = {
    # spine detection (segmentation.find_spine): bright bone pixels near the body's midline
    "region": {"bone_percentile": 95, "spine_band": 0.2, "spine_min_area_mm2": 200},
    "shared": {
        # grey-level cuts (tissue_cuts): fat cut = Otsu on the body; bright cut = this percentile
        # of the soft-tissue pixels. Sweep (tumour Dice, A): 85 -> 0.40, 90 -> 0.57, 95 -> 0.51
        "upper_pct": 90,
        # opening that cuts bridges to neighbouring organs. Sweep (A / B): 6 mm 0.53 / 0.34,
        # 9 mm 0.56 / 0.45, 12 mm 0.57 / 0.52, 15 mm 0.48 / 0.56. Larger discs separate more
        # but erase small tumours.
        "open_mm": 12.0,
        "restore_mm": 3.0,          # give back the outline the opening shaved off
        "close_mm": 5.0,
        # blob tests
        "min_area_mm2": 400, "max_area_mm2": 16000,
        "min_solidity": 0.6,        # sweep: 0.6 > 0.75 > 0.85 (necrotic tumours are irregular)
        "max_eccentricity": 0.95,
        "skin_mm": 8, "max_outer_edge": 0.15,
        # No search window: the whole body is searched (automatic ROIs ruled out, 18 Dec 2026).
        # scoring weights (select_tumour). Contact with bright tissue, sweep: 0 -> 0.48,
        # 1 -> 0.52, 3 -> 0.57 (A)
        "w_size": 1.0, "w_solid": 1.0, "w_contact": 3.0, "w_dx": 1.0, "w_dy": 1.0, "w_round": 0.0,
        "expect_dx_frac": 0.45, "expect_dy_mm": -31.0,
    },
    # Strategy A: Sauvola-style rule I > local_mean + c * local_std over block_mm.
    # c sweep: -0.5 -> 0.56, 0 -> 0.57, 0.25 -> 0.31. Block: 250 mm by grouped CV (--cv-check).
    "A_adaptive": {"block_mm": 250.0, "c": 0.0},
    # Strategy B: k-means on the body's grey levels; k clusters, drop the n_dark darkest and
    # n_bright brightest. Tuned on the 82 training slices only (18 Dec 2026), each step chosen by
    # grouped 5-fold CV over patients (docs/phase2_findings.md):
    #   clusters: k 5-18 compared; k 12/16 with the darkest ~45% of clusters dropped were best
    #   B leaked into neighbouring tissue (recall ~0.93, precision ~0.55), so B uses a larger
    #   opening and no restore: open 12 -> 0.757 (k 12), 16 -> 0.771, 18 -> 0.777, 20 -> 0.768,
    #   22-24 lower (k 16); restore 3 mm slightly worse than 0; scoring weights unchanged
    #   (the shared ones were chosen in 5 of 5 folds). CV estimate 0.778.
    "B_kmeans": {"k": 16, "n_dark": 7, "n_bright": 1, "open_mm": 18.0, "restore_mm": 0.0},
}


def load_slice(work, stem):
    img = cv2.imread(str(paths.smoothed(work) / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    raw = np.load(paths.slices(work) / f"{stem}_raw.npy").astype(np.float32)
    gt = np.load(paths.slices(work) / f"{stem}_mask.npy")
    return img, raw, gt


def run_slices(work, manifest, params, strategies=tuple(TUMOUR_STRATEGIES), keep=False):
    """Segment and score every slice. Returns the per-slice table and, if keep, the masks."""
    rows, kept = [], {}
    for r in manifest.itertuples():
        img, raw, gt = load_slice(work, r.stem)
        prep = prepare_slice(raw, r.pixel_mm, params["region"])
        add_body_edge(prep, r.pixel_mm, params["shared"])
        gt_t = gt == LABEL_TUMOUR
        res = {}
        for s in strategies:
            tum, info = TUMOUR_STRATEGIES[s](img, prep, r.pixel_mm, {**params["shared"], **params[s]})
            prec, rec = precision_recall(tum, gt_t)
            rows.append({"stem": r.stem, "case": r.case, "split": r.split,
                         "strategy": s, "tumour_mm2": gt_t.sum() * r.pixel_mm ** 2,
                         "tumour_dice": dice(tum, gt_t), "tumour_iou": iou(tum, gt_t),
                         "precision": prec, "recall": rec, "found": bool(tum.any())})
            res[s] = tum
        if keep:
            kept[r.stem] = (img, gt, res)
    return pd.DataFrame(rows), kept


def cv_block_check(work, manifest, blocks=(150.0, 250.0), n_folds=5):
    """
    Grouped cross-validation of the Strategy A block size on the training patients only.
    Each fold: choose the block with the best mean Dice on the other folds' patients, then score
    it on the held-out patients. The mean held-out Dice is a fairer estimate than a score on the
    same patients the value was chosen on. Returns (per-fold table, per-block training means).
    """
    from sklearn.model_selection import GroupKFold
    train = manifest[manifest.split == "train"].reset_index(drop=True)
    per_block = {}
    for b in blocks:
        p = copy.deepcopy(PARAMS)
        p["A_adaptive"]["block_mm"] = b
        df, _ = run_slices(work, train, p, ("A_adaptive",))
        per_block[b] = df.set_index("stem").tumour_dice
    scores = pd.DataFrame(per_block)
    cases = train.set_index("stem").case.reindex(scores.index)
    folds = []
    for k, (tr, te) in enumerate(GroupKFold(n_folds).split(scores, groups=cases)):
        best = scores.iloc[tr].mean().idxmax()
        folds.append({"fold": k + 1, "chosen_block_mm": best, "heldout_patients": cases.iloc[te].nunique(),
                      "heldout_dice": scores.iloc[te][best].mean()})
    return pd.DataFrame(folds), scores.mean()


def summarise(df):
    rows = []
    for (sub, s), d in df.groupby(["split", "strategy"]):
        rows.append({"split": sub, "strategy": s, "n_slices": len(d), "n_patients": d.case.nunique(),
                     "dice_mean": d.tumour_dice.mean(), "dice_std": d.tumour_dice.std(),
                     "dice_median": d.tumour_dice.median(), "iou_mean": d.tumour_iou.mean(),
                     "precision_mean": d.precision.mean(), "recall_mean": d.recall.mean(),
                     "slices_dice_ge_075": int((d.tumour_dice >= 0.75).sum()),
                     "slices_dice_lt_010": int((d.tumour_dice < 0.10).sum())})
    order = {"test": 0, "train": 1}
    return pd.DataFrame(rows).sort_values(["split", "strategy"], key=lambda c: c.map(order) if c.name == "split" else c)


def summary_markdown(summ):
    lines = ["| Split | Strategy | Slices (patients) | Tumour Dice mean ± std | Median | IoU | "
             "Precision | Recall | Slices >= 0.75 | Slices < 0.10 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        lines.append(f"| {r.split} | {r.strategy} | {r.n_slices} ({r.n_patients}) | {r.dice_mean:.3f} ± "
                     f"{r.dice_std:.3f} | {r.dice_median:.3f} | {r.iou_mean:.3f} | {r.precision_mean:.3f} | "
                     f"{r.recall_mean:.3f} | {r.slices_dice_ge_075} | {r.slices_dice_lt_010} |")
    return "\n".join(lines) + "\n"


def failure_reason(row):
    """One-line description of how a poor tumour mask went wrong (ground truth used only to describe)."""
    if not row.found:
        return "No candidate passed the tests (tumour not separated from its neighbours, or outside the grey-level band)."
    if row.precision < 0.2:
        return f"Wrong structure picked (precision {row.precision:.2f}): another organ or muscle chosen instead of the tumour."
    if row.precision < 0.6 and row.recall >= 0.6:
        return f"Leaked into neighbouring tissue (precision {row.precision:.2f}, recall {row.recall:.2f})."
    if row.recall < 0.6 and row.precision >= 0.6:
        return f"Under-segmented: found {row.recall:.0%} of the tumour (dark necrotic or bright parts left out)."
    return f"Partly wrong (precision {row.precision:.2f}, recall {row.recall:.2f})."


def fig_compare(img, gt, res, df_slice, path, title):
    gt_t = gt == LABEL_TUMOUR
    box = crop_box(gt_t, *res.values(), margin=40)
    r0, r1, c0, c1 = box
    fig, axes = plt.subplots(1, len(res), figsize=(5 * len(res), 4.6))
    for ax, (s, m) in zip(np.atleast_1d(axes), res.items()):
        d = df_slice[df_slice.strategy == s].iloc[0]
        ax.imshow(overlay(img, m, gt_t, thickness=2)[r0:r1, c0:c1])
        ax.set_title(f"{s}: tumour Dice {d.tumour_dice:.2f}", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{title}  (red = predicted, green = ground truth)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--cv-check", action="store_true",
                    help="grouped 5-fold CV of the block size on training patients, then stop")
    args = ap.parse_args()
    work = Path(args.work)
    out = paths.phase2_results(work)
    (out / "figures" / "compare").mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(paths.manifest(work))
    params = PARAMS
    if args.cv_check:
        folds, means = cv_block_check(work, manifest)
        folds.to_csv(out / "cv_block_check.csv", index=False)
        print(folds.round(3).to_string(index=False))
        print("training mean Dice by block (A):", means.round(3).to_dict())
        print(f"grouped-CV estimate (A): {folds.heldout_dice.mean():.3f}")
        return

    df, kept = run_slices(work, manifest, params, keep=True)
    df.to_csv(out / "metrics_per_slice.csv", index=False)
    for stem, (img, gt, res) in kept.items():
        for s, m in res.items():
            d = paths.masks(work, s)
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{stem}_tumour.npy", m.astype(np.uint8))
            cv2.imwrite(str(d / f"{stem}_tumour.png"), m.astype(np.uint8) * 255)
        fig_compare(img, gt, res, df[df.stem == stem], out / "figures" / "compare" / f"{stem}.png", stem)

    summ = summarise(df)
    summ.to_csv(out / "summary.csv", index=False)
    md = summary_markdown(summ)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)

    # box plot of per-slice tumour Dice on test
    test = df[df.split == "test"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([test[test.strategy == s].tumour_dice.values for s in TUMOUR_STRATEGIES],
               tick_labels=list(TUMOUR_STRATEGIES))
    ax.axhline(0.75, ls="--", c="grey", lw=1)
    ax.set_ylabel("Tumour Dice (test slices)"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "figures" / "dice_boxplot.png", dpi=110); plt.close(fig)

    # worst test slices per strategy
    fdir = out / "failures"
    fdir.mkdir(exist_ok=True)
    rows = []
    for s in TUMOUR_STRATEGIES:
        # one slice per patient, so the three examples show three different patients
        # (many test slices tie at Dice 0); ties broken by tumour size, largest first
        worst = (test[test.strategy == s].sort_values(["tumour_dice", "tumour_mm2"], ascending=[True, False])
                 .drop_duplicates("case").head(3))
        for rank, w in enumerate(worst.itertuples(), 1):
            reason = failure_reason(w)
            rows.append({"strategy": s, "rank": rank, "stem": w.stem, "tumour_dice": w.tumour_dice,
                         "tumour_mm2": w.tumour_mm2, "precision": w.precision, "recall": w.recall,
                         "reason": reason})
            img, gt, res = kept[w.stem]
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(overlay(img, res[s], gt == LABEL_TUMOUR, thickness=2)); ax.axis("off")
            ax.set_title(f"{s} worst #{rank}: {w.stem}, Dice {w.tumour_dice:.2f}\n{reason}", fontsize=8)
            fig.tight_layout(); fig.savefig(fdir / f"{s}_worst{rank}_{w.stem}.png", dpi=100); plt.close(fig)
    fails = pd.DataFrame(rows)
    fails.to_csv(fdir / "failures.csv", index=False)
    print(fails[["strategy", "rank", "stem", "tumour_dice", "reason"]].to_string(index=False))


if __name__ == "__main__":
    main()
