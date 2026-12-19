"""
Phase 2 - Section 3: Mask Validation - Dice and IoU against the ground truth
============================================================================

  Dice Similarity Coefficient   DSC = 2|A ∩ B| / (|A| + |B|)
  Jaccard index / IoU           J   = |A ∩ B| / |A ∪ B|          (J = DSC / (2 - DSC))
  Precision = |A ∩ B| / |A|  (low -> leakage)     Recall = |A ∩ B| / |B|  (low -> parts of the tumor missed)
  Pixel accuracy inside the ROI = (TP + TN) / N_ROI
  A = predicted tumor mask, B = ground-truth tumor lesion (KiTS23 label 2, dominant lesion of the slice).
  Target: mean Dice >= 0.75 on the held-out cases.

Protocol (avoids tuning on the cases that are reported)
  1. Cases are split at random (seed 42) into 70 % tuning / 30 % held-out test (common.py).
  2. For each strategy, the parameter value with the highest mean Dice on the TUNING cases is selected.
  3. The selected settings are reported on the HELD-OUT cases. The strategy with the best tuning Dice is
     the Phase 2 output (final_masks/), used by Phase 3.
  4. Robustness: the ROI is perturbed at random (centre shifted by up to ±15 % of the box size, box scaled
     by 0.9-1.3) ROBUST_TRIALS times per held-out case, to measure how much a badly drawn ROI costs.
  5. Failure analysis: every held-out case below the target is classified from its precision / recall.

Outputs (phase2_output/<split>/s3_validation/)
    metrics.csv                         every case x strategy x parameter
    summary.md                          tables, selected settings, target check, robustness, failures
    dice_by_strategy.png                Dice distribution of the selected setting of each strategy
    figures/<case>_overlay.png          full slice: each strategy (red) vs ground truth (green)
    failures.png                        the worst held-out cases of the selected strategy
    final_masks/<case>_tumor_mask.png   Phase 2 output (selected strategy) -> Phase 3
"""

import csv

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from common import (DICE_TARGET, ROI_PAD, S2, S3, mask_metrics, overlay, read_mask, save_panels,
                    setup_section, simulate_roi)
from s2_segmentation import STRATEGIES, VARIANTS, segment, variant_name

ROBUST_TRIALS = 5
ROBUST_SHIFT, ROBUST_SCALE = 0.15, (0.9, 1.3)
COLOURS = {"A_multiotsu": "#257de0", "B_watershed": "#f47230"}
METRICS = ("dice", "iou", "precision", "recall", "accuracy_roi")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(sec):
    rows = []
    for c in tqdm(sec.data, desc="Section 3 metrics"):
        for strategy, value in VARIANTS:
            pred = read_mask(sec.split, S2, c.case, variant_name(strategy, value))
            m = mask_metrics(pred, c.gt, c.roi)
            m["dice_all_lesions"] = mask_metrics(pred, c.gt_all)["dice"]
            rows.append({"case": c.case, "subset": c.subset, "strategy": strategy, "value": value, **m})
    return rows


def select(rows):
    """Best parameter per strategy on the tuning cases, and the best strategy overall."""
    chosen = {}
    for strategy, cfg in STRATEGIES.items():
        tune_dice = {v: np.mean([r["dice"] for r in rows if r["strategy"] == strategy and r["value"] == v
                                 and r["subset"] == "tune"]) for v in cfg["values"]}
        chosen[strategy] = max(tune_dice, key=tune_dice.get)
    best = max(chosen, key=lambda s: np.mean([r["dice"] for r in rows if r["strategy"] == s
                                              and r["value"] == chosen[s] and r["subset"] == "tune"]))
    return chosen, best


def stats(rows, strategy, value, subset=None):
    sel = [r for r in rows if r["strategy"] == strategy and r["value"] == value
           and (subset is None or r["subset"] == subset)]
    out = {m: (np.mean([r[m] for r in sel]), np.std([r[m] for r in sel])) for m in METRICS + ("dice_all_lesions",)}
    d = np.array([r["dice"] for r in sel])
    out.update(n=len(sel), median=float(np.median(d)), pass_pct=100.0 * float(np.mean(d >= DICE_TARGET)))
    return out


def robustness(sec, chosen):
    """Mean Dice on the held-out cases when the ROI is shifted / scaled at random."""
    rng = np.random.default_rng(0)
    test = [c for c in sec.data if c.subset == "test"]
    perturb = [[(tuple(rng.uniform(-ROBUST_SHIFT, ROBUST_SHIFT, 2)), rng.uniform(*ROBUST_SCALE))
                for _ in range(ROBUST_TRIALS)] for _ in test]
    result = {}
    for strategy, value in chosen.items():
        dices = []
        for c, trials in zip(test, perturb):
            for shift, scale in trials:
                roi = simulate_roi(c.gt, ROI_PAD, shift, scale)
                dices.append(mask_metrics(segment(strategy, c.image, roi, value)[1], c.gt)["dice"])
        result[strategy] = (float(np.mean(dices)), float(np.std(dices)))
    return result


def failure_reason(r):
    if r["dice"] < 0.2:
        return "missed: seed region not in the tumor / tumor not separable from its surroundings"
    if r["recall"] < 0.7 and r["precision"] >= 0.8:
        return "under-segmentation: heterogeneous tumor, darker/brighter parts excluded"
    if r["precision"] < 0.7 and r["recall"] >= 0.8:
        return "leakage: adjacent kidney / tissue with the same grey level included"
    return "boundary mismatch: weak edge between tumor and kidney"


# ---------------------------------------------------------------------------
# Report outputs
# ---------------------------------------------------------------------------
def write_csv(path, rows):
    fields = ["case", "subset", "strategy", "value", *METRICS, "dice_all_lesions"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def fmt(ms):
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def write_summary(sec, rows, chosen, best, robust, failures):
    n_tune = sum(c.subset == "tune" for c in sec.data)
    best_test = stats(rows, best, chosen[best], "test")
    met = best_test["dice"][0] >= DICE_TARGET
    md = ["# Phase 2 - Section 3: Mask Validation (Dice / IoU)", "",
          f"- Split: {sec.split} (cases {sec.cases[0]}-{sec.cases[1]}): {len(sec.data)} tumor slices, "
          f"{n_tune} tuning / {len(sec.data) - n_tune} held-out test (random, seed 42)",
          f"- Input: Phase 1 output; ROI = dominant-lesion bounding box + {ROI_PAD:.0%} padding per side, "
          "seed = ROI centroid (semi-automatic protocol, see common.py)",
          "- Ground truth: dominant tumor lesion (label 2). `Dice (all lesions)` compares with every tumor "
          "pixel of the slice (lower when a slice has several separate lesions).",
          "- Pixel accuracy is measured inside the ROI; over the whole slice it is always > 99 % and says nothing.",
          "", "## Result", "",
          f"**Selected Phase 2 strategy: {STRATEGIES[best]['label']} "
          f"({STRATEGIES[best]['param']} = {chosen[best]:g})**", "",
          f"- Held-out test: mean Dice **{best_test['dice'][0]:.3f}** ± {best_test['dice'][1]:.3f}, "
          f"median {best_test['median']:.3f}, IoU {best_test['iou'][0]:.3f}, "
          f"{best_test['pass_pct']:.0f}% of cases ≥ {DICE_TARGET}",
          f"- Target mean Dice ≥ {DICE_TARGET}: **{'MET' if met else 'NOT MET'}**", "",
          "## Selected setting of each strategy (parameters chosen on the tuning cases)", "",
          "| Strategy | Setting | Tune Dice | Test Dice | Test IoU | Test precision | Test recall | "
          "Test accuracy (ROI) | Test ≥ 0.75 | Test Dice (all lesions) | Target |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, v in chosen.items():
        t, te = stats(rows, s, v, "tune"), stats(rows, s, v, "test")
        md.append(f"| {STRATEGIES[s]['label']} | {STRATEGIES[s]['param']}={v:g} | {t['dice'][0]:.3f} | "
                  f"{fmt(te['dice'])} | {te['iou'][0]:.3f} | {te['precision'][0]:.3f} | {te['recall'][0]:.3f} | "
                  f"{te['accuracy_roi'][0]:.3f} | {te['pass_pct']:.0f}% | {te['dice_all_lesions'][0]:.3f} | "
                  f"{'met' if te['dice'][0] >= DICE_TARGET else 'not met'} |")

    md += ["", "## Parameter study (all settings)", "",
           "| Strategy | Setting | Tune Dice | Test Dice | All-case Dice | All-case IoU | Precision | Recall |",
           "|---|---|---|---|---|---|---|---|"]
    for s, v in VARIANTS:
        t, te, a = stats(rows, s, v, "tune"), stats(rows, s, v, "test"), stats(rows, s, v)
        mark = " **(selected)**" if chosen[s] == v else ""
        md.append(f"| {STRATEGIES[s]['label']} | {STRATEGIES[s]['param']}={v:g}{mark} | {t['dice'][0]:.3f} | "
                  f"{te['dice'][0]:.3f} | {a['dice'][0]:.3f} | {a['iou'][0]:.3f} | {a['precision'][0]:.3f} | "
                  f"{a['recall'][0]:.3f} |")

    md += ["", "## Robustness to the ROI (held-out cases)", "",
           f"ROI centre shifted by up to ±{ROBUST_SHIFT:.0%} of the box size and box scaled by "
           f"{ROBUST_SCALE[0]}-{ROBUST_SCALE[1]}, {ROBUST_TRIALS} random trials per case.", "",
           "| Strategy | Test Dice (simulated ROI) | Test Dice (perturbed ROI) | Change |", "|---|---|---|---|"]
    for s, v in chosen.items():
        base = stats(rows, s, v, "test")["dice"][0]
        md.append(f"| {STRATEGIES[s]['label']} | {base:.3f} | {fmt(robust[s])} | {robust[s][0] - base:+.3f} |")

    md += ["", f"## Failure analysis - held-out cases below Dice {DICE_TARGET} ({STRATEGIES[best]['label']})", ""]
    if failures:
        md += ["| Case | Dice | Precision | Recall | Likely cause |", "|---|---|---|---|---|"]
        md += [f"| {r['case']} | {r['dice']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {failure_reason(r)} |"
               for r in failures]
    else:
        md.append("None.")

    md += ["", "## Justification for strategies below the target", ""]
    below = [s for s, v in chosen.items() if stats(rows, s, v, "test")["dice"][0] < DICE_TARGET]
    if not below:
        md.append(f"All strategies reach the target mean Dice ≥ {DICE_TARGET} on the held-out cases.")
    for s in below:
        te = stats(rows, s, chosen[s], "test")
        p, r = te["precision"][0], te["recall"][0]
        if s == "A_multiotsu":
            why = ("Multi-Otsu uses only the global grey-level histogram of the ROI: there is no spatial or edge "
                   "information, so tumor and the enhancing kidney cortex / adjacent tissue that fall into the same "
                   "intensity class are merged (leakage), while necrotic or cystic parts of the tumor fall into a "
                   "different class (under-segmentation).")
        else:
            why = "The intensity tolerance T cannot separate tumor and kidney when their grey levels overlap."
        md.append(f"- **{STRATEGIES[s]['label']}** - test Dice {te['dice'][0]:.3f} (precision {p:.2f}, recall "
                  f"{r:.2f}). {why} The marker-controlled watershed reaches the target because it places the "
                  "boundary on the strongest gradient ridge between the tumor and background markers instead of "
                  "relying on intensity alone.")
    if not met:
        md.append("- The selected strategy does not reach the target: the remaining errors come from the cases in "
                  "the failure table - tumors whose grey level overlaps the neighbouring kidney (no visible edge) "
                  "or that are strongly heterogeneous. Classical intensity / edge based methods cannot separate "
                  "structures that have no contrast between them.")
    (sec.out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return md


def save_dice_plot(path, rows, chosen):
    """Dice per held-out case for the selected setting of each strategy (strip + box), target line."""
    fig, ax = plt.subplots(figsize=(9, 6))
    rng = np.random.default_rng(1)
    for i, (s, v) in enumerate(chosen.items()):
        d = [r["dice"] for r in rows if r["strategy"] == s and r["value"] == v and r["subset"] == "test"]
        ax.boxplot([d], positions=[i], widths=0.45, showfliers=False, medianprops=dict(color="#222"),
                   boxprops=dict(color="#666"), whiskerprops=dict(color="#666"), capprops=dict(color="#666"))
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=26, color=COLOURS[s], edgecolor="white",
                   linewidth=1, zorder=3)
        ax.text(i + 0.3, np.mean(d), f"mean {np.mean(d):.2f}", va="center", fontsize=9, color="#222")
    ax.axhline(DICE_TARGET, color="#888", ls="--", lw=1)
    ax.text(-0.45, DICE_TARGET + 0.01, f"target {DICE_TARGET}", fontsize=9, color="#555")
    ax.set_xticks(range(len(chosen)))
    ax.set_xticklabels([f"{STRATEGIES[s]['label']}\n{STRATEGIES[s]['param']}={v:g}" for s, v in chosen.items()])
    ax.set_ylabel("Dice (held-out cases)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Tumor segmentation: Dice per held-out case, selected setting of each strategy", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    sec = setup_section(S3, __doc__)
    rows = compute_metrics(sec)
    chosen, best = select(rows)
    print("Selected settings (tuning cases):", {s: v for s, v in chosen.items()}, "-> best:", best)
    robust = robustness(sec, chosen)

    by_case = {c.case: c for c in sec.data}
    failures = sorted((r for r in rows if r["strategy"] == best and r["value"] == chosen[best]
                       and r["subset"] == "test" and r["dice"] < DICE_TARGET), key=lambda r: r["dice"])
    write_csv(sec.out_dir / "metrics.csv", rows)
    md = write_summary(sec, rows, chosen, best, robust, failures)
    print("\n".join(md[:24]))
    save_dice_plot(sec.out_dir / "dice_by_strategy.png", rows, chosen)

    # Failure gallery (worst held-out cases of the selected strategy)
    worst = failures[:8]
    if worst:
        panels = []
        for r in worst:
            c = by_case[r["case"]]
            pred = read_mask(sec.split, S2, c.case, variant_name(best, chosen[best]))
            y0, y1, x0, x1 = c.roi
            crop = (slice(max(0, y0 - 30), y1 + 30), slice(max(0, x0 - 30), x1 + 30))
            panels.append((overlay(c.image, pred, c.gt)[crop],
                           f"{c.case}  Dice {r['dice']:.2f}\nP {r['precision']:.2f} R {r['recall']:.2f}"))
        save_panels(sec.out_dir / "failures.png", f"Held-out failures (Dice < {DICE_TARGET}) - {STRATEGIES[best]['label']} "
                    "(red = predicted, green = ground truth)", panels, ncols=min(4, len(panels)))

    final_dir = sec.out_dir / "final_masks"
    final_dir.mkdir(exist_ok=True)
    for c in tqdm(sec.data, desc="Section 3 figures"):
        panels = []
        for s, v in chosen.items():
            pred = read_mask(sec.split, S2, c.case, variant_name(s, v))
            d = mask_metrics(pred, c.gt)["dice"]
            panels.append((overlay(c.image, pred, c.gt), f"{STRATEGIES[s]['label']}  Dice {d:.3f}"))
            if s == best:
                cv2.imwrite(str(final_dir / f"{c.case}_tumor_mask.png"), pred.astype(np.uint8) * 255)
        save_panels(sec.figures_dir / f"{c.case}_overlay.png",
                    f"{c.case} ({c.subset}) - red = predicted, green = ground truth", panels)
    print(f"\nOutputs: {sec.out_dir}")


if __name__ == "__main__":
    main()
