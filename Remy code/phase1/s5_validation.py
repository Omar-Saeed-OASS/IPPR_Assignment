"""
Phase 1 - Section 5: Validation - PSNR and CNR
==============================================

Assignment: "Quantify enhancement using Peak Signal-to-Noise Ratio (PSNR) and Contrast-to-Noise Ratio
(CNR) between soft tissue and surrounding background."
Every output of Sections 2-4 is compared with the normalised input slice f (Section 1).

  Peak Signal-to-Noise Ratio (fidelity: how much the method changed / distorted the slice)
      MSE  = 1/(MN) * sum_x sum_y (f(x,y) - g(x,y))^2        f = normalized input, g = enhanced output
      PSNR = 10 log10(255^2 / MSE)  [dB]
      There is no noise-free CT available, so the normalized slice is the reference: higher PSNR = the
      output stays closer to the original anatomy. Below ~30 dB the change is clearly visible.

  Contrast-to-Noise Ratio between soft tissue and surrounding background (enhancement)
      CNR = |mu_tissue - mu_background| / sigma_background
      tissue     = tumor pixels (ground-truth label 2)
      background = unlabelled soft tissue in a ring 3-15 px around the tumor
      Higher = the tumor stands out more clearly from its surroundings relative to the noise.
      Delta CNR = CNR(g) - CNR(f): positive = the method improved the tumor contrast.

  Selection rule for the Phase 1 output passed to Phase 2
      Among the enhancement methods (Sections 2-4, GHPF excluded because it is an edge map, not an
      enhanced slice), take the method with the highest median CNR whose mean PSNR >= PSNR_MIN dB, i.e.
      the largest contrast gain that does not visibly distort the anatomy.

Outputs (phase1_output/<split>/s5_validation/)
    metrics.csv                         PSNR, CNR and Delta CNR per case and method
    summary.md                          per-method table, best method per section, selected output
    psnr_vs_cnr.png                     fidelity vs contrast trade-off, one point per method
    cnr_regions/<case>_cnr_regions.png  where CNR is measured (tumor and background ring) on the slice
    figures/<case>_validation.png       input and the best method of each section, with PSNR / CNR
    final_enhanced/<case>_enhanced.png  FINAL output passed to Phase 2
"""

import csv
import shutil

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from common import (OUTPUT_ROOT, RING_INNER, RING_OUTER, S1, S2, S3, S4, S5, cnr, psnr, read_image,
                    setup_section, tumor_and_background)
from s1_normalization import CHOSEN as S1_CHOSEN
from s2_spatial_filtering import VARIANTS as S2_VARIANTS
from s3_contrast_enhancement import VARIANTS as S3_VARIANTS
from s4_frequency_domain import VARIANTS as S4_VARIANTS

PSNR_MIN = 30.0      # dB, fidelity threshold of the selection rule

G_INPUT = "Section 1 - Normalisation"
G_SPATIAL = "Section 2 - Spatial filtering"
G_CONTRAST = "Section 3 - Contrast enhancement"
G_ILPF = "Section 4A - Ideal low-pass"
G_GHPF = "Section 4B - Gaussian high-pass"
GROUPS = [G_SPATIAL, G_CONTRAST, G_ILPF, G_GHPF]
NOT_SELECTABLE = {G_INPUT, G_GHPF}

# Categorical colours, fixed order (validated: CVD-safe on white; points are also direct-labelled)
COLOURS = {G_SPATIAL: "#257de0", G_CONTRAST: "#f47230", G_ILPF: "#00b894", G_GHPF: "#f2a600"}

# Section 1: the chosen normalisation is the reference; the other two are listed to compare their CNR
METHODS = ([(G_INPUT, S1, "normalized"), (G_INPUT, S1, "minmax"), (G_INPUT, S1, "pct1_99")]
           + [(G_SPATIAL, S2, name) for fam in S2_VARIANTS.values() for name, _, _ in fam]
           + [(G_CONTRAST, S3, name) for name, _ in S3_VARIANTS]
           + [(G_ILPF if name.startswith("ilpf") else G_GHPF, S4, name) for name, _ in S4_VARIANTS])
SECTION_OF = {name: section for _, section, name in METHODS}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(sec):
    rows = []
    for s in tqdm(sec.slices, desc="Section 5 metrics"):
        normalized = read_image(sec.split, S1, s.case, "normalized")
        tissue, background = tumor_and_background(s.mask)
        cnr_in = cnr(normalized, tissue, background)
        for group, section, name in METHODS:
            img = read_image(sec.split, section, s.case, name)
            c = cnr(img, tissue, background)
            rows.append({"case": s.case, "section": group, "method": name, "psnr_db": psnr(normalized, img),
                         "cnr": c, "delta_cnr": c - cnr_in})
    return rows


def summarise(rows):
    """Per-method statistics over all slices."""
    stats = {}
    for group, _, name in METHODS:
        sel = [r for r in rows if r["method"] == name]
        p = np.array([r["psnr_db"] for r in sel], float)
        c = np.array([r["cnr"] for r in sel], float)
        d = np.array([r["delta_cnr"] for r in sel], float)
        p = p[np.isfinite(p)]
        stats[name] = {"group": group, "psnr_mean": p.mean() if p.size else np.inf,
                       "psnr_std": p.std() if p.size else 0.0,
                       "cnr_mean": np.nanmean(c), "cnr_std": np.nanstd(c), "cnr_median": np.nanmedian(c),
                       "dcnr_median": np.nanmedian(d), "improved_pct": 100.0 * np.mean(d[np.isfinite(d)] > 0)}
    return stats


def select_final(stats):
    candidates = [(n, s) for n, s in stats.items() if s["group"] not in NOT_SELECTABLE and s["psnr_mean"] >= PSNR_MIN]
    if not candidates:   # fall back to the highest-fidelity method
        candidates = [max(((n, s) for n, s in stats.items() if s["group"] not in NOT_SELECTABLE),
                          key=lambda x: x[1]["psnr_mean"])]
    return max(candidates, key=lambda x: x[1]["cnr_median"])[0]


def best_per_section(stats):
    """Best method of each section = highest median CNR (no fidelity threshold, to show each family's best)."""
    return {g: max((n for n, s in stats.items() if s["group"] == g), key=lambda n: stats[n]["cnr_median"])
            for g in GROUPS}


# ---------------------------------------------------------------------------
# Report outputs
# ---------------------------------------------------------------------------
def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["case", "section", "method", "psnr_db", "cnr", "delta_cnr"])
        writer.writeheader()
        writer.writerows({**r, "psnr_db": round(r["psnr_db"], 3), "cnr": round(r["cnr"], 4),
                          "delta_cnr": round(r["delta_cnr"], 4)} for r in rows)


def write_summary(sec, stats, best, final):
    inp = stats["normalized"]
    md = ["# Section 5 - Validation: PSNR and CNR", "",
          f"- Split: {sec.split} (cases {sec.cases[0]}-{sec.cases[1]}, {len(sec.slices)} slices)",
          "- PSNR = 10 log10(255² / MSE), reference = normalised input slice (Section 1). Higher = less distortion.",
          f"- CNR = |μ_tissue − μ_background| / σ_background; tissue = tumor (label 2), background = unlabelled "
          f"tissue in a ring {RING_INNER}-{RING_OUTER} px around the tumor. Higher = tumor more visible.",
          "- ΔCNR = CNR(output) − CNR(input); 'Improved' = % of slices with ΔCNR > 0.",
          f"- Input CNR: mean {inp['cnr_mean']:.2f} ± {inp['cnr_std']:.2f}, median {inp['cnr_median']:.2f}",
          "- CNR varies a lot between patients (heterogeneous tumors, different contrast phases), so the "
          "median is used for ranking.",
          f"- Section 1 rows: `normalized` = the chosen normalisation (`{S1_CHOSEN}`), the reference for every "
          "other row; `minmax` / `pct1_99` are the alternatives (ΔCNR relative to the chosen one).", "",
          "## Selected Phase 1 output (input to Phase 2)", "",
          f"Rule: highest median CNR among enhancement methods with mean PSNR ≥ {PSNR_MIN:g} dB "
          "(largest contrast gain without visibly distorting the anatomy; GHPF excluded - it is an edge map).", "",
          f"**Selected: `{final}`** ({stats[final]['group']}) - PSNR {stats[final]['psnr_mean']:.2f} dB, "
          f"median CNR {stats[final]['cnr_median']:.2f} (input {inp['cnr_median']:.2f}), "
          f"median ΔCNR {stats[final]['dcnr_median']:+.2f}, improved in {stats[final]['improved_pct']:.0f}% of slices.",
          "", "## Best method per section (highest median CNR)", "",
          "| Section | Method | PSNR (dB) | Median CNR | Median ΔCNR | Improved |", "|---|---|---|---|---|---|"]
    for g in GROUPS:
        s = stats[best[g]]
        md.append(f"| {g} | `{best[g]}` | {s['psnr_mean']:.2f} | {s['cnr_median']:.2f} | "
                  f"{s['dcnr_median']:+.2f} | {s['improved_pct']:.0f}% |")

    md += ["", "## All methods", ""]
    for g in [G_INPUT] + GROUPS:
        md += [f"### {g}", "", "| Method | PSNR (dB) | CNR mean ± std | CNR median | Median ΔCNR | Improved |",
               "|---|---|---|---|---|---|"]
        for name, s in stats.items():
            if s["group"] != g:
                continue
            p = "reference" if not np.isfinite(s["psnr_mean"]) else f"{s['psnr_mean']:.2f} ± {s['psnr_std']:.2f}"
            dc, imp = ("-", "-") if name == "normalized" else (f"{s['dcnr_median']:+.2f}", f"{s['improved_pct']:.0f}%")
            mark = " **(selected)**" if name == final else ""
            md.append(f"| `{name}`{mark} | {p} | {s['cnr_mean']:.2f} ± {s['cnr_std']:.2f} | "
                      f"{s['cnr_median']:.2f} | {dc} | {imp} |")
        md.append("")
    md += ["Notes",
           "- Smoothing (Section 2, Section 4A) lowers σ_background, so CNR rises while PSNR falls as the filter "
           "gets stronger - PSNR and CNR must be read together.",
           "- HE / CLAHE stretch the grey levels of the whole slice, so they change the image strongly (low PSNR) "
           "and amplify background noise as much as tumor contrast.",
           "- `ghpf_*` outputs are zero-mean edge maps rescaled to 0-255: the smooth tumor interior and the "
           "surrounding tissue both map to mid-grey, so their CNR is low and PSNR is not meaningful. The GHPF is "
           "used to show boundaries, not as the enhanced slice."]
    (sec.out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return md


def save_tradeoff(path, stats, best, final):
    """Mean PSNR (x) vs median CNR (y), one point per method, coloured by section."""
    fig, ax = plt.subplots(figsize=(11, 7))
    inp = stats["normalized"]["cnr_median"]
    ax.axhline(inp, color="#888", lw=1, ls="--", zorder=1)
    ax.axvline(PSNR_MIN, color="#888", lw=1, ls=":", zorder=1)
    for g in GROUPS:
        pts = [(s["psnr_mean"], s["cnr_median"], n) for n, s in stats.items() if s["group"] == g]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=70, color=COLOURS[g], label=g,
                   edgecolor="white", linewidth=2, zorder=3)
    for n in set(best.values()) | {final}:
        s = stats[n]
        ax.annotate(n + ("  (selected)" if n == final else ""), (s["psnr_mean"], s["cnr_median"]),
                    xytext=(8, 6), textcoords="offset points", fontsize=9, color="#222",
                    fontweight="bold" if n == final else "normal")
    ax.text(0.01, inp, f" input CNR {inp:.2f}", transform=ax.get_yaxis_transform(), va="bottom",
            fontsize=9, color="#555")
    ax.text(PSNR_MIN, 0.99, f" PSNR {PSNR_MIN:g} dB", transform=ax.get_xaxis_transform(), va="top",
            fontsize=9, color="#555")
    ax.set_xlabel("Mean PSNR vs normalised input (dB)  →  less distortion")
    ax.set_ylabel("Median CNR, tumor vs surrounding background  →  more visible tumor")
    ax.set_title("Phase 1 validation: fidelity (PSNR) vs tumor contrast (CNR), one point per method", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_cnr_regions(path, case, normalized, tissue, background):
    """Show where the CNR is measured: tumor (red) and background ring (cyan) on the full slice."""
    rgb = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)
    over = rgb.copy()
    over[tissue] = (0, 0, 255)
    over[background] = (255, 255, 0)
    out = cv2.addWeighted(rgb, 0.55, over, 0.45, 0)
    cv2.putText(out, f"{case}: tumor (red) vs background ring (cyan)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), out)


def save_case_figure(path, sec, case, rows, best, final):
    """Input and the best method of each section, captioned with that case's PSNR / CNR."""
    by_method = {r["method"]: r for r in rows if r["case"] == case}
    panels = [("normalized", "Normalised input")] + [(best[g], g.split(" - ")[1]) for g in GROUPS]
    if final not in best.values():
        panels.append((final, "Selected output"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 4.6))
    for ax, (name, label) in zip(axes, panels):
        r = by_method[name]
        ax.imshow(read_image(sec.split, SECTION_OF[name], case, name), cmap="gray", vmin=0, vmax=255)
        p = "reference" if not np.isfinite(r["psnr_db"]) else f"{r['psnr_db']:.1f} dB"
        ax.set_title(f"{label}\n{name}{'  (selected)' if name == final else ''}\nPSNR {p} | CNR {r['cnr']:.2f}",
                     fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{case} - validation: input vs best method of each section", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    sec = setup_section(S5, __doc__)
    rows = compute_metrics(sec)
    stats = summarise(rows)
    best = best_per_section(stats)
    final = select_final(stats)

    write_csv(sec.out_dir / "metrics.csv", rows)
    print("\n".join(write_summary(sec, stats, best, final)[:24]))
    save_tradeoff(sec.out_dir / "psnr_vs_cnr.png", stats, best, final)

    regions_dir, final_dir = sec.out_dir / "cnr_regions", sec.out_dir / "final_enhanced"
    regions_dir.mkdir(exist_ok=True)
    final_dir.mkdir(exist_ok=True)
    for s in tqdm(sec.slices, desc="Section 5 figures"):
        normalized = read_image(sec.split, S1, s.case, "normalized")
        save_cnr_regions(regions_dir / f"{s.case}_cnr_regions.png", s.case, normalized, *tumor_and_background(s.mask))
        save_case_figure(sec.figures_dir / f"{s.case}_validation.png", sec, s.case, rows, best, final)
        shutil.copy(OUTPUT_ROOT / sec.split / SECTION_OF[final] / "images" / f"{s.case}_{final}.png",
                    final_dir / f"{s.case}_enhanced.png")
    print(f"\nSelected Phase 1 output: {final}\nOutputs: {sec.out_dir}")


if __name__ == "__main__":
    main()
