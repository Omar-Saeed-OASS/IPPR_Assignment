"""
Phase 1 - Section 1: Image Enhancement & Intensity Normalisation (no Hounsfield Units)
=====================================================================================

The input is the raw slice image exported by reading.py as a 16-bit PNG (a plain linear rescale of the
scanner's pixel values, no HU window). Its grey levels cover everything from air to bone and metal, so the
soft tissue of the kidney and tumor occupies only a small part of the range. The slice is normalised to
8-bit with data-driven methods that use only the image's own histogram:

  1. Min-max normalisation (baseline)
         g(x,y) = round( (f(x,y) - f_min) / (f_max - f_min) * 255 )

  2. Percentile contrast stretching (clipping) on body tissue
         a) Body tissue mask B: Otsu's threshold, which maximises the between-class variance
                sigma_B^2(t) = w0(t) w1(t) (mu0(t) - mu1(t))^2,
            separates air from tissue. Pixels at the image minimum (padding outside the circular scan
            field) are excluded first; the largest connected component removes the scanner table.
         b) Clip points from the histogram of B:  a = P_low(f[B]),  b = P_high(f[B])
         c) Clip and normalise:
                f_c(x,y) = clip(f(x,y), a, b)
                g(x,y)   = round( (f_c(x,y) - a) / (b - a) * 255 )   -> uint8, 0..255
     P_low removes the dark tail (fat / gas edges), P_high the brightest few percent (bone, contrast-filled
     vessels, metal), so the 256 grey levels are spent on the soft tissue. The clip points adapt to every
     image, so slices with different scanners / contrast phases get a comparable result.

Input  : extracted_2d_slices_new/images_png/<case>_tumor_img.png   (16-bit, from reading.py)
Outputs (phase1_output/<split>/s1_normalization/)
    images/<case>_<variant>.png         minmax, pct1_99, pct2_98
    images/<case>_normalized.png        CHOSEN variant = input to Sections 2-4
    figures/<case>_normalization.png    raw slice, body mask, the three normalisations, body histogram
    summary.md                          clip points and 8-bit check for every slice
"""

import cv2
import matplotlib

matplotlib.use("Agg")  # figures are saved to files, no GUI window
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# Percentile pairs compared: variant name -> (P_low, P_high)
PERCENTILES = {"pct1_99": (1.0, 99.0), "pct2_98": (2.0, 98.0)}
CHOSEN = "pct2_98"      # passed to Sections 2-4 as "<case>_normalized.png"


# ---------------------------------------------------------------------------
# Normalisation functions (also imported by reading.py for the tumor-size pictures)
# ---------------------------------------------------------------------------
def otsu_threshold(values, bins=256):
    """Otsu's threshold on any numeric array: the t that maximises the between-class variance."""
    hist, edges = np.histogram(values, bins=bins)
    p = hist / hist.sum()
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)                       # class-0 probability up to t
    m = np.cumsum(p * centres)              # cumulative mean up to t
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w0 - m) ** 2 / (w0 * (1 - w0))
    return float(centres[np.nanargmax(between)])


def body_mask(img):
    """Body tissue pixels: Otsu threshold (padding at the image minimum excluded), largest component."""
    img = img.astype(np.float64)
    valid = img > img.min()
    t = otsu_threshold(img[valid])
    tissue = ((img > t) & valid).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(tissue, connectivity=8)
    if n <= 1:
        return valid
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def minmax_normalize(img):
    img = img.astype(np.float64)
    lo, hi = img.min(), img.max()
    return np.zeros(img.shape, np.uint8) if hi == lo else np.round((img - lo) / (hi - lo) * 255).astype(np.uint8)


def clip_points(img, p_low, p_high, body=None):
    body = body_mask(img) if body is None else body
    lo, hi = np.percentile(img[body], (p_low, p_high))
    return float(lo), float(hi)


def percentile_normalize(img, p_low=2.0, p_high=98.0, body=None):
    """Clip to the body-tissue percentiles [P_low, P_high] and map linearly to 8-bit [0, 255]."""
    lo, hi = clip_points(img, p_low, p_high, body)
    clipped = np.clip(img.astype(np.float64), lo, hi)
    return np.round((clipped - lo) / max(hi - lo, 1e-9) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def save_figure(path, case, raw, body, out, clips):
    fig = plt.figure(figsize=(20, 9.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.75], hspace=0.3)
    panels = [(raw, f"Raw slice image (16-bit, {raw.min()}-{raw.max()})", dict(vmin=raw.min(), vmax=raw.max())),
              (out["minmax"], "Min-max -> 8-bit (baseline)", dict(vmin=0, vmax=255)),
              (out["pct1_99"], "Percentile stretch P1-P99 -> 8-bit", dict(vmin=0, vmax=255)),
              (out["pct2_98"], "Percentile stretch P2-P98 -> 8-bit", dict(vmin=0, vmax=255))]
    for i, (img, title, kw) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img, cmap="gray", **kw)
        if i == 0:
            ax.contour(body, levels=[0.5], colors="#f2a600", linewidths=1)
            title += "\nbody tissue mask (Otsu) in yellow"
        ax.set_title(title + (" (chosen)" if i == 3 and CHOSEN == "pct2_98" else ""), fontsize=10)
        ax.axis("off")

    ax = fig.add_subplot(gs[1, :])
    vals = raw[body]
    ax.hist(vals, bins=256, range=(np.percentile(vals, 0.1), np.percentile(vals, 99.9)), color="#257de0")
    for name, ls in (("pct1_99", "--"), ("pct2_98", "-")):
        for x in clips[name]:
            ax.axvline(x, color="#f47230", ls=ls, lw=1.5)
    ax.set_title("Histogram of body-tissue pixels with clip points (dashed: P1/P99, solid: P2/P98)", fontsize=10)
    ax.set_xlabel("Raw image grey level (16-bit)")
    ax.set_ylabel("Number of pixels")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{case} - intensity normalisation without Hounsfield Units", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    from common import S1, save_image, setup_section   # imported here so reading.py can reuse the functions above

    sec = setup_section(S1, __doc__)
    checks = []
    for s in tqdm(sec.slices, desc="Section 1"):
        body = body_mask(s.raw)
        clips = {name: clip_points(s.raw, lo, hi, body) for name, (lo, hi) in PERCENTILES.items()}
        out = {"minmax": minmax_normalize(s.raw)}
        out.update({name: percentile_normalize(s.raw, lo, hi, body) for name, (lo, hi) in PERCENTILES.items()})
        for name, img in out.items():
            save_image(sec, s.case, name, img)
        save_image(sec, s.case, "normalized", out[CHOSEN])
        save_figure(sec.figures_dir / f"{s.case}_normalization.png", s.case, s.raw, body, out, clips)

        # Verify the saved file really is single-channel 8-bit
        saved = cv2.imread(str(sec.images_dir / f"{s.case}_normalized.png"), cv2.IMREAD_UNCHANGED)
        checks.append((s.case, s.raw.dtype, *clips[CHOSEN], saved.dtype, saved.ndim, saved.min(), saved.max()))

    all_ok = all(dt == np.uint8 and nd == 2 for *_, dt, nd, _, _ in checks)
    lo, hi = PERCENTILES[CHOSEN]
    md = ["# Section 1 - Intensity Normalisation (no Hounsfield Units)", "",
          f"- Split: {sec.split} (cases {sec.cases[0]}-{sec.cases[1]}, {len(checks)} slices)",
          "- Input: raw 16-bit slice image from reading.py",
          f"- Chosen: `{CHOSEN}` = clip to the P{lo:g}-P{hi:g} percentiles of the body-tissue pixels "
          "(Otsu mask), then linear mapping to [0, 255]",
          f"- All saved images single-channel uint8: **{'yes' if all_ok else 'NO'}**", "",
          f"| Case | Input dtype | Clip low (P{lo:g}) | Clip high (P{hi:g}) | Saved dtype | Channels | Grey min | Grey max |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {c} | {idt} | {a:.0f} | {b:.0f} | {dt} | {1 if nd == 2 else 'multi'} | {gmin} | {gmax} |"
           for c, idt, a, b, dt, nd, gmin, gmax in checks]
    (sec.out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"All saved images single-channel uint8: {all_ok}\nOutputs: {sec.out_dir}")


if __name__ == "__main__":
    main()
