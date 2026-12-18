"""
Slice extraction + tumor size measurement (KiTS23, cases 400-449)
=================================================================

For every case:
  1. Load the CT volume and the ground-truth segmentation (labels: 0 bg, 1 kidney, 2 tumor, 3 cyst).
  2. Pick the BEST TUMOR slice = the axial slice with the largest tumor (label 2) area, and the best
     kidney slice = largest kidney (label 1) area. Save each as a 16-bit PNG image and its label mask.
     No Hounsfield-Unit window is used: the slice is only rescaled linearly (min-max) to the 16-bit range
     0-65535, which keeps every grey level of the scan; Phase 1 Section 1 does the 8-bit normalisation.
  3. Measure the tumor on the best tumor slice, in millimetres, using the voxel spacing in the NIfTI header:
       - Long-axis diameter (maximum Feret diameter / RECIST longest diameter):
             D_long = max_{p,q in hull} || (p - q) * spacing ||
       - Short-axis diameter: the longest chord inside the tumor perpendicular to the long axis
       - In-slice tumor area (mm^2) = pixel count * dx * dy
       - 3D tumor volume (cm^3) = voxel count of label 2 * dx * dy * dz / 1000
     Measured on the largest connected tumor component of that slice (the dominant lesion).
  4. Draw the measurement on the slice (tumor contour + long/short axis + size label).
  5. Rank the training cases (400-439) by long-axis diameter, largest first.
     Cases 440-449 are only extracted: they are the Phase 3 test split.

Outputs (extracted_2d_slices_new/)
    images_png/<case>_{kidney,tumor}_img.png      16-bit raw slice image (min-max rescaled, no HU window)
    masks_png/<case>_{kidney,tumor}_mask.png      label mask (0-3)
    tumor_size_png/<case>_tumor_size.png          annotated slice: full view + zoom with diameters
    tumor_sizes.csv                               all measurements, ranked by diameter (descending)
    tumor_ranking.md                              same ranking as a readable table
    tumor_ranking_montage.png                     every case's zoomed tumor, in rank order
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from tqdm import tqdm

# Configuration
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "extracted_2d_slices_new"

# The tumor-size pictures use the same intensity normalisation as Phase 1 Section 1 (percentile stretch)
sys.path.insert(0, str(ROOT / "phase1"))
from s1_normalization import percentile_normalize  # noqa: E402

# Only process this range of cases (inclusive). KiTS23 has no cases 300-399.
# 400-439 = training cases (Phases 1-3), 440-449 = Phase 3 test split.
CASE_START = 400
CASE_END = 449
TRAIN_END = 439

KIDNEY_LABEL, TUMOR_LABEL = 1, 2

WORKERS = 2          # cases processed in parallel (each needs ~0.5 GB RAM)
ZOOM_PAD = 25        # pixels around the tumor in the zoomed view
VIEW = 512           # side length of each panel in the annotated image

# Annotation colours (BGR)
C_CONTOUR, C_LONG, C_SHORT, C_TEXT = (0, 255, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def to_uint16(ct_slice):
    """Linear min-max rescale of the scanner values to a 16-bit image (no HU window, no clipping)."""
    s = ct_slice.astype(np.float64)
    lo, hi = s.min(), s.max()
    return np.zeros(s.shape, np.uint16) if hi == lo else np.round((s - lo) / (hi - lo) * 65535).astype(np.uint16)


def save_slice(ct_slice, mask_slice, case_id, target_name):
    """Save the 16-bit slice image and the label mask for one slice; returns the 16-bit image."""
    base = f"{case_id}_{target_name}"
    img16 = to_uint16(ct_slice)
    cv2.imwrite(str(OUTPUT_DIR / "images_png" / f"{base}_img.png"), img16)
    cv2.imwrite(str(OUTPUT_DIR / "masks_png" / f"{base}_mask.png"), mask_slice.astype(np.uint8))
    return img16


# ---------------------------------------------------------------------------
# Tumor measurement
# ---------------------------------------------------------------------------
def largest_component(binary):
    """Largest 8-connected component of a binary mask, and the number of components."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if n <= 1:
        return binary.astype(bool), 0
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == biggest, n - 1


def long_axis(component, dy, dx):
    """Maximum Feret diameter. The two farthest points always lie on the convex hull, so only
    hull points are compared. Returns (length_mm, p1, p2) with points as (x, y) pixel coords."""
    contours, _ = cv2.findContours(component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(np.vstack(contours)).reshape(-1, 2).astype(np.float64)   # (x, y)
    if len(hull) == 1:
        return min(dx, dy), hull[0], hull[0]
    mm = hull * np.array([dx, dy])
    dist = np.linalg.norm(mm[:, None, :] - mm[None, :, :], axis=-1)
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    return float(dist[i, j]), hull[i], hull[j]


def short_axis(component, p1, p2, dy, dx, step=0.25):
    """Longest chord lying inside the tumor and perpendicular to the long axis (RECIST short axis).
    Chords are sampled every `step` pixels along the long axis. Returns (length_mm, q1, q2)."""
    h, w = component.shape
    d = p2 - p1
    length = np.linalg.norm(d)
    if length == 0:
        return 0.0, p1, p1
    u = d / length                        # unit vector along the long axis
    n = np.array([-u[1], u[0]])           # unit normal
    ts = np.arange(0, length + step, step)
    ss = np.arange(-length, length + step, step)
    # Sample points: centre on the long axis + s along the normal
    pts = p1[None, None, :] + ts[:, None, None] * u + ss[None, :, None] * n      # (T, S, 2) as (x, y)
    xi, yi = np.round(pts[..., 0]).astype(int), np.round(pts[..., 1]).astype(int)
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    inside = np.zeros(valid.shape, bool)
    inside[valid] = component[yi[valid], xi[valid]]

    best_len, best = 0.0, (p1, p1)
    for t in range(len(ts)):
        row = inside[t]
        if not row.any():
            continue
        # Contiguous runs of samples inside the tumor
        edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0] - 1
        k = int(np.argmax(ends - starts))
        a, b = pts[t, starts[k]], pts[t, ends[k]]
        mm_len = float(np.linalg.norm((b - a) * np.array([dx, dy])))
        if mm_len > best_len:
            best_len, best = mm_len, (a, b)
    return best_len, best[0], best[1]


def measure_tumor(mask_slice, dy, dx):
    tumor = mask_slice == TUMOR_LABEL
    comp, n_comp = largest_component(tumor)
    d_long, p1, p2 = long_axis(comp, dy, dx)
    d_short, q1, q2 = short_axis(comp, p1, p2, dy, dx)
    return {
        "long_axis_mm": d_long, "short_axis_mm": d_short,
        "area_mm2": float(tumor.sum() * dy * dx),
        "lesion_area_mm2": float(comp.sum() * dy * dx),
        "tumor_components": n_comp,
        "p1": p1, "p2": p2, "q1": q1, "q2": q2, "component": comp,
    }


# ---------------------------------------------------------------------------
# Annotated figure
# ---------------------------------------------------------------------------
def _pt(p, scale=1.0, offset=(0, 0)):
    return (int(round((p[0] - offset[0]) * scale)), int(round((p[1] - offset[1]) * scale)))


def _label(img, text, org, scale=0.6, thickness=1):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, C_TEXT, thickness, cv2.LINE_AA)


def draw_annotation(img8, mask_slice, m):
    """Left: full slice with the tumor outlined. Right: zoom on the tumor with both diameters."""
    tumor = (mask_slice == TUMOR_LABEL).astype(np.uint8)
    contours, _ = cv2.findContours(tumor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    full = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)
    full = cv2.resize(full, (VIEW, VIEW), interpolation=cv2.INTER_LINEAR)
    sc = VIEW / img8.shape[1]
    cv2.drawContours(full, [np.round(c * sc).astype(np.int32) for c in contours], -1, C_CONTOUR, 1, cv2.LINE_AA)
    cv2.line(full, _pt(m["p1"], sc), _pt(m["p2"], sc), C_LONG, 1, cv2.LINE_AA)

    # Square zoom window around the measured lesion
    ys, xs = np.where(m["component"])
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + ZOOM_PAD
    h, w = img8.shape
    y0, x0 = int(max(0, min(cy - half, h - 2 * half))), int(max(0, min(cx - half, w - 2 * half)))
    side = int(min(2 * half, h - y0, w - x0))
    zs = VIEW / side
    zoom = cv2.resize(cv2.cvtColor(img8[y0:y0 + side, x0:x0 + side], cv2.COLOR_GRAY2BGR),
                      (VIEW, VIEW), interpolation=cv2.INTER_CUBIC)
    off = (x0 - 0.5 + 0.5 / zs, y0 - 0.5 + 0.5 / zs)   # pixel-centre alignment after resize
    cv2.drawContours(zoom, [np.round((c - [x0, y0] + 0.5) * zs - 0.5).astype(np.int32) for c in contours],
                     -1, C_CONTOUR, 2, cv2.LINE_AA)
    cv2.line(zoom, _pt(m["p1"], zs, off), _pt(m["p2"], zs, off), C_LONG, 2, cv2.LINE_AA)
    cv2.line(zoom, _pt(m["q1"], zs, off), _pt(m["q2"], zs, off), C_SHORT, 2, cv2.LINE_AA)
    for p, c in ((m["p1"], C_LONG), (m["p2"], C_LONG), (m["q1"], C_SHORT), (m["q2"], C_SHORT)):
        cv2.circle(zoom, _pt(p, zs, off), 4, c, -1, cv2.LINE_AA)
    return full, zoom


def save_annotation(case_id, z, img8, mask_slice, m, spacing):
    full, zoom = draw_annotation(img8, mask_slice, m)
    zoom[:70] = (zoom[:70] * 0.45).astype(np.uint8)            # darken strips behind the text
    zoom[-34:] = (zoom[-34:] * 0.45).astype(np.uint8)
    _label(full, f"{case_id}  slice z={z}", (10, 25))
    _label(full, f"pixel {spacing[1]:.3f} mm, slice {spacing[0]:.2f} mm", (10, VIEW - 12), 0.5)
    _label(zoom, f"Long axis : {m['long_axis_mm']:.1f} mm", (10, 28), 0.7, 2)
    _label(zoom, f"Short axis: {m['short_axis_mm']:.1f} mm", (10, 58), 0.7, 2)
    _label(zoom, f"Area {m['area_mm2']:.0f} mm2 | Vol {m['volume_cm3']:.1f} cm3", (10, VIEW - 14), 0.6)
    # Colour legend
    cv2.line(zoom, (VIEW - 150, 22), (VIEW - 120, 22), C_LONG, 3)
    _label(zoom, "long", (VIEW - 112, 28), 0.55)
    cv2.line(zoom, (VIEW - 150, 48), (VIEW - 120, 48), C_SHORT, 3)
    _label(zoom, "short", (VIEW - 112, 54), 0.55)
    out = np.hstack([full, np.full((VIEW, 6, 3), 40, np.uint8), zoom])
    cv2.imwrite(str(OUTPUT_DIR / "tumor_size_png" / f"{case_id}_tumor_size.png"), out)


# ---------------------------------------------------------------------------
# Per-case processing (runs in a worker process)
# ---------------------------------------------------------------------------
def process_case(case_dir):
    case_id = case_dir.name
    ct_img = nib.load(case_dir / "imaging.nii.gz")
    seg_img = nib.load(case_dir / "segmentation.nii.gz")
    spacing = tuple(float(s) for s in seg_img.header.get_zooms())    # (dz, dy, dx) in mm
    mask = np.asarray(seg_img.dataobj).astype(np.uint8)                # (z, y, x)

    kidney_counts = np.sum(mask == KIDNEY_LABEL, axis=(1, 2))
    tumor_counts = np.sum(mask == TUMOR_LABEL, axis=(1, 2))

    # KiTS23 CT volumes are stored as float64 (up to ~2 GB each), so only the two needed slices are
    # read from disk instead of loading the whole volume.
    if kidney_counts.max() > 0:
        zk = int(np.argmax(kidney_counts))
        save_slice(np.asarray(ct_img.dataobj[zk]), mask[zk], case_id, "kidney")

    if tumor_counts.max() == 0:
        return {"case": case_id, "has_tumor": False}

    z = int(np.argmax(tumor_counts))                 # best tumor slice = largest tumor area
    ct_slice, mask_slice = np.asarray(ct_img.dataobj[z]).astype(np.float32), mask[z]
    img16 = save_slice(ct_slice, mask_slice, case_id, "tumor")

    dz, dy, dx = spacing
    m = measure_tumor(mask_slice, dy, dx)
    m["volume_cm3"] = float(tumor_counts.sum() * dz * dy * dx / 1000.0)
    save_annotation(case_id, z, percentile_normalize(img16), mask_slice, m, spacing)

    return {"case": case_id, "has_tumor": True, "slice_z": z, "num_slices": mask.shape[0],
            "long_axis_mm": round(m["long_axis_mm"], 1), "short_axis_mm": round(m["short_axis_mm"], 1),
            "area_mm2": round(m["area_mm2"], 1), "lesion_area_mm2": round(m["lesion_area_mm2"], 1),
            "tumor_components": m["tumor_components"], "volume_cm3": round(m["volume_cm3"], 2),
            "pixel_spacing_mm": round(dy, 4), "slice_thickness_mm": round(dz, 2)}


# ---------------------------------------------------------------------------
# Ranking outputs
# ---------------------------------------------------------------------------
def size_category(d):
    """Size bands commonly used for renal masses (T1a <= 40 mm, T1b 40-70 mm, T2 > 70 mm)."""
    return "<= 40 mm (T1a)" if d <= 40 else "40-70 mm (T1b)" if d <= 70 else "> 70 mm (T2+)"


def write_ranking(results):
    ranked = sorted((r for r in results if r["has_tumor"]), key=lambda r: -r["long_axis_mm"])
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
        r["size_band"] = size_category(r["long_axis_mm"])

    fields = ["rank", "case", "long_axis_mm", "short_axis_mm", "size_band", "area_mm2", "lesion_area_mm2",
              "tumor_components", "volume_cm3", "slice_z", "num_slices", "pixel_spacing_mm", "slice_thickness_mm"]
    with open(OUTPUT_DIR / "tumor_sizes.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(ranked)

    no_tumor = [r["case"] for r in results if not r["has_tumor"]]
    d = np.array([r["long_axis_mm"] for r in ranked])
    md = ["# Kidney tumor size ranking (largest -> smallest)", "",
          f"- Cases {CASE_START}-{TRAIN_END}: {len(results)} processed, {len(ranked)} with a tumor (label 2)"
          + (f"; no tumor: {', '.join(no_tumor)}" if no_tumor else ""),
          "- Slice: axial slice with the largest tumor area. Diameter measured on the largest tumor component.",
          "- Long axis = maximum Feret diameter; short axis = longest perpendicular chord inside the tumor.",
          f"- Long axis: max {d.max():.1f} mm, min {d.min():.1f} mm, median {np.median(d):.1f} mm, "
          f"mean {d.mean():.1f} ± {d.std():.1f} mm", ""]
    for band in ("<= 40 mm (T1a)", "40-70 mm (T1b)", "> 70 mm (T2+)"):
        md.append(f"- {band}: {sum(r['size_band'] == band for r in ranked)} cases")
    md += ["", "| Rank | Case | Long axis (mm) | Short axis (mm) | Size band | Slice area (mm²) | "
               "Components | 3D volume (cm³) | Slice z |",
           "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['rank']} | {r['case']} | {r['long_axis_mm']:.1f} | {r['short_axis_mm']:.1f} | {r['size_band']} | "
           f"{r['area_mm2']:.0f} | {r['tumor_components']} | {r['volume_cm3']:.1f} | {r['slice_z']} |" for r in ranked]
    (OUTPUT_DIR / "tumor_ranking.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return ranked


def write_montage(ranked, cols=10, tile=200):
    """All zoomed tumors in rank order, labelled with rank, case and long-axis diameter."""
    rows = -(-len(ranked) // cols)
    sheet = np.full((rows * (tile + 4), cols * (tile + 4), 3), 30, np.uint8)
    for i, r in enumerate(ranked):
        ann = cv2.imread(str(OUTPUT_DIR / "tumor_size_png" / f"{r['case']}_tumor_size.png"))
        zoom = cv2.resize(ann[:, VIEW + 6:], (tile, tile), interpolation=cv2.INTER_AREA)
        zoom[:30] = (zoom[:30] * 0.3).astype(np.uint8)        # cover the big labels with a dark strip
        zoom[-22:] = (zoom[-22:] * 0.3).astype(np.uint8)
        _label(zoom, f"#{r['rank']} {r['case'][-3:]}", (5, 20), 0.55)
        _label(zoom, f"{r['long_axis_mm']:.1f} mm", (5, tile - 6), 0.5)
        y, x = (i // cols) * (tile + 4), (i % cols) * (tile + 4)
        sheet[y:y + tile, x:x + tile] = zoom
    cv2.imwrite(str(OUTPUT_DIR / "tumor_ranking_montage.png"), sheet)


def main():
    for sub in ["images_png", "masks_png", "tumor_size_png"]:
        (OUTPUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    case_dirs = sorted(
        d for d in DATASET_DIR.iterdir()
        if d.is_dir() and d.name.startswith("case_") and CASE_START <= int(d.name.split("_")[1]) <= CASE_END
        and (d / "imaging.nii.gz").exists() and (d / "segmentation.nii.gz").exists())
    print(f"Found {len(case_dirs)} downloaded cases in range {CASE_START}-{CASE_END}")

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        results = list(tqdm(pool.map(process_case, case_dirs), total=len(case_dirs), desc="Processing cases"))

    ranked = write_ranking([r for r in results if int(r["case"].split("_")[1]) <= TRAIN_END])
    write_montage(ranked)
    print("\nTop 5 largest tumors:")
    for r in ranked[:5]:
        print(f"  #{r['rank']} {r['case']}: {r['long_axis_mm']:.1f} x {r['short_axis_mm']:.1f} mm")
    print(f"\nExtraction complete. Files saved to {OUTPUT_DIR}")
    print(f"Ranking: {OUTPUT_DIR / 'tumor_ranking.md'}")


if __name__ == "__main__":
    main()
