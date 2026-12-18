"""
run_phase1.py
Runs every Phase 1 experiment on the slices prepared by phase0_prepare_slices.py and saves
tables + figures for the report, plus the enhanced images that Phase 2 will segment.

Experiments (each on every slice):
  A. Spatial filtering : original vs Gaussian vs anisotropic diffusion (+ guided filter with --extra)
       - CNR, edge strength, PSNR against the unfiltered slice
       - controlled denoising test: add Gaussian noise (sigma 10), filter, PSNR against the clean slice
  B. Contrast          : HE vs CLAHE, applied after the chosen spatial filter
  C. Frequency domain  : 2D DFT log-magnitude spectrum; homomorphic filter (plain, and the body-aware fix),
                        on the normalised slice
  D. Final pipeline    : normalise -> anisotropic diffusion -> CLAHE, saved to <work>/phase1/enhanced/
                        (the diffusion output before CLAHE is saved to <work>/phase1/smoothed/: Phase 2 segments that)

CNR, noise and edge strength are measured on the TUMOUR (Aslam's assigned organ; ground truth
used for measurement only): CNR of the tumour against a ring of tissue around it, noise inside the
eroded tumour, gradient on the tumour boundary.

Step 1 normalises each slice with percentiles of its own body pixels (ct_utils.normalise_slice).
No Hounsfield-unit window or threshold is used anywhere, following the lecturer's rule.

Outputs (in <work>/phase1/results/):
  metrics_per_slice.csv   one row per slice x method
  summary_test.csv        mean and std per method, test slices only (goes in the report)
  summary_test.md         the same table in markdown
  sweep_train.csv         parameter sweep on training slices (with --sweep), incl. the clipping percentiles
  figures/*.png           comparison figures for the first --figures test slices

Usage:
    python -m scripts.run_phase1               # all experiments
    python -m scripts.run_phase1 --sweep       # also run the parameter sweep on training slices
    python -m scripts.run_phase1 --extra       # also include the guided filter
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ippr import paths
from ippr.ct_utils import LABEL_TUMOUR, body_mask, normalise_slice, sweep_subset
from ippr.enhancement import (anisotropic_diffusion, clahe,
                         dft_log_magnitude, gaussian_smooth, guided_filter,
                         histogram_equalisation, homomorphic_filter,
                         homomorphic_filter_body)
from ippr.metrics import (add_gaussian_noise, background_ring, cnr, cnr_interior,
                     edge_strength, interior_mask, noise_std, psnr)

# ---- chosen parameters, checked on the training slices with tumour measures ----
# (run_phase1 --sweep: one slice per training patient, 40 slices; changes are relative to the
#  normalised slice; all numbers on the no-HU 0-255 scale produced by normalise_slice)
# normalise:   clip at the 5th and 99th percentile of the slice's own body pixels. p95 as the
#              upper limit gives a higher CNR on paper (interior CNR 3.11 vs 2.79), but only by
#              saturating tumour pixels: it clips 7.6% of them on average (up to 37% on one
#              slice), while p99 clips 0.04% (at most 1.2%).
# anisotropic: 30 iterations, kappa 10: -32% noise inside the tumour for -26% edge on its boundary.
#              Kappa 20-30 removes only 2-3 points more noise but loses 52-62% of the edge;
#              50 iterations: -36% noise for -33% edge; kappa 5: -25% noise, -13% edge.
# gaussian:    sigma 1: -21% noise for -25% edge, i.e. more edge lost per unit of noise removed
#              than diffusion (the trade-off this comparison is about).
# guided:      radius 4, eps 400: -27% noise, -23% edge. eps 1600 removes more noise (-34%) but
#              loses 44% of the edge; eps 25-100 barely filters (-6% to -16% noise).
# clahe:       a 4x4 tile grid gives the highest interior CNR at every clip limit (clip 2: 3.80
#              vs 2.88 for 8x8 and 2.13 for 16x16); finer tiles re-amplify the noise diffusion
#              removed. Clip 1.0 scores higher (4.30) but leaves the boundary almost unchanged;
#              clip 2.0 is kept (see docs/phase1_findings.md).
# homomorphic: no setting in the sweep (18) raised CNR above the normalised slice (best 1.12 vs
#              1.24); the defaults are kept to document that failure, not because they are optimal.
# homomorphic_body (the fix, see enhancement.homomorphic_filter_body): best of 18 settings by
#              interior CNR. It removes the squashed-tissue artefact but still does not beat the
#              normalised slice: damping low frequencies (gamma_low < 1) removes tumour contrast,
#              and boosting high ones (gamma_high > 1) boosts noise as much as edges.
PARAMS = {
    "normalise": {"percentiles": (5.0, 99.0)},
    "gaussian": {"sigma": 1.0},
    "anisotropic": {"n_iter": 30, "kappa": 10.0, "gamma": 0.2, "option": 2},
    "guided": {"radius": 4, "eps": 400.0},
    "clahe": {"clip_limit": 2.0, "tiles": 4},
    "homomorphic": {"d0": 30.0, "gamma_low": 0.6, "gamma_high": 1.4, "c": 1.0},
    "homomorphic_body": {"d0": 60.0, "gamma_low": 0.9, "gamma_high": 1.2, "c": 1.0},
}
NOISE_SIGMA = 10.0


def spatial_methods(extra):
    m = {
        "gaussian": lambda im: gaussian_smooth(im, **PARAMS["gaussian"]),
        "anisotropic": lambda im: anisotropic_diffusion(im, **PARAMS["anisotropic"]),
    }
    if extra:
        m["guided"] = lambda im: guided_filter(im, **PARAMS["guided"])
    return m


def target_masks(mask, body):
    """
    Regions the Phase 1 numbers are measured on (ground truth, used for measurement only):
    the tumour (label 2); ring = tissue 3-15 px around it inside the body; inner = the tumour
    eroded by 3 px (for the noise measure).
    """
    target = mask == LABEL_TUMOUR
    return target, background_ring(target, body), interior_mask(target)


def measure(img, ref, target, ring, inner):
    """All Phase 1 numbers for one output image (see metrics.py for definitions)."""
    return {"cnr": cnr(img, target, ring),
            "cnr_interior": cnr_interior(img, target, ring, inner),
            "noise_std": noise_std(img, inner),
            "edge": edge_strength(img, target),
            "psnr_vs_input": psnr(ref, img)}


def crop_box(target, pad=25):
    ys, xs = np.nonzero(target)
    return max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad


# ------------------------------------------------------------------------------ figures
def fig_spatial(stem, orig, outs, target, path):
    y0, y1, x0, x1 = crop_box(target)
    names = ["normalised (input)"] + list(outs)
    imgs = [orig] + list(outs.values())
    fig, ax = plt.subplots(2, len(imgs), figsize=(4 * len(imgs), 8))
    for i, (n, im) in enumerate(zip(names, imgs)):
        ax[0, i].imshow(im, cmap="gray", vmin=0, vmax=255); ax[0, i].set_title(n)
        ax[1, i].imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
        ax[1, i].contour(target[y0:y1, x0:x1], levels=[0.5], colors="lime", linewidths=0.6)
        ax[1, i].set_title("tumour zoom (GT edge in green)")
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(f"{stem}: spatial filtering")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_contrast(stem, base, he, cl, path):
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    for i, (n, im) in enumerate((("after spatial filter", base), ("histogram equalisation", he), ("CLAHE", cl))):
        ax[0, i].imshow(im, cmap="gray", vmin=0, vmax=255); ax[0, i].set_title(n); ax[0, i].axis("off")
        ax[1, i].hist(im.ravel(), bins=256, range=(0, 255), color="k")
        ax[1, i].set_yscale("log"); ax[1, i].set_xlabel("grey level"); ax[1, i].set_title("histogram (log count)")
    fig.suptitle(f"{stem}: HE vs CLAHE")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def fig_frequency(stem, orig, results, path):
    _, spec = dft_log_magnitude(orig)
    fig, ax = plt.subplots(len(results), 4, figsize=(16, 4 * len(results)))
    for r, (name, (out, H)) in enumerate(results.items()):
        _, spec_out = dft_log_magnitude(out)
        ax[r, 0].imshow(spec, cmap="gray"); ax[r, 0].set_title("log |F| of input")
        ax[r, 1].imshow(H, cmap="viridis"); ax[r, 1].set_title(f"{name} H(u,v)")
        ax[r, 2].imshow(spec_out, cmap="gray"); ax[r, 2].set_title("log |F| after filter")
        ax[r, 3].imshow(out, cmap="gray", vmin=0, vmax=255); ax[r, 3].set_title(f"{name} output")
        for a in ax[r]:
            a.axis("off")
    fig.suptitle(f"{stem}: frequency-domain enhancement")
    plt.tight_layout(rect=(0, 0, 1, 0.98))   # leave room so the title doesn't overlap the top row
    plt.savefig(path, dpi=100); plt.close()


def fig_pipeline(stem, raw, stages, path):
    fig, ax = plt.subplots(1, len(stages) + 1, figsize=(4 * (len(stages) + 1), 4.4))
    ax[0].imshow(raw, cmap="gray"); ax[0].set_title("raw slice (full range)")
    for i, (n, im) in enumerate(stages.items(), start=1):
        ax[i].imshow(im, cmap="gray", vmin=0, vmax=255); ax[i].set_title(n)
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{stem}: Phase 1 pipeline")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


# ------------------------------------------------------------------------------ sweep
def run_sweep(work, manifest):
    """
    Try a range of parameter values on the DEV slices only, to justify the values in PARAMS.
    The test slices are never used here, so the reported test results stay unbiased.

    Spatial and frequency filters are applied to the normalised slice. CLAHE is applied to the
    anisotropic-diffusion output, exactly as in the final pipeline. The denoising test
    (psnr_denoise) only makes sense for the smoothing filters, so it is skipped for the rest.
    """
    rows = []
    # (method, params, input the method is applied to, run the denoising test?)
    grid = [("gaussian", {"sigma": s}, "normalised", True) for s in (0.5, 1.0, 1.5, 2.0)]
    grid += [("anisotropic", {"n_iter": n, "kappa": k, "gamma": 0.2, "option": 2}, "normalised", True)
             for n in (5, 15, 30, 50) for k in (5.0, 10.0, 20.0, 30.0)]
    grid += [("guided", {"radius": r, "eps": e}, "normalised", True)
             for r in (2, 4, 8) for e in (25.0, 100.0, 400.0, 1600.0)]
    grid += [("clahe", {"clip_limit": c, "tiles": t}, "smoothed", False)
             for c in (1.0, 2.0, 3.0, 4.0) for t in (4, 8, 16)]
    grid += [("homomorphic", {"d0": d, "gamma_low": gl, "gamma_high": gh, "c": 1.0}, "normalised", False)
             for d in (15.0, 30.0, 60.0) for gl in (0.5, 0.75, 0.9) for gh in (1.2, 1.5)]
    # the body-aware fix, with both changes, and with the rescale change only (to separate their effects)
    for variant in ("homomorphic_body", "homomorphic_rescale_only"):
        grid += [(variant, {"d0": d, "gamma_low": gl, "gamma_high": gh, "c": 1.0}, "normalised", False)
                 for d in (15.0, 30.0, 60.0) for gl in (0.5, 0.75, 0.9) for gh in (1.2, 1.5)]
    funcs = {"gaussian": gaussian_smooth, "anisotropic": anisotropic_diffusion,
             "guided": guided_filter,
             "clahe": clahe,
             "homomorphic": lambda im, **p: homomorphic_filter(im, **p)[0]}
    for _, r in sweep_subset(manifest).iterrows():      # one training slice per training patient
        raw = np.load(paths.slices(work) / f"{r.stem}_raw.npy").astype(np.float32)
        mask = np.load(paths.slices(work) / f"{r.stem}_mask.npy")
        body = body_mask(raw)       # from the slice's own intensities, never from the ground truth
        orig = normalise_slice(raw, body, **PARAMS["normalise"])
        smooth = anisotropic_diffusion(orig, **PARAMS["anisotropic"])   # input for the CLAHE sweep
        inputs = {"normalised": orig, "smoothed": smooth}
        target, ring, inner = target_masks(mask, body)   # measured region: the tumour
        noisy = add_gaussian_noise(orig, NOISE_SIGMA)
        # the body-aware homomorphic variants need this slice's body mask
        funcs["homomorphic_body"] = lambda im, **p: homomorphic_filter_body(im, body, **p)[0]
        funcs["homomorphic_rescale_only"] = lambda im, **p: homomorphic_filter_body(im, body, fill_outside=False, **p)[0]
        # baseline row: the unfiltered normalised slice, so every setting can be read as a change from it
        rows.append({"stem": r.stem, "method": "normalised (baseline)", "params": "-",
                     **measure(orig, orig, target, ring, inner)})
        # clipping percentiles for the normalisation itself (CNR is a ratio, so it can be compared
        # across clip ranges; noise_std and edge cannot, because they are in grey levels)
        for pct in ((0.5, 99.5), (1.0, 99.0), (5.0, 99.0), (5.0, 95.0), (10.0, 99.0), (10.0, 95.0), (20.0, 99.0)):
            img = normalise_slice(raw, body, percentiles=pct)
            rows.append({"stem": r.stem, "method": "normalise", "params": str({"percentiles": pct}),
                         **measure(img, img, target, ring, inner)})
        for name, p, src, denoise_test in grid:
            src_img = inputs[src]
            out = funcs[name](src_img, **p)
            row = {"stem": r.stem, "method": name, "params": str(p), **measure(out, src_img, target, ring, inner)}
            if denoise_test:
                row["psnr_denoise"] = psnr(orig, funcs[name](noisy, **p))
            rows.append(row)
    df = pd.DataFrame(rows)
    summary = df.groupby(["method", "params"])[["cnr", "cnr_interior", "noise_std", "edge", "psnr_vs_input", "psnr_denoise"]].mean().round(2)
    summary.to_csv(paths.phase1_results(work) / "sweep_train.csv")
    print("\nParameter sweep (training slices, one per training patient, mean):")
    print(summary.to_string())


# ------------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default=str(paths.OUTPUTS))
    p.add_argument("--extra", action="store_true", help="include the guided filter")
    p.add_argument("--sweep", action="store_true", help="run the parameter sweep on training slices")
    p.add_argument("--figures", type=int, default=5, help="number of test slices to draw figures for")
    a = p.parse_args()

    work = Path(a.work)
    res = paths.phase1_results(work)
    figs = res / "figures"
    enh = paths.enhanced(work)
    smo = paths.smoothed(work)
    for d in (res, figs, enh, smo):
        d.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(paths.manifest(work))
    spatial = spatial_methods(a.extra)

    rows, fig_count = [], 0
    for _, r in manifest.iterrows():
        raw = np.load(paths.slices(work) / f"{r.stem}_raw.npy").astype(np.float32)
        mask = np.load(paths.slices(work) / f"{r.stem}_mask.npy")
        body = body_mask(raw)                          # patient outline from the slice itself (no ground truth)
        # measured region (ground truth, measurement only): the tumour
        target, ring, inner = target_masks(mask, body)

        # Step 1: percentile clipping + 8-bit normalisation (no HU values)
        orig = normalise_slice(raw, body, **PARAMS["normalise"])
        base = {"stem": r.stem, "split": r.split}
        lo, hi = PARAMS["normalise"]["percentiles"]
        rows.append({**base, "step": "1 normalise", "method": f"normalised (body p{lo:g}-p{hi:g})",
                     **measure(orig, orig, target, ring, inner)})

        # Step 2a: spatial filters
        noisy = add_gaussian_noise(orig, NOISE_SIGMA)
        rows.append({**base, "step": "2 spatial", "method": "noisy input (sigma 10)",
                     "psnr_denoise": psnr(orig, noisy)})
        outs = {}
        for name, f in spatial.items():
            outs[name] = f(orig)
            rows.append({**base, "step": "2 spatial", "method": name, **measure(outs[name], orig, target, ring, inner),
                         "psnr_denoise": psnr(orig, f(noisy))})

        # Step 2b: contrast enhancement on top of the edge-preserving filter
        smooth = outs["anisotropic"]
        he = histogram_equalisation(smooth)
        cl = clahe(smooth, **PARAMS["clahe"])
        rows.append({**base, "step": "3 contrast", "method": "HE", **measure(he, smooth, target, ring, inner)})
        rows.append({**base, "step": "3 contrast", "method": "CLAHE", **measure(cl, smooth, target, ring, inner)})

        # Step 3: frequency domain on the normalised slice
        freq = {"Homomorphic": homomorphic_filter(orig, **PARAMS["homomorphic"]),
                # ablation: fixed rescaling only, then the full body-aware fix (see enhancement.py)
                "Homomorphic, body rescale only": homomorphic_filter_body(orig, body, fill_outside=False,
                                                                          **PARAMS["homomorphic_body"]),
                "Homomorphic, body-masked": homomorphic_filter_body(orig, body, **PARAMS["homomorphic_body"])}
        for name, (out, _) in freq.items():
            rows.append({**base, "step": "4 frequency", "method": name, **measure(out, orig, target, ring, inner)})

        # Final Phase 1 outputs: normalise -> anisotropic diffusion -> CLAHE (for viewing), and the
        # diffusion output before CLAHE, which Phase 2 segments (CLAHE remaps grey levels per tile)
        cv2.imwrite(str(enh / f"{r.stem}.png"), cl)
        cv2.imwrite(str(smo / f"{r.stem}.png"), smooth)
        rows.append({**base, "step": "5 final", "method": "normalise + AD + CLAHE", **measure(cl, orig, target, ring, inner)})

        if r.split == "test" and fig_count < a.figures:
            fig_spatial(r.stem, orig, outs, target, figs / f"{r.stem}_A_spatial.png")
            fig_contrast(r.stem, smooth, he, cl, figs / f"{r.stem}_B_contrast.png")
            fig_frequency(r.stem, orig, freq, figs / f"{r.stem}_C_frequency.png")
            fig_pipeline(r.stem, raw, {"normalised": orig, "anisotropic diffusion": smooth, "CLAHE (final)": cl},
                         figs / f"{r.stem}_D_pipeline.png")
            fig_count += 1
        print(f"done {r.stem}")

    df = pd.DataFrame(rows)
    df.to_csv(res / "metrics_per_slice.csv", index=False)

    test = df[df.split == "test"]
    cols = ["cnr", "cnr_interior", "noise_std", "edge", "psnr_vs_input", "psnr_denoise"]
    summary = test.groupby(["step", "method"], sort=True)[cols].agg(["mean", "std"]).round(2)
    summary.to_csv(res / "summary_test.csv")
    flat = summary.copy()
    flat.columns = [f"{c} {s}" for c, s in flat.columns]
    flat = flat.dropna(axis=1, how="all").reset_index()
    with open(res / "summary_test.md", "w") as fh:
        try:
            fh.write(flat.to_markdown(index=False))      # needs the 'tabulate' package
        except ImportError:
            fh.write(flat.to_string(index=False))
    print(f"\nTest slices: {test.stem.nunique()}")
    print(flat.to_string(index=False))

    if a.sweep:
        run_sweep(work, manifest)
    print(f"\nResults in {res.resolve()}")


if __name__ == "__main__":
    main()
