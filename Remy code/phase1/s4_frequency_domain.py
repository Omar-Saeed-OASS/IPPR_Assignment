"""
Phase 1 - Section 4: Frequency Domain Enhancement - 2D-DFT, Ideal Low-Pass and Gaussian High-Pass
==================================================================================================

  2D Discrete Fourier Transform of the M x N normalized slice
      F(u,v) = sum_x sum_y f(x,y) exp(-j 2 pi (u x / M + v y / N)),  centred with fftshift
      Log-magnitude spectrum: S(u,v) = log(1 + |F(u,v)|)
      Filtering in the frequency domain:  g(x,y) = Re{ IDFT[ H(u,v) F(u,v) ] }
      D(u,v) = distance of (u,v) from the centre of the spectrum.

  A) Ideal Low-Pass Filter (ILPF) - smoothing, cutoff D0
      H_ILPF(u,v) = 1  if D(u,v) <= D0
                    0  if D(u,v) >  D0
      Passes every frequency inside a circle of radius D0 unchanged and removes everything outside it, so it
      keeps the slowly varying organ intensities and removes high-frequency CT noise. Smaller D0 removes more
      high-frequency content (noise, but also fine detail and edges). The sharp cut-off in frequency is a sinc
      function in space, so the ILPF produces ringing: faint ripples parallel to strong edges (body outline,
      bone, contrast-filled vessels), stronger and wider for smaller D0.

  B) Gaussian High-Pass Filter (GHPF) - sharpening / edge extraction, cutoff D0
      H_GHPF(u,v) = 1 - exp(-D(u,v)^2 / (2 D0^2))
      The opposite of a low-pass filter: it removes the low frequencies (including the DC term = mean
      grey level) and keeps the high frequencies, i.e. organ / tumor boundaries, fine texture and noise.
      Its output is zero-mean with negative values, so it is min-max rescaled to 0-255 for display.
      Smaller D0 keeps more of the mid frequencies (whole organ outlines); larger D0 keeps only the
      finest detail (thin edges and CT noise). A Gaussian has no ripples in its transfer function, so
      unlike the ideal HPF it introduces no ringing around boundaries.

Input  : s1_normalization/images/<case>_normalized.png
Outputs (phase1_output/<split>/s4_frequency_domain/)
    images/<case>_ilpf_d<D0>.png         ILPF outputs
    images/<case>_ghpf_d<D0>.png         GHPF outputs (rescaled to 0-255)
    figures/<case>_spectrum.png          slice, spectrum, and the spectrum after the ILPF and the GHPF
    figures/<case>_ilpf.png              ILPF: normalized input + one output per cutoff D0
    figures/<case>_ghpf.png              GHPF: normalized input + one output per cutoff D0
    filter_transfer_functions.png        H(u,v) of ILPF and GHPF: 2D view and radial profiles
"""

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from common import S1, S4, read_image, save_grid, save_image, setup_section

CUTOFFS = (30, 60, 90, 150)      # D0 for the ILPF
HP_CUTOFFS = (10, 30, 60, 90)    # D0 for the GHPF


# ---------------------------------------------------------------------------
# Fourier transform and transfer functions
# ---------------------------------------------------------------------------
def dft(img):
    """Centred 2D-DFT and log-magnitude spectrum."""
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    return F, np.log1p(np.abs(F))


def distance_grid(shape):
    """D(u,v): distance of each frequency from the centre of the (shifted) spectrum."""
    rows, cols = shape
    V, U = np.meshgrid(np.arange(cols) - cols / 2, np.arange(rows) - rows / 2)
    return np.sqrt(U ** 2 + V ** 2)


def ideal_lowpass(shape, d0):
    return (distance_grid(shape) <= d0).astype(np.float64)


def gaussian_highpass(shape, d0):
    return 1.0 - np.exp(-distance_grid(shape) ** 2 / (2.0 * d0 ** 2))


def apply_filter(img, H):
    """g(x,y) = Re{ IDFT[ H(u,v) F(u,v) ] } (float result)."""
    F, _ = dft(img)
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def ilpf(img, d0):
    g = apply_filter(img, ideal_lowpass(img.shape, d0))
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


def ghpf(img, d0):
    """GHPF output, min-max rescaled to 0-255 (the raw output is zero-mean with negative values)."""
    g = apply_filter(img, gaussian_highpass(img.shape, d0))
    lo, hi = g.min(), g.max()
    return np.zeros(g.shape, np.uint8) if hi == lo else np.round((g - lo) / (hi - lo) * 255).astype(np.uint8)


VARIANTS = ([(f"ilpf_d{d0}", lambda img, d0=d0: ilpf(img, d0)) for d0 in CUTOFFS]
            + [(f"ghpf_d{d0}", lambda img, d0=d0: ghpf(img, d0)) for d0 in HP_CUTOFFS])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_spectrum(path, case, img):
    """Slice, its spectrum, and the spectrum after an ILPF and a GHPF (what each filter keeps)."""
    F, spectrum = dft(img)
    vmax = spectrum.max()
    panels = [(img, "Normalised slice f(x,y)", dict(vmin=0, vmax=255)),
              (spectrum, "log(1 + |F(u,v)|), centred", dict(vmin=0, vmax=vmax)),
              (np.log1p(np.abs(F * ideal_lowpass(img.shape, 90))),
               "After ILPF (D0=90)\nlow frequencies kept", dict(vmin=0, vmax=vmax)),
              (np.log1p(np.abs(F * gaussian_highpass(img.shape, 30))),
               "After GHPF (D0=30)\nlow frequencies removed", dict(vmin=0, vmax=vmax))]
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.6))
    for a, (data, title, kw) in zip(ax, panels):
        a.imshow(data, cmap="gray", **kw)
        a.set_title(title, fontsize=11)
        a.axis("off")
    fig.suptitle(f"{case} - 2D Discrete Fourier Transform", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_transfer_functions(path, shape=(512, 512)):
    """H(u,v) of both filters: 2D images and radial profiles H(D)."""
    D = np.arange(0, 256)
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    for i, (H, title) in enumerate([(ideal_lowpass(shape, 60), "ILPF D0=60"),
                                    (ideal_lowpass(shape, 150), "ILPF D0=150"),
                                    (gaussian_highpass(shape, 30), "GHPF D0=30"),
                                    (gaussian_highpass(shape, 90), "GHPF D0=90")]):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(H, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"H(u,v): {title}", fontsize=11)
        ax.axis("off")

    ax = fig.add_subplot(gs[1, :2])
    for d0, col in zip(CUTOFFS, ("#1f4e9c", "#2a78d6", "#58a1e8", "#9cc8f2")):
        ax.plot(D, (D <= d0).astype(float), color=col, lw=1.8, label=f"D0={d0}", drawstyle="steps-post")
    ax.set_title("Ideal low-pass H(D): 1 inside D0, 0 outside", fontsize=11)
    ax2 = fig.add_subplot(gs[1, 2:])
    for d0, col in zip(HP_CUTOFFS, ("#7a2e0e", "#c2571a", "#e8893f", "#f2bd8a")):
        ax2.plot(D, 1 - np.exp(-D ** 2 / (2 * d0 ** 2)), color=col, lw=1.8, label=f"D0={d0}")
    ax2.set_title("Gaussian high-pass H(D)", fontsize=11)
    for a in (ax, ax2):
        a.set_xlabel("Distance from spectrum centre D(u,v)")
        a.set_ylabel("H")
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=9)
    fig.suptitle("Frequency-domain transfer functions: Ideal LPF (smoothing) vs Gaussian HPF (sharpening)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    sec = setup_section(S4, __doc__)
    save_transfer_functions(sec.out_dir / "filter_transfer_functions.png")
    for s in tqdm(sec.slices, desc="Section 4"):
        normalized = read_image(sec.split, S1, s.case, "normalized")
        save_spectrum(sec.figures_dir / f"{s.case}_spectrum.png", s.case, normalized)

        out = {name: fn(normalized) for name, fn in VARIANTS}
        for name, img in out.items():
            save_image(sec, s.case, name, img)

        grid = [[(normalized, "Normalised input")] + [(out[f"ilpf_d{d0}"], f"ILPF D0={d0}") for d0 in CUTOFFS]]
        save_grid(sec.figures_dir / f"{s.case}_ilpf.png",
                  f"{s.case} - Ideal low-pass filter (columns: cutoff D0)", grid)

        grid = [[(normalized, "Normalised input")] + [(out[f"ghpf_d{d0}"], f"GHPF D0={d0}") for d0 in HP_CUTOFFS]]
        save_grid(sec.figures_dir / f"{s.case}_ghpf.png",
                  f"{s.case} - Gaussian high-pass filter (columns: cutoff D0, output rescaled to 0-255)", grid)
    print(f"Outputs: {sec.out_dir}")


if __name__ == "__main__":
    main()
