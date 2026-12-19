"""
enhancement.py
Phase 1 algorithms for Aslam's part:

  Spatial domain  : Gaussian smoothing (standard)  vs  Perona-Malik anisotropic diffusion (edge-preserving)
                    + optional extra: self-guided filter (He et al., 2013), hand-coded
  Histogram       : global histogram equalisation (HE)  vs  CLAHE
  Frequency domain: 2D DFT + log-magnitude spectrum, homomorphic filter (plain and body-aware)

All functions take and return 8-bit greyscale images (uint8, 0..255) unless stated,
so they can be chained in any order.
"""
import cv2
import numpy as np


# --------------------------------------------------------------------------------------
# Spatial domain filtering
# --------------------------------------------------------------------------------------
def gaussian_smooth(img, sigma=1.0):
    """
    Standard Gaussian smoothing. Each output pixel is a weighted average of its neighbours,
    with weights  G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)) / (2 pi sigma^2).
    It removes noise but blurs edges equally, which is the weakness we want to show.
    """
    ksize = int(2 * np.ceil(3 * sigma) + 1)          # kernel covers +-3 sigma
    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def anisotropic_diffusion(img, n_iter=15, kappa=20.0, gamma=0.2, option=2):
    """
    Perona-Malik anisotropic diffusion (Perona & Malik, 1990), implemented by hand.

    The image is smoothed iteratively, but the amount of smoothing between two neighbours
    depends on the brightness difference between them (the local gradient):
        I_{t+1} = I_t + gamma * sum_{N,S,E,W} c(|grad I|) * grad I
    Conduction function c():
        option 1: c = exp(-(|grad I| / kappa)^2)      -> favours high-contrast edges
        option 2: c = 1 / (1 + (|grad I| / kappa)^2)  -> favours wide flat regions
    Small differences (noise inside the tumour) are smoothed; large differences (the tumour
    boundary) get c ~ 0, so they are kept sharp.

    Parameters
    ----------
    n_iter : number of iterations (more = smoother)
    kappa  : gradient threshold in grey levels; differences well above kappa count as edges
    gamma  : step size, must be <= 0.25 for the 4-neighbour scheme to stay stable
    """
    if gamma > 0.25:
        raise ValueError("gamma must be <= 0.25 for stability")
    u = img.astype(np.float32)
    for _ in range(n_iter):
        # differences to the 4 neighbours (zero flux at the image border)
        dn = np.zeros_like(u); dn[1:, :] = u[:-1, :] - u[1:, :]
        ds = np.zeros_like(u); ds[:-1, :] = u[1:, :] - u[:-1, :]
        de = np.zeros_like(u); de[:, :-1] = u[:, 1:] - u[:, :-1]
        dw = np.zeros_like(u); dw[:, 1:] = u[:, :-1] - u[:, 1:]
        if option == 1:
            c = lambda d: np.exp(-(d / kappa) ** 2)
        else:
            c = lambda d: 1.0 / (1.0 + (d / kappa) ** 2)
        u = u + gamma * (c(dn) * dn + c(ds) * ds + c(de) * de + c(dw) * dw)
    return np.clip(np.round(u), 0, 255).astype(np.uint8)


def guided_filter(img, radius=4, eps=100.0):
    """
    OPTIONAL extra algorithm: self-guided filter (He, Sun & Tang, 2013), hand-coded with box filters.
    Inside each window the output is a linear function of the guide image, q = a*I + b, with
        a = var(I) / (var(I) + eps),   b = (1 - a) * mean(I)
    Where the variance is high (an edge) a ~ 1 and the edge is kept; in flat regions a ~ 0
    and the output is the local mean. eps is in grey levels squared (100 = a 10-grey-level step).
    Check with Remy before using it, so you do not pick the same 'extra' algorithm.
    """
    I = img.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(I, -1, k)
    mean_II = cv2.boxFilter(I * I, -1, k)
    var_I = mean_II - mean_I ** 2
    a = var_I / (var_I + eps)
    b = mean_I - a * mean_I
    q = cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)
    return np.clip(np.round(q), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------
# Histogram-based contrast enhancement
# --------------------------------------------------------------------------------------
def histogram_equalisation(img):
    """
    Global histogram equalisation: maps each grey level through the cumulative histogram,
        s_k = 255 * sum_{j<=k} p(r_j)
    so the output histogram is roughly flat. One mapping for the whole image, so the large
    black air region and bright bone pull the mapping and can over-stretch noise.
    """
    return cv2.equalizeHist(img)


def clahe(img, clip_limit=2.0, tiles=8):
    """
    Contrast Limited Adaptive Histogram Equalisation (Zuiderveld, 1994).
    The image is split into tiles x tiles regions; each gets its own equalisation, with the
    histogram clipped at clip_limit (relative to a flat histogram) so noise is not amplified.
    Tile results are blended with bilinear interpolation to avoid visible tile borders.
    """
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    return op.apply(img)


# --------------------------------------------------------------------------------------
# Frequency domain
# --------------------------------------------------------------------------------------
def dft_log_magnitude(img):
    """
    2D Discrete Fourier Transform, centred (zero frequency in the middle), shown as
    log(1 + |F(u, v)|) because the centre is many orders of magnitude brighter than the rest.
        F(u, v) = sum_x sum_y f(x, y) exp(-j 2 pi (ux/M + vy/N))
    Returns (centred complex spectrum, log-magnitude image scaled to 0..255).
    """
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    mag = np.log1p(np.abs(F))
    mag8 = (255 * mag / mag.max()).astype(np.uint8)
    return F, mag8


def distance_grid(shape):
    """D(u, v): distance of each frequency from the centre of the shifted spectrum."""
    rows, cols = shape
    u = np.arange(rows) - rows / 2
    v = np.arange(cols) - cols / 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2)


def homomorphic_filter(img, d0=30.0, gamma_low=0.6, gamma_high=1.4, c=1.0):
    """
    Homomorphic filter. Models the image as illumination x reflectance, f = i * r.
    Taking the log turns the product into a sum, so the two can be filtered separately:
        z = ln(1 + f)  ->  Z = DFT(z)  ->  S = H * Z  ->  g = exp(IDFT(S)) - 1
    with a Gaussian high-emphasis transfer function
        H(u, v) = (gamma_high - gamma_low) * (1 - exp(-c D^2 / D0^2)) + gamma_low
    gamma_low < 1 damps slow brightness changes (uneven intensity across the abdomen),
    gamma_high > 1 boosts detail and edges.
    Returns (filtered uint8 image, H).
    """
    g, H = _homomorphic_core(img.astype(np.float32), d0, gamma_low, gamma_high, c)
    # rescale to 0..255 with 0.5/99.5 percentiles so a few extreme pixels don't flatten the result
    lo, hi = np.percentile(g, [0.5, 99.5])
    g = np.clip((g - lo) / (hi - lo + 1e-8), 0, 1) * 255
    return np.round(g).astype(np.uint8), H


def _homomorphic_core(f, d0, gamma_low, gamma_high, c):
    """
    The shared homomorphic steps on a float image f >= 0:
        z = ln(1 + f) -> Z = DFT(z) -> S = H * Z -> g = exp(IDFT(S)) - 1
    Returns (g as float, H). Rescaling g back to 0..255 is left to the caller.
    """
    z = np.log1p(f)
    Z = np.fft.fftshift(np.fft.fft2(z))
    D = distance_grid(f.shape)
    H = (gamma_high - gamma_low) * (1.0 - np.exp(-c * D ** 2 / d0 ** 2)) + gamma_low
    g = np.expm1(np.real(np.fft.ifft2(np.fft.ifftshift(Z * H))))
    return g, H


def homomorphic_filter_body(img, body, d0=30.0, gamma_low=0.6, gamma_high=1.4, c=1.0,
                            fill_outside=True):
    """
    Body-aware homomorphic filter: our fix for the plain version above failing on CT.

    Diagnosis of the failure: around the patient the normalised image is air (grey level 0),
    so ln(1 + f) jumps by about 5 at the skin, while soft tissues differ by only about 0.1-0.3
    in the log domain. The high-emphasis filter then mostly amplifies that skin step (and the
    CT table), and the global percentile rescale squeezes all soft tissue into a narrow grey band.

    Two changes, both using only the image itself (body = ct_utils.body_mask, an Otsu split of
    air and body on the slice's own intensities; the ground truth is never used):
      1. fill_outside: before the log, pixels outside the body are set to the body's mean grey
         level, so there is no air-to-skin step for the filter to amplify. They are set back to 0
         afterwards.
      2. rescale inside the body only: the output's mean and standard deviation inside the body
         are matched to the input's, so the result stays on the same grey scale as the normalised
         slice and can be compared with it directly.
    fill_outside=False keeps change 2 only, so the effect of each change can be measured separately.
    Returns (filtered uint8 image, H).
    """
    f = img.astype(np.float32)
    inside = f[body]
    if fill_outside:
        f = np.where(body, f, inside.mean())
    g, H = _homomorphic_core(f, d0, gamma_low, gamma_high, c)
    g_in = g[body]
    # linear map that gives the body the same mean and spread it had before filtering
    g = (g - g_in.mean()) / (g_in.std() + 1e-8) * inside.std() + inside.mean()
    g = np.where(body, np.clip(g, 0, 255), 0)
    return np.round(g).astype(np.uint8), H
