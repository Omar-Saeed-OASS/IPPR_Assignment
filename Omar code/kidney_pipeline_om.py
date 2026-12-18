from pathlib import Path
import cv2
import numpy as np
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label as sk_label, regionprops

# --- Phase 3 Extraction Constants ---
MIN_ROI_AREA = 50
EPSILON = 1e-8
NUM_GRAY_LEVELS = 32
GLCM_LEVELS = NUM_GRAY_LEVELS + 1  # Bin 0 = masked background, bins 1..32 = ROI tissue
GLCM_DISTANCES = [1]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]  # 0°, 45°, 90°, 135°

FEATURE_COLUMNS = [
    "intensity_mean",
    "intensity_variance",
    "intensity_skewness",
    "area_ratio",
    "circularity",
    "solidity",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
]

CSV_COLUMNS = ["case_id", "label"] + FEATURE_COLUMNS


# --- Intensity Normalisation (Phase 1, step 1) ---
BODY_CLIP_PERCENTILES = (2.0, 98.0)


def body_percentile_normalize(raw, percentiles=BODY_CLIP_PERCENTILES):
    """HU-free body-masked normalisation: Otsu air/body separation, clip body pixels at P2-P98,
    scale linearly to 0-255 uint8. Used for 16-bit slices (e.g. the shared test set from reading.py)."""
    f = raw.astype(np.float64)
    valid = f > f.min()                      # ignore padding outside the scan field
    if not valid.any():
        return np.zeros(f.shape, np.uint8)
    scaled = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    otsu_t, _ = cv2.threshold(scaled[valid], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tissue = ((scaled > otsu_t) & valid).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(tissue, connectivity=8)
    body = valid if count <= 1 else labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    lo, hi = np.percentile(f[body], percentiles)
    out = (np.clip(f, lo, hi) - lo) / max(hi - lo, 1e-9) * 255.0
    return np.round(out).astype(np.uint8)


# --- Input Guard ---
def load_uint8_ct(image):
    """Accept a file path or a grayscale/BGR array and return a 2D uint8 copy.
    8-bit input is used as is; 16-bit / float slices are body-percentile normalised first."""
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        image = img

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input must be a non-empty NumPy array or file path.")
    if image.dtype != np.uint8:
        if image.ndim != 2:
            raise TypeError(f"Expected a 2D grayscale slice for dtype {image.dtype}.")
        return body_percentile_normalize(image)

    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 2:
        return image.copy()

    raise ValueError(f"Expected 2D grayscale or 3D BGR image, got shape {image.shape}.")


def apply_blpf(img, mask_2ch):
    """Apply 2D Butterworth Low-Pass Filter in the frequency domain."""
    dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    filtered_shift = dft_shift * mask_2ch
    idft = cv2.idft(np.fft.ifftshift(filtered_shift), flags=cv2.DFT_SCALE)
    raw_output = cv2.magnitude(idft[:, :, 0], idft[:, :, 1])

    return cv2.normalize(raw_output, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def phase_1_process(ct_image, ksize=5, cutoff_radius=100, filter_order=2):
    """Phase 1: Adaptive Local Noise Reduction -> CLAHE -> Butterworth Low-Pass Filter."""

    img_f = ct_image.astype(np.float64)
    local_mean = cv2.blur(img_f, (ksize, ksize))
    local_var = np.maximum(cv2.blur(img_f ** 2, (ksize, ksize)) - local_mean ** 2, 0.0)

    non_zero_vars = local_var[img_f > 0]
    if non_zero_vars.size == 0:
        return np.zeros_like(ct_image, dtype=np.uint8)

    noise_var = np.median(non_zero_vars)
    ratio = np.minimum(noise_var / (local_var + EPSILON), 1.0)
    adaptive_smoothed = np.clip(img_f - ratio * (img_f - local_mean), 0, 255).astype(np.uint8)

    clahe_obj = cv2.createCLAHE(clipLimit=1, tileGridSize=(3, 3))
    clahe_img = clahe_obj.apply(adaptive_smoothed)

    h, w = clahe_img.shape
    rows = np.arange(h) - h // 2
    cols = np.arange(w) - w // 2
    col_grid, row_grid = np.meshgrid(cols, rows)

    dist = np.sqrt(row_grid ** 2 + col_grid ** 2)
    butterworth_mask = (1 / (1 + (dist / cutoff_radius) ** (2 * filter_order))).astype(np.float32)
    complex_mask = cv2.merge([butterworth_mask, butterworth_mask])

    return apply_blpf(clahe_img, complex_mask)


def phase_2_process(enhanced_image):
    """Phase 2: Segment healthy left and right kidneys using Marker-Controlled Watershed."""

    _, body_threshold = cv2.threshold(enhanced_image, 15, 255, cv2.THRESH_BINARY)
    body_contours, _ = cv2.findContours(body_threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    body_mask = np.zeros_like(enhanced_image, dtype=np.uint8)
    if not body_contours:
        return body_mask

    largest_body_contour = max(body_contours, key=cv2.contourArea)
    cv2.drawContours(body_mask, [largest_body_contour], -1, 255, thickness=cv2.FILLED)

    body_pixels = enhanced_image[body_mask > 0]
    if len(body_pixels) == 0:
        return np.zeros_like(enhanced_image, dtype=np.uint8)

    intensity_threshold = np.percentile(body_pixels, 85)
    candidate_mask = np.where(
        (enhanced_image >= intensity_threshold) & (body_mask > 0), 255, 0
    ).astype(np.uint8)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    opened_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, kernel_open)
    sure_foreground = cv2.erode(opened_mask, kernel_erode, iterations=2)
    sure_background = cv2.dilate(opened_mask, kernel_dilate, iterations=1)
    unknown_band = cv2.subtract(sure_background, sure_foreground)

    grad_x = cv2.Scharr(enhanced_image, cv2.CV_64F, 1, 0)
    grad_y = cv2.Scharr(enhanced_image, cv2.CV_64F, 0, 1)
    grad_magnitude = cv2.magnitude(grad_x, grad_y)
    grad_uint8 = cv2.normalize(grad_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    grad_bgr = cv2.cvtColor(grad_uint8, cv2.COLOR_GRAY2BGR)

    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers + 1
    markers[unknown_band == 255] = 0

    watershed_markers = cv2.watershed(grad_bgr, markers.copy())

    body_x, body_y, body_width, body_height = cv2.boundingRect(body_mask)
    body_area = cv2.countNonZero(body_mask)

    left_side_candidates = []   # Patient's right kidney (left half of image)
    right_side_candidates = []  # Patient's left kidney (right half of image)

    for label_id in np.unique(watershed_markers):
        if label_id < 2:  # Skip ridge dams (-1), unknown (0), and background (1)
            continue

        basin_mask = (watershed_markers == label_id).astype(np.uint8)
        basin_area = cv2.countNonZero(basin_mask)
        relative_area = basin_area / (body_area + EPSILON)

        if not (0.006 <= relative_area <= 0.08):
            continue

        moments = cv2.moments(basin_mask)
        if moments["m00"] == 0:
            continue

        centroid_x = moments["m10"] / moments["m00"]
        centroid_y = moments["m01"] / moments["m00"]

        relative_x = (centroid_x - body_x) / (body_width + EPSILON)
        relative_y = (centroid_y - body_y) / (body_height + EPSILON)

        if not (0.45 <= relative_y <= 0.88):
            continue

        if 0.15 <= relative_x <= 0.43:
            left_side_candidates.append((basin_area, basin_mask))
        elif 0.57 <= relative_x <= 0.85:
            right_side_candidates.append((basin_area, basin_mask))

    isolated_kidneys = np.zeros_like(enhanced_image, dtype=np.uint8)
    if left_side_candidates:
        _, largest_left = max(left_side_candidates, key=lambda item: item[0])
        isolated_kidneys[largest_left > 0] = 255
    if right_side_candidates:
        _, largest_right = max(right_side_candidates, key=lambda item: item[0])
        isolated_kidneys[largest_right > 0] = 255

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed_mask = cv2.morphologyEx(isolated_kidneys, cv2.MORPH_CLOSE, kernel_close)

    final_mask = np.zeros_like(closed_mask)
    external_contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(final_mask, external_contours, -1, 255, thickness=cv2.FILLED)

    kernel_rim_recover = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    final_mask = cv2.dilate(final_mask, kernel_rim_recover, iterations=1)

    return final_mask


def extract_roi_features(raw_ct_slice, binary_mask):
    """Phase 3: Extract 10 classical features from the largest valid kidney ROI."""

    labeled_mask = sk_label(binary_mask > 0, connectivity=2)
    valid_props = [prop for prop in regionprops(labeled_mask) if prop.area >= MIN_ROI_AREA]

    if not valid_props:
        return None

    prop = max(valid_props, key=lambda p: p.area)
    image_area = raw_ct_slice.shape[0] * raw_ct_slice.shape[1]

    min_row, min_col, max_row, max_col = prop.bbox
    roi_patch = raw_ct_slice[min_row:max_row, min_col:max_col]
    roi_mask = prop.image
    roi_pixels = roi_patch[roi_mask].astype(np.float64)

    # First-order intensity statistics
    intensity_mean = float(np.mean(roi_pixels))
    intensity_variance = float(np.var(roi_pixels, ddof=0))
    intensity_std = float(np.std(roi_pixels, ddof=0))
    intensity_skewness = (
        float(skew(roi_pixels, bias=True)) if intensity_std > EPSILON else 0.0
    )

    # Morphological / shape descriptors
    area = float(prop.area)
    area_ratio = float(area / image_area)
    perimeter = prop.perimeter
    circularity = (
        float((4.0 * np.pi * area) / (perimeter ** 2)) if perimeter > 0 else 0.0
    )
    solidity = float(prop.solidity)

    # Mask-safe multi-angle GLCM texture (bin 0 reserved for background)
    quantized_patch = np.zeros_like(roi_patch, dtype=np.uint8)
    quantized_patch[roi_mask] = (
        (roi_patch[roi_mask].astype(np.uint16) * (NUM_GRAY_LEVELS - 1)) // 255
    ) + 1

    glcm_counts = graycomatrix(
        quantized_patch,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=False,
    )

    glcm_foreground = glcm_counts[1:, 1:, :, :].astype(np.float64)
    angle_totals = glcm_foreground.sum(axis=(0, 1), keepdims=True)
    glcm_normalized = np.divide(
        glcm_foreground,
        angle_totals,
        out=np.zeros_like(glcm_foreground),
        where=angle_totals > 0,
    )

    glcm_contrast = float(graycoprops(glcm_normalized, "contrast").mean())
    glcm_homogeneity = float(graycoprops(glcm_normalized, "homogeneity").mean())
    glcm_energy = float(graycoprops(glcm_normalized, "energy").mean())
    glcm_correlation = float(
        np.nan_to_num(graycoprops(glcm_normalized, "correlation").mean(), nan=0.0)
    )

    return {
        "intensity_mean": intensity_mean,
        "intensity_variance": intensity_variance,
        "intensity_skewness": intensity_skewness,
        "area_ratio": area_ratio,
        "circularity": circularity,
        "solidity": solidity,
        "glcm_contrast": glcm_contrast,
        "glcm_homogeneity": glcm_homogeneity,
        "glcm_energy": glcm_energy,
        "glcm_correlation": glcm_correlation,
    }


# --- Segmentation Dice Helper (Prototype Evaluation) ---
def compute_kidney_dice(pred_mask, gt_mask):
    """Compute Kidney Dice score (handles KiTS23 multi-label {0,1,2,3} or binary masks)."""
    gt_arr = load_uint8_ct(gt_mask)
    gt_bin = (gt_arr == 1) if gt_arr.max() <= 3 else (gt_arr > 0)
    pred_bin = pred_mask > 0

    gt_sum = int(gt_bin.sum())
    pred_sum = int(pred_bin.sum())

    if gt_sum == 0 and pred_sum == 0:
        return None, "N/A (No Kidney in GT)"
    if gt_sum == 0 and pred_sum > 0:
        return 0.0, "0.0000 (False Positive)"

    intersection = int(np.logical_and(pred_bin, gt_bin).sum())
    dice = (2.0 * intersection) / (pred_sum + gt_sum)
    return float(dice), f"{dice:.4f}"


def run_kidney_pipeline(ct_image, gt_mask=None):
    """Run Phases 1 -> 2 -> 3 on a uint8 CT slice (or path) and return a plain dict."""
    raw_ct = load_uint8_ct(ct_image)
    enhanced_ct = phase_1_process(raw_ct)
    kidney_mask = phase_2_process(enhanced_ct)
    features = extract_roi_features(raw_ct, kidney_mask)

    dice_score, dice_status = (
        compute_kidney_dice(kidney_mask, gt_mask)
        if gt_mask is not None
        else (None, "No GT Provided")
    )

    return {
        "raw_ct": raw_ct,
        "enhanced_ct": enhanced_ct,
        "mask": kidney_mask,          
        "features": features,         
        "dice": dice_score,           
        "dice_status": dice_status,   
    }

