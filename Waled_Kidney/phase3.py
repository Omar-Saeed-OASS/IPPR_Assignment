"""Phase 3. Extract ten features per accepted kidney prediction."""

from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from scipy.stats import skew

from kidney_io import OUTPUTS, get_cases, load_folder, read_png


def load_case(split, name, phase1, phase2):
    im = read_png(phase1 / split / "final" / name)
    pred = read_png(phase2 / split / "final" / name)
    if im.dtype != np.uint8 or im.shape != pred.shape or not np.isin(pred, [0, 1, 255]).all():
        raise ValueError(f"Check image and binary prediction: {name}")
    return im, pred > 0


INTENSITY_FEATURES = ['intensity_mean', 'intensity_variance', 'intensity_skewness']


def intensity_features(im, mask):
    pixels = im[mask].astype(float)
    if not pixels.size:
        return dict.fromkeys(INTENSITY_FEATURES, np.nan)
    variance = pixels.var()
    return {
        'intensity_mean': pixels.mean(),
        'intensity_variance': variance,
        'intensity_skewness': skew(pixels) if variance > 0 else 0.0
    }


SHAPE_FEATURES = ["area_ratio", "circularity", "solidity"]


def component_shape(mask):
    border = mask & ~ndi.binary_erosion(mask)
    # Perimeter weights for horizontal, vertical and diagonal boundary steps.
    codes = ndi.convolve(border.astype(int), [[10, 2, 10], [2, 1, 2], [10, 2, 10]], mode="constant")
    weights = np.zeros(50)
    weights[[5, 7, 15, 17, 25, 27]] = 1
    weights[[21, 33]] = np.sqrt(2)
    weights[[13, 23]] = (1 + np.sqrt(2)) / 2
    perimeter = weights[codes].sum()
    # Rasterize the convex hull of the outer pixel edges.
    offsets = np.array([[0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5]])
    points = (np.argwhere(border)[:, None, :] + offsets).reshape(-1, 2)
    hull = ConvexHull(points)
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    inside = np.ones_like(mask)
    for a, b, c in hull.equations:
        inside &= (a * y + b * x + c <= 1e-10)
    area = mask.sum()
    return area, 4 * np.pi * area / max(perimeter**2, 1), area / inside.sum()


def shape_features(mask):
    labels, count = ndi.label(mask, structure=np.ones((3, 3)))
    if not count:
        return dict.fromkeys(SHAPE_FEATURES, np.nan)
    measurements = [component_shape(labels == n) for n in range(1, count + 1)]
    areas, circularity, solidity = np.asarray(measurements).T
    return {
        "area_ratio": areas.sum() / mask.size,
        "circularity": np.average(circularity, weights=areas),
        "solidity": np.average(solidity, weights=areas)
    }


LEVELS = 32
DISTANCE = 1
ANGLES = {0: (0, 1), 45: (1, 1), 90: (1, 0), 135: (1, -1)}
GLCM_PROPERTIES = ['contrast', 'homogeneity', 'energy', 'correlation']
TEXTURE_FEATURES = ['glcm_' + p for p in GLCM_PROPERTIES]


def masked_glcm(im, mask, dy, dx):
    # Count only pairs inside the predicted kidney mask.
    h, w = im.shape
    a = np.s_[max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
    b = np.s_[max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)]
    valid = mask[a] & mask[b]
    pairs = im[a][valid]*LEVELS + im[b][valid]
    matrix = np.bincount(pairs, minlength=LEVELS**2).reshape(LEVELS, LEVELS)
    matrix = matrix + matrix.T
    return matrix / max(matrix.sum(), 1)


def glcm_values(p):
    i, j = np.indices(p.shape)
    mean = (i * p).sum()
    variance = ((i - mean)**2 * p).sum()
    covariance = ((i - mean) * (j - mean) * p).sum()
    return {
        "glcm_contrast": ((i - j)**2 * p).sum(),
        "glcm_homogeneity": (p / (1 + (i - j)**2)).sum(),
        "glcm_energy": np.sqrt((p**2).sum()),
        "glcm_correlation": covariance / variance if variance > 1e-30 else 1.0
    }


def texture_features(im, mask):
    quantized = im.astype(np.int32)*LEVELS // 256
    rows = []
    for angle, (dy, dx) in ANGLES.items():
        matrix = masked_glcm(quantized, mask, dy*DISTANCE, dx*DISTANCE)
        values = {name: np.nan for name in TEXTURE_FEATURES}
        if matrix.any():
            values = glcm_values(matrix)
        rows.append({'angle': angle, **values})
    table = pd.DataFrame(rows)
    return table[TEXTURE_FEATURES].mean().to_dict(), table


KIDNEY_LABEL = 0
MIN_SHARE = 0.50


def class_label(gt, mask):
    if gt.shape != mask.shape or not np.isin(gt, [0, 1, 2, 3]).all():
        raise ValueError("Check KiTS mask dimensions and class IDs.")
    if not mask.any():
        return pd.NA, 0.0, "Empty mask"
    share = float(np.mean(gt[mask] == 1))
    if share <= MIN_SHARE:
        return pd.NA, share, "Failed segmentation"
    return KIDNEY_LABEL, share, "Kidney"


FEATURES = INTENSITY_FEATURES + SHAPE_FEATURES + TEXTURE_FEATURES
CSV_COLUMNS = ["case_id", "label"] + FEATURES


def process_kidney_cases(split, cases, dataset, phase1, phase2):
    records, checks = [], []
    for path in cases[split]:
        name = path.name
        image, mask = load_case(split, name, phase1, phase2)
        texture, _ = texture_features(image, mask)
        values = {**intensity_features(image, mask), **shape_features(mask), **texture}
        reference = read_png(dataset / split / "Masks" / name)
        target, precision, status = class_label(reference, mask)
        if mask.any() and not np.isfinite([values[key] for key in FEATURES]).all():
            target, status = pd.NA, "Invalid features"
        case = path.stem
        included = pd.notna(target)
        if included:
            records.append({"case_id": case, "label": target, **values})
        checks.append({"case_id": case, "kidney_precision": precision,
                       "status": status, "included": included})
    table = pd.DataFrame(records, columns=CSV_COLUMNS)
    table["label"] = table["label"].astype("Int64")
    return table, pd.DataFrame(checks)


def main():
    OUTPUTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUTS) as scratch:
        dataset = load_folder("Kidney_Dataset", scratch)
        phase1 = load_folder("Phase1_Results", scratch)
        phase2 = load_folder("Phase2_Results", scratch)
        cases = get_cases(dataset, (phase1, "final"), (phase2, "final"))
        enhancement = (phase1 / "chosen_method.txt").read_text().strip()
        print("Enhancement", enhancement)
        if enhancement.lower() != "anisotropic diffusion":
            raise ValueError("Please select the Phase 1 Anisotropic Diffusion results.")
        method = (phase2 / "chosen_method.txt").read_text().strip()
        print("Segmentation:", method)
        if method.lower() not in {"adaptive", "region_growing"}:
            raise ValueError("Expected adaptive or region_growing kidney masks.")

        training, train_checks = process_kidney_cases("Training", cases, dataset, phase1, phase2)
        testing, test_checks = process_kidney_cases("Testing", cases, dataset, phase1, phase2)
        for split, table, checks in [("Training", training, train_checks), ("Testing", testing, test_checks)]:
            assert list(table.columns) == CSV_COLUMNS
            assert not table.isna().any().any() and table.case_id.is_unique
            assert table.label.eq(KIDNEY_LABEL).all()
            assert len(checks) == len(cases[split]) and len(table) == checks.included.sum()
            print(split, "accepted kidney rows", len(table), "of", len(checks))
            print(checks.loc[~checks.included])
        assert not set(training.case_id).intersection(testing.case_id)

        output = Path(scratch) / "Waled_Kidney_Features.zip"
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for split, table, checks in [("Training", training, train_checks), ("Testing", testing, test_checks)]:
                archive.writestr(f"{split}/features.csv", table.to_csv(index=False))
                archive.writestr(f"{split}/quality_checks.csv", checks.to_csv(index=False))

        output.replace(OUTPUTS / output.name)
        print("Saved", OUTPUTS / output.name)


if __name__ == "__main__":
    main()
