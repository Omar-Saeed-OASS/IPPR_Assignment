"""
Omar's slice extraction (kidney): best kidney slice and best tumour slice of every case, HU-free 8-bit.

    python "Omar code/extract_slices.py" --dataset <folder with case_XXXXX/> --out <output folder>
    (defaults: dataset_new/ and extracted_slices/, next to this file)

Outputs: <out>/images_png/<case>_{kidney,tumor}_img.png   (uint8, Otsu body + P2-P98 stretch)
         <out>/masks_png/<case>_{kidney,tumor}_mask.png   (KiTS labels 0-3)
The tumour slice is only written when it differs from the kidney slice.
"""

import argparse
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from skimage.filters import threshold_otsu
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_new"
OUTPUT_DIR = BASE_DIR / "extracted_slices"


def normalize_slice_hu_free(ct_slice_2d):
    """HU-free statistical normalization via Otsu air separation & body percentile scaling."""
    # 1. Suppress extreme global spikes so Otsu histogram bins are not skewed
    g_low, g_high = np.percentile(ct_slice_2d, (0.5, 99.5))
    clipped = np.clip(ct_slice_2d, g_low, g_high)

    # 2. Separate patient body from background air purely by intensity distribution
    air_thresh = threshold_otsu(clipped)
    body_pixels = clipped[clipped > air_thresh]

    # Fallback if slice is uniform
    if body_pixels.size == 0:
        body_pixels = clipped.ravel()

    # 3. Stretch the body's 2nd-98th percentile dynamic range to [0, 255]
    p_low, p_high = np.percentile(body_pixels, (2.0, 98.0))
    if p_high - p_low < 1e-8:
        return np.zeros_like(ct_slice_2d, dtype=np.uint8)

    windowed = np.clip(ct_slice_2d, p_low, p_high)
    normalized = ((windowed - p_low) / (p_high - p_low) * 255.0).astype(np.uint8)
    return normalized


def process_and_save_slice(ct_array, mask_array, slice_idx, case_id, target_name, output_dir):
    """Extracts, normalizes (HU-free), and saves the 2D slice and mask."""
    ct_slice_2d = ct_array[slice_idx, :, :]
    mask_slice_2d = mask_array[slice_idx, :, :]

    normalized_slice = normalize_slice_hu_free(ct_slice_2d)

    base_name = f"{case_id}_{target_name}"
    cv2.imwrite(str(output_dir / "images_png" / f"{base_name}_img.png"), normalized_slice)
    cv2.imwrite(str(output_dir / "masks_png" / f"{base_name}_mask.png"), mask_slice_2d.astype(np.uint8))


def extract(dataset_dir=DATASET_DIR, output_dir=OUTPUT_DIR, cases=None):
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    for sub_dir in ["images_png", "masks_png"]:
        (output_dir / sub_dir).mkdir(parents=True, exist_ok=True)

    case_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir() and d.name.startswith("case_")
                        and (cases is None or d.name in cases)])

    for case_dir in tqdm(case_dirs, desc="Processing Cases"):
        case_id = case_dir.name
        ct_path = case_dir / "imaging.nii.gz"
        mask_path = case_dir / "segmentation.nii.gz"

        if not ct_path.exists() or not mask_path.exists():
            continue

        ct_array = nib.load(ct_path).get_fdata()
        mask_array = nib.load(mask_path).get_fdata()

        kidney_pixel_counts = np.sum(mask_array == 1, axis=(1, 2))
        tumor_pixel_counts = np.sum(mask_array == 2, axis=(1, 2))

        best_kidney_z = None
        if np.max(kidney_pixel_counts) > 0:
            best_kidney_z = int(np.argmax(kidney_pixel_counts))
            process_and_save_slice(ct_array, mask_array, best_kidney_z, case_id, "kidney", output_dir)

        if np.max(tumor_pixel_counts) > 0:
            best_tumor_z = int(np.argmax(tumor_pixel_counts))
            if best_tumor_z != best_kidney_z:
                process_and_save_slice(ct_array, mask_array, best_tumor_z, case_id, "tumor", output_dir)

    print(f"\nBatch extraction complete. Files saved to {output_dir.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(DATASET_DIR))
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    args = ap.parse_args()
    extract(args.dataset, args.out)
